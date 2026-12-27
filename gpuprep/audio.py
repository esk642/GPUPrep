"""소리 파일의 바이트를 풀어, 1초의 표본 수와 길이를 맞춘다.

흔한 WAV는 여기서 직접 읽고, 압축된 형식은 libsndfile(soundfile)이 푼다. 어느 쪽인지와 파일이
끊겼는지는 audio_heads.py가 찾는다. GPU용은 gpu/audio.py에 있다. 규칙을 바꿀 때는 함께 고친다.

표본 수를 바꾸는 식은 torchaudio의 resample에 kaiser_best 설정을 준 것과 같다. 새 표본마다 가까운
원래 표본들에 가중치를 곱해 더한다. 더하는 순서가 다르면 끝자리가 달라지므로 순서까지 정해 두었다.
넷으로 토막 내 겹쳐 더하고, 그것을 여덟 갈래로 모은다. CPU가 한꺼번에 계산할 수 있는 순서다.

소리 하나가 몇 시간이어도 RAM에는 조금씩만 풀어 놓는다. 새 표본을 만드는 데 아직 쓰이는 것만 남기고
버린다.
"""

import io
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock

import numpy as np
import pyarrow as pa
from numba import njit

from gpuprep import arrays
from gpuprep.audio_heads import (
    BEGIN,
    CHANNELS,
    END,
    F32,
    F64,
    FLAW,
    FLAWS,
    FORMATS,
    FRAMES,
    KIND,
    OTHER,
    PADDING,
    RATE,
    S16,
    U8,
    UNKNOWN_FRAMES,
    WIDTHS,
    read_heads,
)
from gpuprep.file_bytes import Broken, check, each
from gpuprep.threads import together

# 이 범위를 벗어난 숫자가 적힌 파일은 손상된 것으로 본다. 1Hz를 믿으면 표본 하나가 만 배로 는다.
LOWEST_RATE, HIGHEST_RATE = 1000, 384_000
LONGEST = 2**28

# torchaudio가 권하는 kaiser_best의 숫자.
ZEROS = 64
ROLLOFF = 0.9475937167399596
BETA = 14.769656459379492

# CuPy는 아주 작은 float32를 0으로 버리는 설정으로 컴파일한다. 표본과 가중치를 이 값(2^-40, -240dB)
# 아래에서 0으로 두면, 곱도 합도 그만큼 작아질 수 없어서 버릴 것이 생기지 않는다.
SILENCE = 2.0**-40

# 풀어 보기 전에는 길이를 모르는 소리를 이만큼으로 어림한다.
USUAL_SECONDS = 10

# 한 번에 풀어 놓는 표본의 수. 이보다 작으면 스레드들이 파이썬의 잠금을 기다리느라 느리다.
FRAMES_AT_ONCE = 1 << 18
# 짧은 WAV는 표본이 이만큼 되게 모아서 한 번에 처리한다. 하나씩 맡겨도 같은 까닭으로 몇 배 느리다.
FRAMES_PER_CALL = 1 << 20

NOT_NUMBERS = "숫자가 아닌 값(NaN)이나 너무 큰 값이 들어 있습니다"
UNKNOWN = "WAV, FLAC, MP3, OGG 소리가 아닙니다"


@dataclass(frozen=True)
class Target:
    WHAT = "소리"
    METHOD = "resample"

    rate: int
    seconds: float | None = None
    skip_broken: bool = False

    @property
    def count(self):
        """한 칸에 든 값의 수. 제각각이면 None."""
        return None if self.seconds is None else round(self.rate * self.seconds)

    @property
    def nbytes(self):
        """한 칸의 크기. 제각각이면 어림이고, 행마다의 크기는 result_bytes()가 안다."""
        return 4 * (self.count or USUAL_SECONDS * self.rate)

    def length(self, frames, rate):
        """표본 frames개가 몇 개가 되는지."""
        length = -(-frames * self.rate // rate)
        return length if self.seconds is None else min(length, self.count)

    def needed(self, rate):
        """앞의 몇 표본까지 결과에 쓰이는지."""
        if self.seconds is None:
            return UNKNOWN_FRAMES
        return self.count * rate // self.rate + weights(rate, self.rate).reach + 1


@dataclass(frozen=True)
class Weights:
    """표본 down개를 up개로 바꾼다. 결과의 n번째는 원래의 n * down / up번째 자리다."""

    up: int
    down: int
    reach: int  # 그 자리의 앞뒤로 몇 개를 더하는지. 표본 수가 같으면 더할 것이 없어 0이다.

    @property
    def table(self):
        """(up, 2 * reach)의 float32."""
        return _TABLES.find(self)


def weights(rate, new_rate):
    shared = math.gcd(rate, new_rate)
    up, down = new_rate // shared, rate // shared
    if up == down:
        return Weights(1, 1, 0)
    # 더할 것의 수가 32의 배수가 되게 한다.
    return Weights(up, down, math.ceil(ZEROS / _scale(up, down) / 16) * 16)


def _scale(up, down):
    return min(up / down, 1) * ROLLOFF


class _Tables:
    """만들어 둔 가중치 표. 표본 수가 44,101처럼 서로 나누어지지 않으면 표 하나가 수십 MB라서, 모두
    합쳐 MOST_BYTES까지만 기억한다."""

    MOST_BYTES = 64 << 20

    def __init__(self):
        self._lock = Lock()
        self._found = {}  # 쓴 지 오래된 것이 앞에 있다.

    def find(self, used):
        with self._lock:
            table = self._found.pop(used, None)
            if table is None:
                table = self._made(used)
            self._found[used] = table
            while len(self._found) > 1 and self._size() > self.MOST_BYTES:
                del self._found[next(iter(self._found))]
            return table

    def _size(self):
        return sum(table.nbytes for table in self._found.values())

    def _made(self, used):
        up, reach = used.up, used.reach
        scale = _scale(up, used.down)
        table = np.empty((up, 2 * reach), np.float32)
        # 계산하는 동안에는 표의 몇 배가 필요해서 나눠서 한다.
        for first in range(0, up if reach else 0, 64):
            phases = np.arange(first, min(first + 64, up))[:, None] / up
            away = (np.arange(1 - reach, reach + 1) - phases) * scale
            inside = np.sqrt(np.clip(1 - (away / ZEROS) ** 2, 0, None))
            part = np.sinc(away) * np.i0(BETA * inside) / np.i0(BETA) * scale
            part[(np.abs(away) >= ZEROS) | (np.abs(part) < SILENCE)] = 0
            table[first : first + 64] = part
        return table


_TABLES = _Tables()


def resampled(values, target):
    """소리마다 (count,) 크기의 배열. 길이를 정하지 않았으면 목록."""
    valid = values.is_valid().to_numpy(zero_copy_only=False)
    data, heads = read_heads(values)
    direct, others, problems = sorted_out(valid, heads, target)
    lengths = np.zeros(len(values), np.int64)
    for row in direct:
        lengths[row] = target.length(int(heads[row, FRAMES]), int(heads[row, RATE]))
    parts = {}

    def work(row):
        part = _changed(decoded(data, heads[row], target), target)
        if not np.isfinite(part).all():
            raise Broken(NOT_NUMBERS)
        parts[row] = part

    problems |= each(others, work)
    for row, part in parts.items():
        lengths[row] = len(part)

    count = target.count
    ends = np.zeros(len(values) + 1, np.int64)
    if count is None:
        np.cumsum(lengths, out=ends[1:])
        if ends[-1] >= 2**31:
            raise pa.ArrowInvalid(
                f"소리가 너무 깁니다. 풀면 값이 {ends[-1]:,}개인데 2,147,483,647개까지만 담을 수 "
                "있습니다. resample(..., seconds=...)로 길이를 정하거나 파일을 나눠 주세요"
            )
        out = np.empty(ends[-1], np.float32)
    else:
        ends[:] = np.arange(len(values) + 1) * count
        out = np.zeros(ends[-1], np.float32)
    for row in list(parts):
        part = parts.pop(row)  # 옮긴 것은 바로 버린다.
        out[ends[row] : ends[row] + len(part)] = part

    bad = np.zeros(len(values), np.bool_)

    def run(rows):
        used = weights(int(heads[rows[0], RATE]), target.rate)
        shape = used.table, used.up, used.down, used.reach
        _change_many(data, heads, rows, ends, lengths, *shape, out, bad)

    if direct:
        together(run, _pieces(np.array(direct), heads))
    problems |= dict.fromkeys(np.flatnonzero(bad).tolist(), NOT_NUMBERS)

    check(problems, target)
    valid[list(problems)] = False
    if count is not None:
        return arrays.from_rows(out.reshape(len(values), count), (count,), valid)
    if problems:
        # 빈 값인 행에 값이 남아 있지 않게 한다. GPU의 결과도 그렇다.
        out = out[np.repeat(valid, lengths)]
        np.cumsum(lengths * valid, out=ends[1:])
    mask = None if valid.all() else pa.py_buffer(np.packbits(valid, bitorder="little"))
    buffers = [mask, pa.py_buffer(ends.astype(np.int32))]
    kind = pa.list_(pa.float32())
    return pa.Array.from_buffers(kind, len(values), buffers, children=[pa.array(out)])


def sorted_out(valid, heads, target):
    """(직접 읽을 행들, libsndfile이 풀 행들, 풀지 못할 행의 {번호: 이유}).

    직접 읽을 소리의 길이(heads의 FRAMES)는 결과에 쓰이는 만큼으로 줄인다. 1초의 표본 수가 같은
    것끼리 이어지게 놓아서, 가중치 표를 한꺼번에 여럿 들고 있지 않는다.
    """
    direct, others, problems = [], [], {}
    rows = np.flatnonzero(valid)
    for row in rows[np.argsort(heads[rows, RATE], kind="stable")].tolist():
        kind, rate, frames, flaw = heads[row, [KIND, RATE, FRAMES, FLAW]].tolist()
        if kind == OTHER:
            others.append(row)
        elif reason := wrong_rate(rate):
            problems[row] = reason
        elif flaw and frames < target.needed(rate):
            problems[row] = FLAWS[flaw]
        else:
            heads[row, FRAMES] = min(frames, target.needed(rate))
            direct.append(row)
    return direct, others, problems


def wrong_rate(rate):
    """1초의 표본 수가 믿을 수 없는 것이면 그 이유."""
    if LOWEST_RATE <= rate <= HIGHEST_RATE:
        return None
    return f"1초의 표본 수가 {rate:,}이라고 적혀 있습니다"


def result_bytes(values, target):
    """행마다 결과가 몇 바이트일지. 압축된 소리는 풀지 않고 어림한다."""
    if target.count is not None:
        return np.full(len(values), target.nbytes)
    _, heads = read_heads(values)
    rates = heads[:, RATE]
    is_known = (LOWEST_RATE <= rates) & (rates <= HIGHEST_RATE)
    # 손상된 파일에는 터무니없이 큰 수가 적혀 있기도 하다.
    frames = np.clip(heads[:, FRAMES], 0, 2**40)
    return np.where(
        is_known, 4 * frames * target.rate // np.where(is_known, rates, 1), target.nbytes
    )


def _pieces(rows, heads):
    """스레드가 하나씩 가져갈 행들. 1초의 표본 수가 같은 것끼리만 묶는다."""
    begins = np.cumsum(heads[rows, FRAMES]) // FRAMES_PER_CALL
    is_first = (np.diff(begins) != 0) | (np.diff(heads[rows, RATE]) != 0)
    return np.split(rows, np.flatnonzero(is_first) + 1)


def decoded(data, head, target):
    """압축된 소리를 풀어 (1초의 표본 수, 채널을 평균한 표본들)을 조금씩 준다.

    결과에 쓰이는 앞부분까지만 풀고, 그 뒤의 손상은 보지 않는다.
    """
    import soundfile

    begin, end, flaw, padding, counted = head[[BEGIN, END, FLAW, PADDING, FRAMES]].tolist()
    try:
        with (
            _opened(data[begin:end], max(padding - 1, 0)) as source,
            soundfile.SoundFile(source, closefd=False) as file,
        ):
            if file.format not in FORMATS:
                raise Broken(UNKNOWN)
            rate, told = file.samplerate, file.frames
            if reason := wrong_rate(rate):
                raise Broken(reason)
            left, found = target.needed(rate), 0
            if padding:
                if told < min(counted, left):
                    raise Broken("길이가 적히지 않은 MP3인데, 너무 길어서 풀 수 없습니다")
                told = 0  # 앞에 붙인 태그까지 소리로 보고 어림한 길이다.
            # 앞뒤로 옮겨 다닐 수 있다고 하면, soundfile이 읽을 때마다 제자리를 다시 찾는다. 길이를
            # 모르는 FLAC은 그때 오류가 난다.
            file.seekable = lambda: False
            while left > 0:
                asked = min(left, FRAMES_AT_ONCE)
                part = file.read(asked, dtype="float64", always_2d=True)
                yield rate, _averaged(part)
                left -= len(part)
                found += len(part)
                if len(part) < asked:
                    break
            if left > 0 and found < told < UNKNOWN_FRAMES:
                raise Broken(f"파일이 중간에 끊겼습니다 ({told:,}개 중 {found:,}개)")
            if left > 0 and flaw:
                raise Broken(FLAWS[flaw])
    except (MemoryError, Broken, GeneratorExit):
        raise
    except Exception as error:
        # 손상된 파일에서 나는 오류는 종류가 정해져 있지 않다.
        code = getattr(error, "code", None)
        raise Broken(UNKNOWN if code == 1 else f"파일이 손상됐습니다 ({error})") from error


@contextmanager
def _opened(content, padding):
    """libsndfile이 읽을 수 있는 메모리 속 파일. 앞에 padding바이트가 넘는 빈 ID3 태그를 붙인다.

    파이썬의 BytesIO를 주면 조금 읽을 때마다 파이썬을 되불러서, 여섯 스레드가 함께 풀 때 잠금을
    기다리느라 47배 느렸다. Linux가 아니면 그렇게라도 읽는다.
    """
    if not hasattr(os, "memfd_create"):
        file = _Content()
        _write(file, content, padding)
        file.seek(0)
        yield file
        return
    number = os.memfd_create("gpuprep")
    try:
        with open(number, "wb", closefd=False) as file:
            _write(file, content, padding)
        os.lseek(number, 0, os.SEEK_SET)
        yield number
    finally:
        os.close(number)


def _write(file, content, padding):
    at = 0
    while at < padding:
        size = min(padding - at, 2**28 - 1)  # 태그 하나에 적을 수 있는 가장 큰 크기다.
        file.write(b"ID3\3\0\0" + bytes(size >> shift & 127 for shift in (21, 14, 7, 0)))
        at += 10 + size
        file.seek(at)  # 태그의 속은 적지 않고 건너뛴다. 그 자리는 RAM을 쓰지 않는다.
    file.write(content)


class _Content(io.BytesIO):
    """손상된 파일이면 libsndfile이 0보다 앞으로 가려 하는데, 오류를 내면 화면에 찍힌다."""

    def seek(self, offset, whence=os.SEEK_SET):
        try:
            return super().seek(offset, whence)
        except (ValueError, OverflowError):
            return self.tell()


def _changed(blocks, target):
    """조금씩 풀리는 표본의 수를 바꿔 하나로 잇는다."""
    parts, frames, used = [], 0, None
    for rate, block in blocks:
        if used is None:
            used = weights(rate, target.rate)
            shape = used.table, used.up, used.down, used.reach
            window = _new_window(used.reach)
            filled, phase = used.reach - 1, 0
        frames += len(block)
        if not used.reach:
            parts.append(block)
            continue
        window[filled : filled + len(block)] = block
        _drop_silence(window[filled : filled + len(block)])
        filled += len(block)
        parts.append(np.empty(_ready(filled, phase, *shape[1:]), np.float32))
        filled, phase = _filter(window, filled, phase, *shape, parts[-1])
    length = target.length(frames, rate)
    if used.reach:
        window[filled : filled + used.reach] = 0
        filled += used.reach
        parts.append(np.empty(_ready(filled, phase, *shape[1:]), np.float32))
        _filter(window, filled, phase, *shape, parts[-1])
    return np.concatenate(parts)[:length]


@njit(cache=True, nogil=True)
def _change_many(data, heads, rows, ends, lengths, table, up, down, reach, out, bad):
    """rows번째 WAV들을 읽어 out의 제자리에 적는다."""
    window = _new_window(reach)
    for row in rows:
        head = heads[row]
        kind, channels, begin, frames = head[KIND], head[CHANNELS], head[BEGIN], head[FRAMES]
        size = channels * WIDTHS[kind]
        place = out[ends[row] : ends[row] + lengths[row]]
        if not reach:
            _mix(data, begin, kind, channels, place)
        else:
            window[: reach - 1] = 0
            filled, phase = reach - 1, 0
            read = made = 0
            while made < len(place):
                count = min(frames - read, FRAMES_AT_ONCE)
                if count > 0:
                    _mix(data, begin + read * size, kind, channels, window[filled : filled + count])
                    _drop_silence(window[filled : filled + count])
                    read += count
                    filled += count
                else:
                    window[filled : filled + reach] = 0
                    filled += reach
                ready = min(_ready(filled, phase, up, down, reach), len(place) - made)
                part = place[made : made + ready]
                filled, phase = _filter(window, filled, phase, table, up, down, reach, part)
                made += ready
        for value in place:
            if not np.isfinite(value):
                bad[row] = True


@njit(cache=True, nogil=True)
def _new_window(reach):
    """아직 쓰이는 표본을 두는 곳. 소리의 양 끝에는 0이 이어진다고 본다.

    결과의 첫 표본은 자기보다 reach - 1개 앞부터 쓰므로, 0을 그만큼 놓고 시작한다.
    """
    return np.zeros(FRAMES_AT_ONCE + 3 * reach, np.float32)


@njit(cache=True, nogil=True)
def _ready(filled, phase, up, down, reach):
    """window의 앞 filled개로 결과를 몇 개까지 만들 수 있는지."""
    room = filled - 2 * reach
    return 0 if room < 0 else ((room + 1) * up - phase + down - 1) // down


@njit(cache=True, nogil=True)
def _filter(window, filled, phase, table, up, down, reach, out):
    """결과를 이어서 만들고 다 쓴 표본을 버린다. (남은 표본의 수, 다음 결과가 쓸 가중치)."""
    quarter = reach // 2
    sums = np.empty(quarter, np.float32)
    lanes = np.empty(8, np.float32)
    first = 0
    for n in range(len(out)):
        x, w = window[first:], table[phase]
        # 안쪽 반복이 이런 모양이라야 Numba가 여러 개를 한꺼번에 계산하는 명령을 쓴다.
        x1, x2, x3 = x[quarter:], x[2 * quarter :], x[3 * quarter :]
        w1, w2, w3 = w[quarter:], w[2 * quarter :], w[3 * quarter :]
        for j in range(quarter):
            sums[j] = (x[j] * w[j] + x1[j] * w1[j]) + (x2[j] * w2[j] + x3[j] * w3[j])
        lanes[:] = 0
        for j in range(0, quarter, 8):
            for k in range(8):
                lanes[k] += sums[j + k]
        a, b, c, d = lanes[0], lanes[1], lanes[2], lanes[3]
        e, f, g, h = lanes[4], lanes[5], lanes[6], lanes[7]
        out[n] = ((a + b) + (c + d)) + ((e + f) + (g + h))
        phase += down
        first += phase // up
        phase %= up
    first = min(first, filled)
    for i in range(filled - first):
        window[i] = window[first + i]
    return filled - first, phase


@njit(cache=True, nogil=True)
def _drop_silence(samples):
    for i in range(len(samples)):
        if abs(samples[i]) < SILENCE:
            samples[i] = 0


@njit(cache=True, nogil=True)
def _averaged(frames):
    count, channels = frames.shape
    out = np.empty(count, np.float32)
    for i in range(count):
        total = 0.0
        for j in range(channels):
            total += frames[i, j]
        out[i] = total / channels
    return out


@njit(cache=True, nogil=True)
def _mix(data, begin, kind, channels, out):
    """채널의 평균. 정수는 가장 작은 값이 -1이 되게 나눈다."""
    size = WIDTHS[kind]
    word = np.empty(1, np.uint64)
    as_double, as_float = word.view(np.float64), word.view(np.float32)
    at = begin
    for i in range(len(out)):
        total = 0.0
        for _ in range(channels):
            if kind == S16:
                total += np.int16(data[at] | np.uint16(data[at + 1]) << 8) / 32768.0
            elif kind == U8:
                total += (data[at] - 128.0) / 128.0
            else:
                word[0] = 0
                for k in range(size):
                    word[0] |= np.uint64(data[at + k]) << np.uint64(8 * k)
                if kind == F32:
                    total += np.float64(as_float[0])
                elif kind == F64:
                    total += as_double[0]
                else:
                    bits = 8 * size
                    whole = np.int64(word[0])
                    if whole >> (bits - 1):
                        whole -= np.int64(1) << bits
                    total += whole / np.float64(np.int64(1) << (bits - 1))
            at += size
        out[i] = total / channels
