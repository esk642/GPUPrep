"""길이를 맞춘 소리에서 멜 스펙트로그램을 만든다. 짧은 구간마다 어떤 높이의 소리가 얼마나 큰지다.

Whisper가 쓰는 식(librosa의 melspectrogram에 log10을 씌운 것)과 같다. GPU용은 gpu/spectrum.py에
있다. 규칙을 바꿀 때는 함께 고친다.

푸리에 변환은 라이브러리마다 끝자리가 달라서 직접 계산한다. 구간의 길이 N을 작은 수들로
나누고, 길이 L의 변환 r개를 합쳐 길이 L * r의 변환을 만드는 일을 되풀이한다. 값 하나는 앞 단계의 값
r개를 곱해 더한 것뿐이라, CPU와 GPU가 순서까지 같게 계산할 수 있다. 소리는 실수라서 뒤쪽 절반이
앞쪽의 켤레이고, 앞쪽만 계산한다.
"""

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pyarrow as pa
from numba import njit

from gpuprep import arrays
from gpuprep.audio import SILENCE
from gpuprep.cells import built, opened
from gpuprep.elementary import LOG10, log
from gpuprep.threads import together

LONGEST_WINDOW = 16384

# 이보다 작은 값은 이 값으로 둔다. 0의 로그는 없다.
FAINTEST = np.float32(1e-10)

# CPU는 구간 이만큼을 함께 계산한다. 같은 계산을 나란히 하는 명령을 쓰기 위해서다.
TOGETHER = 32

NAN = np.float32(np.nan)


@dataclass(frozen=True)
class Target:
    bands: int
    rate: int
    window: int
    step: int

    def shape(self, samples):
        return samples // self.step, self.bands


@dataclass(frozen=True)
class Plan:
    fade: np.ndarray  # 구간의 양 끝을 0으로 줄이는 창 (Hann)
    cos: np.ndarray
    sin: np.ndarray  # 부호를 바꾼 사인
    factors: np.ndarray  # 곱하면 구간의 길이가 되는 수들
    begins: np.ndarray  # 높이마다 더할 주파수가 몇 번째부터인지
    ends: np.ndarray  # 높이마다의 경계. weights의 자리다.
    weights: np.ndarray


@lru_cache(16)
def plan(target):
    size = target.window
    angle = 2 * np.pi * np.arange(size) / size
    filters = [_quiet(row) for row in _filters(target)]
    begins, pieces = [], []
    for row in filters:
        used = np.flatnonzero(row)
        begin, end = (used[0], used[-1] + 1) if len(used) else (0, 0)
        begins.append(begin)
        pieces.append(row[begin:end])
    return Plan(
        _quiet(0.5 - 0.5 * np.cos(angle)),
        _quiet(np.cos(angle)),
        _quiet(-np.sin(angle)),
        np.array(_factors(size)),
        np.array(begins),
        np.cumsum([0, *map(len, pieces)]),
        np.concatenate(pieces),
    )


def _quiet(values):
    """아주 작은 값은 0으로 둔다. 이유는 audio.py의 SILENCE에 있다."""
    return np.where(np.abs(values) < SILENCE, 0, values).astype(np.float32)


def _factors(size):
    found = []
    for factor in (4, 2, 3, 5):
        while size % factor == 0:
            found.append(factor)
            size //= factor
    factor = 7
    while size > 1:
        while size % factor == 0:
            found.append(factor)
            size //= factor
        factor += 2
    return found


def _filters(target):
    """(높이, 주파수) 크기의 가중치. librosa.filters.mel의 기본 설정과 같은 식이다.

    1000Hz까지는 고르게, 그 위는 비율로 나눈 높이마다 세모 모양으로 둘레의 주파수를 모은다.
    """
    top = target.rate / 2
    per_mel, bend = 200 / 3, 15
    ratio = np.log(6.4) / 27
    highest = top / per_mel if top < 1000 else bend + np.log(top / 1000) / ratio
    mels = np.linspace(0, highest, target.bands + 2)
    curved = 1000 * np.exp(ratio * (mels - bend))
    edges = np.where(mels < bend, mels * per_mel, curved)
    heard = np.arange(target.window // 2 + 1) * target.rate / target.window
    low, middle, high = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    shape = np.minimum((heard - low) / (middle - low), (high - heard) / (high - middle))
    return np.maximum(shape, 0) * 2 / (high - low)


def mel(values, target):
    """소리마다 (구간, 높이) 크기의 배열. 길이가 제각각인 소리면 구간마다 높이의 목록이 든 목록."""
    sounds = opened(values)
    samples = sounds.items.cast(pa.float32(), safe=False).fill_null(NAN).to_numpy()
    lengths, valid = sounds.layout.sizes, sounds.layout.valid
    frames = lengths // target.step
    ends = np.concatenate([[0], np.cumsum(frames)])
    out = np.empty((ends[-1], target.bands), np.float32)
    used = plan(target)
    tables = used.fade, used.cos, used.sin, used.factors, used.begins, used.ends, used.weights
    begins = np.cumsum(lengths) - lengths

    def work(piece):
        _mel(samples, begins, lengths, ends, *piece, target.step, *tables, out)

    # 구간은 서로 상관이 없어서 소리의 수나 길이와 상관없이 고르게 나눈다.
    count = max(min(len(out) // TOGETHER, 4 * (os.cpu_count() or 2)), 1)
    edges = np.linspace(0, len(out), count + 1, dtype=np.int64).tolist()
    together(work, list(zip(edges[:-1], edges[1:], strict=True)))
    if sounds.layout.shape:
        return arrays.from_present(out, target.shape(*sounds.layout.shape), valid)
    each = np.full(len(out), target.bands)
    return built(built(pa.array(out.ravel()), each, np.ones(len(out), bool)), frames, valid)


@njit(cache=True, nogil=True, error_model="numpy")
def _mel(
    samples, begins, lengths, frame_ends, first, last, step, fade, cos, sin, factors, bank_begins,
    bank_ends, weights, out,
):  # fmt: skip
    """모든 소리의 구간을 이어 세었을 때 first부터 last까지를 계산한다."""
    size, bands = len(fade), out.shape[1]
    shape = size, TOGETHER
    real, imaginary = np.empty(shape, np.float32), np.empty(shape, np.float32)
    next_real, next_imaginary = np.empty(shape, np.float32), np.empty(shape, np.float32)
    total = np.empty(TOGETHER, np.float32)
    row = np.searchsorted(frame_ends, first, side="right") - 1
    for start in range(first, last, TOGETHER):
        count = min(TOGETHER, last - start)
        real[:] = 0
        imaginary[:] = 0
        for b in range(count):
            while start + b >= frame_ends[row + 1]:
                row += 1
            begin, length = begins[row], lengths[row]
            left = (start + b - frame_ends[row]) * step - size // 2
            # 양 끝은 거울처럼 뒤집어 잇는다. 창의 절반보다도 짧은 소리는 여러 번 뒤집힌다.
            around = max(2 * (length - 1), 1)
            for j in range(size):
                at = left + j
                if at < 0 or at >= length:
                    at %= around
                    if at >= length:
                        at = around - at
                real[j, b] = _loud(samples[begin + at]) * fade[j]
        done = 1
        for factor in factors:
            _join(real, imaginary, cos, sin, done, factor, next_real, next_imaginary)
            real, next_real = next_real, real
            imaginary, next_imaginary = next_imaginary, imaginary
            done *= factor
        for k in range(size // 2 + 1):
            for b in range(TOGETHER):
                real[k, b] = real[k, b] * real[k, b] + imaginary[k, b] * imaginary[k, b]
        for band in range(bands):
            total[:] = 0
            for i in range(bank_ends[band], bank_ends[band + 1]):
                power, weight = real[bank_begins[band] + i - bank_ends[band]], weights[i]
                for b in range(TOGETHER):
                    total[b] += power[b] * weight
            for b in range(count):
                out[start + b, band] = _log10(total[b])


@njit(cache=True, nogil=True)
def _join(real, imaginary, cos, sin, done, factor, next_real, next_imaginary):
    """길이 done의 변환 factor개씩을 합친다. j번째 변환의 k번째 값은 k * (변환의 수) + j에 있다."""
    size = len(cos)
    apart = size // (done * factor)
    a, b = np.empty(TOGETHER, np.float32), np.empty(TOGETHER, np.float32)
    for k in range(done * factor // 2 + 1):
        source, sign = k % done, np.float32(1)
        if source > done // 2:
            source, sign = done - source, np.float32(-1)
        for j in range(apart):
            a[:] = 0
            b[:] = 0
            for q in range(factor):
                turn = k * q * apart % size
                c, s = cos[turn], sin[turn]
                at = source * apart * factor + j + apart * q
                x, y = real[at], imaginary[at]
                for i in range(TOGETHER):
                    a[i] += x[i] * c - sign * y[i] * s
                    b[i] += x[i] * s + sign * y[i] * c
            x, y = next_real[k * apart + j], next_imaginary[k * apart + j]
            for i in range(TOGETHER):
                x[i] = _loud(a[i])
                y[i] = _loud(b[i])


@njit(inline="always")
def _loud(value):
    return np.float32(0) if abs(value) < np.float32(SILENCE) else value


@njit(inline="always", error_model="numpy")
def _log10(value):
    """FAINTEST부터의 상용로그. NaN과 무한대는 NaN이다."""
    if not value < np.inf:
        return NAN
    return np.float32(log(LOG10, np.float64(max(value, FAINTEST))))
