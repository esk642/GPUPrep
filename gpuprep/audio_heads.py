"""소리 파일의 머리를 읽어, 풀지 않고 알 수 있는 것을 찾는다.

어떻게 적혀 있고 얼마나 긴지, 중간에 끊겼는지다. 흔한 WAV는 여기서 찾은 것으로 audio.py와
gpu/audio.py가 바로 읽는다. 나머지는 libsndfile이 풀고, 여기서는 libsndfile이 알려 주지 않는 것을
찾는다. libsndfile은 끊긴 파일을 대개 말없이 받는다.

길이를 적지 않은 파일이 흔하다. 파이프로 저장했거나, 방송을 받았거나, 녹음하던 프로그램이 꺼진
것이다. 그런 파일은 끝까지가 소리다. 끊긴 것은 있어야 할 바이트가 모자란 것만이다.
"""

import os

import numpy as np
from numba import njit

from gpuprep.threads import over_rows

FORMATS = ("WAV", "WAVEX", "RF64", "FLAC", "MP3", "OGG", "AIFF")

# 행마다 찾은 것. 자리는 모두 전체 바이트에서의 자리다.
FIELDS = (
    "kind",  # WAV의 표본 하나가 적힌 모양. OTHER면 libsndfile이 푼다.
    "channels",
    "rate",
    "begin",  # 읽기 시작할 자리. OTHER면 libsndfile에 줄 첫 바이트다.
    "end",  # 파일의 끝
    "frames",  # 표본의 수. OTHER면 어림한 것이고, 모르면 rate와 함께 0이다.
    "flaw",  # 끝까지 읽어야 할 때 문제가 되는 것
    "padding",  # 길이가 적히지 않은 MP3에만 있다. 앞에 붙일 빈 태그의 크기 + 1
)
KIND, CHANNELS, RATE, BEGIN, END, FRAMES, FLAW, PADDING = range(len(FIELDS))
OTHER, U8, S16, S24, S32, F32, F64 = range(7)
WIDTHS = np.array([0, 1, 2, 3, 4, 4, 8])

CUT, JOINED = 1, 2
FLAWS = {
    CUT: "파일이 중간에 끊겼습니다",
    JOINED: "소리 여러 개를 이어 붙인 파일입니다. 첫 번째 것만 풀 수 있어서, 나눠 저장해야 합니다",
}

# WAV의 길이 자리에 이만큼 큰 수가 있으면 모른다는 뜻이다.
UNKNOWN_LENGTH = 0x7FFFF000
# libsndfile이 길이를 모를 때 주는 수는 이보다 크다.
UNKNOWN_FRAMES = 2**62

# 파일의 앞부분만 읽을 때 처음에 읽을 양.
FIRST_LOOK = 1 << 16
# MP3의 첫 프레임을 이만큼까지 찾는다.
FARTHEST_START = 1 << 16


def _word(text):
    return int.from_bytes(text.encode(), "little")


RIFF, RF64, WAVE, DS64, FMT, DATA = map(_word, ("RIFF", "RF64", "WAVE", "ds64", "fmt ", "data"))
FORM, AIFF, AIFC, COMM, SSND = map(_word, ("FORM", "AIFF", "AIFC", "COMM", "SSND"))
FLAC, OGG, ID3, XING, INFO = map(_word, ("fLaC", "OggS", "ID3", "Xing", "Info"))
OPUS_HEAD, VORBIS_HEAD = map(_word, ("OpusHead", "\x01vorbis"))


def read_heads(values):
    """(모든 바이트, 행마다 FIELDS)."""
    data = np.frombuffer(values.buffers()[2] or b"", np.uint8)
    ends = np.frombuffer(values.buffers()[1], np.int32)[values.offset :][: len(values) + 1]
    heads = np.zeros((len(values), len(FIELDS)), np.int64)
    size = int(ends[-1] - ends[0]) if len(values) else 0
    # MP3는 프레임을 하나씩 따라가며 세어서 파일 전체를 지나간다.
    over_rows(lambda a, b: _read_all(data, ends, heads, a, b), len(heads), size, ends)
    return data, heads


def measured(file):
    """소리를 풀지 않고 아는 것. 알 수 없는 것은 빠져 있다. file은 파일의 처음에 있어야 한다."""
    import soundfile

    whole, seen = os.fstat(file.fileno()).st_size, FIRST_LOOK
    head = np.zeros(len(FIELDS), np.int64)
    data = np.frombuffer(file.read(seen), np.uint8)
    while not _read_chunks(data, whole, head) and len(data) == seen:
        # 소리보다 앞에 긴 메모가 있다.
        seen *= 16
        file.seek(0)
        data = np.frombuffer(file.read(seen), np.uint8)
    if head[KIND] != OTHER:
        rate, frames = int(head[RATE]), int(head[FRAMES])
        known = {"sample_rate": rate, "channels": int(head[CHANNELS])}
        return known | ({"seconds": frames / rate} if rate else {})

    os.lseek(file.fileno(), 0, os.SEEK_SET)
    try:
        with soundfile.SoundFile(file.fileno(), closefd=False) as sound:
            rate, frames = sound.samplerate, sound.frames
            known = {"sample_rate": rate, "channels": sound.channels}
            is_mp3 = sound.format == "MP3"
    except MemoryError:
        raise
    except Exception:
        return {}
    if is_mp3:
        begin = _after_tags(data, 0)
        if begin + FIRST_LOOK > len(data):
            # 앨범 그림이 든 태그는 몇 MB이기도 하다.
            file.seek(begin)
            data, begin = np.frombuffer(file.read(FIRST_LOOK), np.uint8), 0
        begin = _first_frame(data, begin)
        if begin < 0 or _told_frames(data, begin) <= 0:
            return known  # libsndfile은 첫 프레임의 크기로 어림한 길이를 준다.
    if rate > 0 and frames < UNKNOWN_FRAMES:
        known["seconds"] = frames / rate
    return known


@njit(cache=True, nogil=True)
def _read_all(data, ends, heads, first, last):
    for row in range(first, last):
        here, head = data[ends[row] : ends[row + 1]], heads[row]
        name = _number(here, 0, 4) if len(here) >= 4 else 0
        if name in (RIFF, RF64, FORM):
            _read_chunks(here, len(here), head)
        elif name == FLAC:
            _read_flac(here, head)
        elif name == OGG:
            _read_ogg(here, head)
        elif name:
            _read_mp3(here, head)
        head[BEGIN] += ends[row]
        head[END] = ends[row + 1]


@njit(cache=True, nogil=True)
def _number(data, at, size, is_big=False):
    """작은 자리부터 적힌 정수. is_big이면 큰 자리부터다. 8바이트면 부호 있는 정수로 본다."""
    number = np.uint64(0)
    for i in range(size):
        place = size - 1 - i if is_big else i
        number |= np.uint64(data[at + i]) << np.uint64(8 * place)
    return np.int64(number)


@njit(cache=True, nogil=True)
def _read_chunks(data, end, head):
    """WAV와 AIFF. 이름과 크기를 앞에 적은 조각이 이어진다.

    data는 end바이트짜리 파일의 앞부분이다. 더 읽어 봐야 알면 거짓을 준다.
    """
    if len(data) < 12:
        return True
    outer, inner = _number(data, 0, 4), _number(data, 8, 4)
    is_aiff = outer == FORM and inner in (AIFF, AIFC)
    if not is_aiff and (outer not in (RIFF, RF64) or inner != WAVE):
        return True
    told_end = 8 + _number(data, 4, 4, is_aiff)
    kind = OTHER
    channels = rate = frames = block = 0
    long_size = -1
    at = 12
    while at + 8 <= len(data):
        name, size = _number(data, at, 4), _number(data, at + 4, 4, is_aiff)
        at += 8
        is_whole = at + size <= len(data)
        if name == FMT and size >= 16 and is_whole:
            code = _number(data, at, 2)
            channels = _number(data, at + 2, 2)
            rate = _number(data, at + 4, 4)
            block = _number(data, at + 12, 2)
            bits = _number(data, at + 14, 2)
            if code == 0xFFFE and size >= 40:
                code = _number(data, at + 24, 2)
            kind = OTHER
            if code == 1 and bits in (8, 16, 24, 32):
                kind = U8 + bits // 8 - 1
            elif code == 3 and bits in (32, 64):
                kind = F32 if bits == 32 else F64
            if channels == 0 or block != channels * bits // 8:
                kind = OTHER
        elif name == COMM and size >= 18 and is_whole:
            channels, frames = _number(data, at, 2, True), _number(data, at + 2, 4, True)
            # 1초의 표본 수가 80비트 소수로 적혀 있다.
            power = _number(data, at + 8, 2, True) - 16383
            if 0 <= power < 32:
                rate = _number(data, at + 10, 4, True) >> (31 - power)
        elif name == DS64 and size >= 16 and is_whole:
            long_size = _number(data, at + 8, 8)
        elif name in (DATA, SSND):
            if size == 0xFFFFFFFF and long_size >= 0:
                size = long_size
            if size == 0 and told_end <= at < end:
                # 처음에 적은 머리가 그대로다. 녹음하던 프로그램이 꺼진 것이고, 끝까지가 소리다.
                size = end - at
                if kind == OTHER:
                    head[FLAW] = CUT  # libsndfile은 적힌 대로 비어 있다고 본다.
            elif size > end - at:
                if size < UNKNOWN_LENGTH or size == long_size:
                    head[FLAW] = CUT
                size = end - at
            head[KIND], head[CHANNELS], head[RATE] = kind, channels, rate
            if kind != OTHER:
                head[BEGIN], frames = at, size // block
            elif not is_aiff:
                # 표본 하나가 가장 작을 때인 4비트로 어림한다.
                frames = 2 * size // max(channels, 1)
            head[FRAMES] = frames
            return True
        at += size + (size & 1)
    return len(data) >= end


@njit(cache=True, nogil=True)
def _read_flac(data, head):
    if len(data) < 42:
        return
    # 20비트의 Hz, 3비트의 채널, 5비트의 표본 크기, 36비트의 표본 수가 이어진다.
    packed = _number(data, 18, 4, True)
    head[RATE] = packed >> 12
    head[CHANNELS] = (packed >> 9 & 7) + 1
    bits = (packed >> 4 & 31) + 1
    head[FRAMES] = (packed & 15) << 32 | _number(data, 22, 4, True)
    if head[FRAMES] == 0:  # 모른다는 뜻이다. 대개 절반쯤으로 줄어든다.
        head[FRAMES] = 16 * len(data) // (head[CHANNELS] * bits)


@njit(cache=True, nogil=True)
def _read_ogg(data, head):
    """페이지를 차례로 따라가, 마지막 페이지가 다 있는지 본다.

    마지막 페이지에는 끝이라는 표시가 있어야 하지만, 그것이 없다고 끊긴 것으로 보지는 않는다.
    녹음하던 프로그램이 꺼진 파일도 페이지까지는 온전하다.
    """
    size = len(data)
    if size >= 48:
        if _number(data, 28, 8) == OPUS_HEAD:
            head[CHANNELS], head[RATE] = data[37], 48000  # 어떤 소리든 48kHz로 센다.
        elif _number(data, 28, 7) == VORBIS_HEAD:
            head[CHANNELS], head[RATE] = data[39], _number(data, 40, 4)
    at, has_ended = 0, False
    while at < size:
        left = min(size - at, 4)
        if _number(data, at, left) != OGG & ((1 << 8 * left) - 1):
            at += 1  # 뒤에 붙은 것이거나 망가진 자리다.
            continue
        after = at + 27
        if after <= size:
            after += data[at + 26]
        if after <= size:
            for i in range(at + 27, after):
                after += data[i]
        if after > size:
            head[FLAW] = CUT
            return
        flags = data[at + 5]
        if has_ended and flags & 2:
            head[FLAW] = JOINED
            return
        head[FRAMES] = max(head[FRAMES], _number(data, at + 6, 8))
        has_ended = bool(flags & 4)
        at = after


# MPEG 프레임의 1초에 몇 킬로비트인지. (MPEG1인지, 층, 머리에 적힌 번호)로 찾는다.
KILOBITS = np.zeros((2, 4, 16), np.int64)
KILOBITS[1, 1, 1:15] = 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448
KILOBITS[1, 2, 1:15] = 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384
KILOBITS[1, 3, 1:15] = 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320
KILOBITS[0, 1, 1:15] = 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256
KILOBITS[0, 2:, 1:15] = 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160


@njit(cache=True, nogil=True)
def _read_mp3(data, head):
    """프레임을 하나씩 따라가며 센다.

    길이가 적히지 않은 MP3는 libsndfile이 첫 프레임의 크기로 전체를 어림하고, 거기까지만 읽는다.
    앞에 빈 태그를 붙이면 파일이 그만큼 커 보여서 어림도 커진다. 모자라지 않을 만큼의 크기를 구한다.
    """
    size = len(data)
    start = _after_tags(data, 0)
    if start == 0 and data[0] != 0xFF:
        return
    start = _first_frame(data, start)
    if start < 0:
        return
    told = _told_frames(data, start)
    if told == 0:
        # 소리는 없고 길이도 적지 않은 프레임이다. 그다음부터가 소리다.
        start = _next_frame(data, start + _frame(data, start)[0], size, 0)
        if start < 0:
            return
    wide, each, rate, like = _frame(data, start)
    at, count, is_cut = start, 0, False
    while at < size:
        length = kind = 0
        if at + 4 <= size:
            length, _, _, kind = _frame(data, at)
        elif data[at] == 0xFF and (at + 1 == size or data[at + 1] >= 0xE0):
            is_cut = True
            break
        if not length or kind != like:
            at = _next_frame(data, at + 1, size, like)  # 뒤에 붙은 태그거나 망가진 자리다.
            if at < 0:
                break
        elif at + length > size:
            is_cut = True
            break
        else:
            count += 1
            at += length
    head[RATE], head[FRAMES] = rate, count * each
    if told > 0:
        # 끊겼는지는 풀어 보면 적힌 길이와 견줄 수 있다. 길이를 적은 프레임까지 센 프로그램도 있다.
        head[FLAW] = JOINED if count > told + 2 else 0
        return
    head[FLAW] = CUT if is_cut else 0
    head[BEGIN] = start
    head[PADDING] = max((count + 2) * (wide + 1) - (size - start), 0) + 1


@njit(cache=True, nogil=True)
def _after_tags(data, at):
    """앞에 붙은 ID3 태그들의 다음 자리. data보다 뒤일 수도 있다."""
    while at + 10 <= len(data) and _number(data, at, 3) == ID3:
        size = 0
        for i in range(6, 10):
            size = size << 7 | (data[at + i] & 127)
        at += 10 + size
    return at


@njit(cache=True, nogil=True)
def _frame(data, at):
    """(바이트 수, 표본 수, Hz, 한 파일 안에서 바뀌지 않는 부분). 프레임의 머리가 아니면 0들."""
    a, b = np.int64(data[at + 1]), np.int64(data[at + 2])
    version, layer = a >> 3 & 3, 4 - (a >> 1 & 3)
    bits, rate, extra = b >> 4, b >> 2 & 3, b >> 1 & 1
    if data[at] != 0xFF or a < 0xE0 or version == 1 or layer == 4 or bits in (0, 15) or rate == 3:
        return 0, 0, 0, 0
    is_full = version == 3
    hertz = (44100, 48000, 32000)[rate] >> (0 if is_full else 1 if version == 2 else 2)
    speed = 1000 * KILOBITS[int(is_full), layer, bits]
    like = (a & 0x1E) << 8 | rate
    if layer == 1:
        return 4 * (12 * speed // hertz + extra), 384, hertz, like
    samples = 1152 if is_full or layer == 2 else 576
    return samples // 8 * speed // hertz + extra, samples, hertz, like


@njit(cache=True, nogil=True)
def _next_frame(data, at, stop, like):
    """at부터 stop까지에서 찾은 첫 프레임의 자리. 없으면 -1. like가 0이 아니면 그 종류만 본다.

    우연히 머리처럼 생긴 바이트를 거르려고, 바로 다음에도 같은 종류가 이어지는지 본다.
    """
    end = len(data)
    while at < min(stop, end - 3):
        if data[at] == 0xFF:
            length, _, _, kind = _frame(data, at)
            if length and (not like or kind == like):
                after = at + length
                if after + 4 > end or _frame(data, after)[3] == kind:
                    return at
        at += 1
    return -1


@njit(cache=True, nogil=True)
def _first_frame(data, at):
    return _next_frame(data, at, at + FARTHEST_START, 0)


@njit(cache=True, nogil=True)
def _told_frames(data, at):
    """첫 프레임에 소리 대신 적힌 프레임의 수. 수를 적지 않았으면 0, 보통 프레임이면 -1."""
    for place in range(at + 13, min(at + 40, len(data) - 12)):
        if _number(data, place, 4) in (XING, INFO):
            return _number(data, place + 8, 4, True) if data[place + 7] & 1 else 0
    return -1
