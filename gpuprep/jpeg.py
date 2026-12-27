"""JPEG 파일의 머리 읽기. GPU가 그림을 풀 때 필요한 표와 크기를 찾는다.

    표시(FF xx) | 길이 | 내용 | 표시 | 길이 | 내용 | ... | SOS | 압축된 그림 | EOI

흔한 모양(baseline, 8비트, 흑백이나 YCbCr, 한 번에 다 적은 것)만 받는다. 조금이라도 다르면 usable을
0으로 두고 CPU의 Pillow에 맡긴다. 여기서 손상됐다고 판단하지 않는다.
"""

import numpy as np
from numba import njit

from gpuprep.threads import over_rows

# 그림마다의 정보. gpu/images.py의 커널도 이 순서로 읽는다.
FIELDS = (
    "usable",
    "width",
    "height",
    "colors",  # 1이면 흑백, 3이면 YCbCr
    "across",  # 밝기가 색보다 가로로 몇 배 촘촘한지. 1이나 2
    "down",
    "scan",  # 압축된 그림이 시작하는 자리
    "stop",  # 파일의 끝
    "restart",  # 몇 묶음마다 처음부터 다시 시작하는지. 0이면 그런 것이 없다
    "turn",  # 어느 쪽으로 돌려 봐야 하는지 (EXIF)
)
(F_USABLE, F_WIDTH, F_HEIGHT, F_COLORS, F_ACROSS, F_DOWN, F_SCAN, F_STOP, F_RESTART, F_TURN) = (
    range(len(FIELDS))
)

# 부호 앞 9비트로 바로 찾는 표. 칸은 (부호의 길이 << 8 | 값)이고, 더 긴 부호면 0이다.
FAST_BITS = 9
FAST = 1 << FAST_BITS
# 표 하나: 바로 찾는 칸, 길이마다 가장 큰 부호 + 1(16비트로 맞춤), 값의 자리, 값 256개.
CODE_SIZE = FAST + 18 + 17 + 256
CODES = 4  # 밝기의 DC, 색의 DC, 밝기의 AC, 색의 AC

# 지그재그로 적힌 순서를 원래 자리로.
NATURAL = np.array(
    [
        *(0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5),
        *(12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28),
        *(35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51),
        *(58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63),
    ],
    np.int32,
)

# 그림 하나의 양자화 표와 부호 표가 쓰는 바이트.
TABLE_BYTES = 4 * (2 * 64 + CODES * CODE_SIZE)

SMALLEST = 16  # 이보다 작으면 libjpeg이 색을 늘리는 방법이 달라지는 경우가 있다.

# EXIF에서 사진을 어느 쪽으로 돌려 봐야 하는지 적는 번호.
ORIENTATION = 0x0112
NO_TURN = -1


def read_heads(data, ends):
    """data[ends[i]:ends[i+1]]마다의 정보."""
    count = len(ends) - 1
    info = np.zeros((count, len(FIELDS)), np.int64)
    over_rows(lambda a, b: _read_infos(data, ends, info, a, b), count, count * TABLE_BYTES)
    return info


def read_tables(data, ends, numbers):
    """numbers번째 그림마다 (양자화 표, 부호 표).

    작은 그림에서는 파일보다 표가 커서, 한꺼번에 풀 그림의 것만 그때그때 만든다.
    """
    count = len(numbers)
    steps = np.zeros((count, 2, 64), np.int32)
    codes = np.zeros((count, CODES, CODE_SIZE), np.int32)
    size = count * TABLE_BYTES
    over_rows(lambda a, b: _read_tables(data, ends, numbers, steps, codes, a, b), count, size)
    return steps, codes


@njit(cache=True, nogil=True)
def _read_infos(data, ends, info, first, last):
    steps = np.zeros((2, 64), np.int32)
    codes = np.zeros((CODES, CODE_SIZE), np.int32)
    for i in range(first, last):
        begin, end = ends[i], ends[i + 1]
        if _read_one(data[begin:end], info[i], steps, codes):
            info[i, F_USABLE] = 1
            info[i, F_SCAN] += begin
            info[i, F_STOP] = end


@njit(cache=True, nogil=True)
def _read_tables(data, ends, numbers, steps, codes, first, last):
    info = np.zeros(len(FIELDS), np.int64)
    for i in range(first, last):
        begin, end = ends[numbers[i]], ends[numbers[i] + 1]
        _read_one(data[begin:end], info, steps[i], codes[i])


@njit(cache=True, nogil=True)
def _read_one(data, info, steps, codes):
    size = len(data)
    if size < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return False
    all_steps = np.zeros((4, 64), np.int32)
    has_steps = np.zeros(4, np.bool_)
    all_codes = np.zeros((8, CODE_SIZE), np.int32)
    has_codes = np.zeros(8, np.bool_)
    ids = np.zeros(3, np.int64)
    tables = np.zeros(3, np.int64)
    colors = 0
    jfif = adobe = False
    transform = -1
    turn = NO_TURN
    has_exif = has_xmp_turn = False
    at = 2
    while True:
        if at + 4 > size or data[at] != 0xFF:
            return False
        kind = data[at + 1]
        if kind == 0xFF:  # 표시 앞을 FF로 채워도 된다.
            at += 1
            continue
        length = (np.int64(data[at + 2]) << 8) | data[at + 3]
        body, after = at + 4, at + 2 + length
        if length < 2 or after > size:
            return False
        at = after
        if kind == 0xDB:
            while body < after:
                wide, number = data[body] >> 4, data[body] & 15
                each = 2 if wide else 1
                if wide > 1 or number > 3 or body + 1 + 64 * each > after:
                    return False
                for k in range(64):
                    spot = body + 1 + k * each
                    value = np.int64(data[spot])
                    if wide:
                        value = value << 8 | data[spot + 1]
                    all_steps[number, NATURAL[k]] = value
                has_steps[number] = True
                body += 1 + 64 * each
        elif kind == 0xC4:
            while body < after:
                group, number = data[body] >> 4, data[body] & 15
                if group > 1 or number > 3 or body + 17 > after:
                    return False
                used = _make_codes(data[body + 1 : after], all_codes[group * 4 + number])
                if used < 0:
                    return False
                if group == 0:
                    for k in range(16, used):
                        if data[body + 1 + k] > 15:
                            return False
                has_codes[group * 4 + number] = True
                body += 1 + used
        elif kind == 0xDD:
            if length != 4:
                return False
            info[F_RESTART] = (np.int64(data[body]) << 8) | data[body + 1]
        elif kind == 0xC0:
            if colors or length < 8 or data[body] != 8:
                return False
            info[F_HEIGHT] = (np.int64(data[body + 1]) << 8) | data[body + 2]
            info[F_WIDTH] = (np.int64(data[body + 3]) << 8) | data[body + 4]
            colors = np.int64(data[body + 5])
            if colors not in (1, 3) or length != 8 + 3 * colors:
                return False
            for c in range(colors):
                spot = body + 6 + 3 * c
                ids[c], tables[c] = data[spot], data[spot + 2]
                across, down = data[spot + 1] >> 4, data[spot + 1] & 15
                if tables[c] > 3 or not (1 <= across <= 4 and 1 <= down <= 4):
                    return False
                if c == 0:
                    info[F_ACROSS], info[F_DOWN] = across, down
                elif across != 1 or down != 1:
                    return False
            if colors == 1:
                # 색이 하나면 촘촘함은 아무 뜻이 없다.
                info[F_ACROSS] = info[F_DOWN] = 1
            elif (info[F_ACROSS], info[F_DOWN]) not in ((1, 1), (2, 1), (2, 2)):
                return False
        elif kind == 0xE0:
            if length >= 16 and _is(data, body, b"JFIF\0"):
                jfif = True
        elif kind == 0xEE:
            if length >= 14 and _is(data, body, b"Adobe"):
                adobe, transform = True, data[body + 11]
        elif kind == 0xE1:
            if length >= 8 and _is(data, body, b"Exif\0\0"):
                if has_exif:
                    return False
                has_exif = True
                turn = find_turn(data[body + 6 : after])
                if turn == 0:
                    return False
            elif _has_xmp_turn(data[body:after]):
                has_xmp_turn = True
        elif kind == 0xDA:
            break
        elif not (0xE0 <= kind <= 0xEF or kind == 0xFE):
            return False  # progressive 등
    if not colors or length != 6 + 2 * colors or data[body] != colors:
        return False
    for c in range(colors):
        chosen = data[body + 2 + 2 * c]
        dc, ac = chosen >> 4, chosen & 15
        if data[body + 1 + 2 * c] != ids[c] or dc > 3 or ac > 3:
            return False
        if not (has_codes[dc] and has_codes[4 + ac] and has_steps[tables[c]]):
            return False
        if c == 2:
            # 두 색은 거의 언제나 같은 표를 쓴다.
            if chosen != data[body + 4] or tables[2] != tables[1]:
                return False
        else:
            codes[c] = all_codes[dc]
            codes[2 + c] = all_codes[4 + ac]
            steps[c] = all_steps[tables[c]]
    spot = body + 1 + 2 * colors
    if data[spot] != 0 or data[spot + 1] != 63 or data[spot + 2] != 0:
        return False
    if colors == 3 and not jfif:
        if adobe:
            if transform != 1:
                return False
        elif ids[0] != 1 or ids[1] != 2 or ids[2] != 3:
            return False
    if min(info[F_WIDTH], info[F_HEIGHT]) < SMALLEST:
        return False
    if turn == NO_TURN and has_xmp_turn:
        return False
    info[F_TURN] = 1 if turn == NO_TURN else turn
    info[F_COLORS] = colors
    info[F_SCAN] = after
    return True


@njit(cache=True, nogil=True)
def _is(data, at, wanted):
    if at + len(wanted) > len(data):
        return False
    for i in range(len(wanted)):
        if data[at + i] != wanted[i]:
            return False
    return True


@njit(cache=True, nogil=True)
def _make_codes(data, table):
    """길이마다의 개수 16칸과 값들을 읽어 표를 만든다. 쓴 바이트 수를 주고, 잘못됐으면 -1."""
    total = 0
    for i in range(16):
        total += data[i]
    if total > 256 or 16 + total > len(data):
        return -1
    table[:] = 0
    longest = FAST
    first = FAST + 18
    values = first + 17
    code = found = 0
    for length in range(1, 17):
        count = np.int64(data[length - 1])
        table[first + length] = found - code
        for _ in range(count):
            value = data[16 + found]
            table[values + found] = value
            if length <= FAST_BITS:
                low = code << (FAST_BITS - length)
                if low + (1 << (FAST_BITS - length)) > FAST:
                    return -1
                table[low : low + (1 << (FAST_BITS - length))] = length << 8 | value
            code += 1
            found += 1
        if count and code >= 1 << length:
            return -1  # 1로만 된 부호는 쓰지 않기로 되어 있다.
        table[longest + length] = code << (16 - length)
        code <<= 1
    table[longest + 17] = 1 << 30
    return 16 + total


@njit(cache=True, nogil=True)
def find_turn(tiff):
    """EXIF에 적힌 방향(1~8). 적혀 있지 않으면 NO_TURN, 읽기 어려우면 0. images.py도 함께 쓴다."""
    size = len(tiff)
    if size < 8:
        return 0
    little = tiff[0] == 0x49
    if tiff[0] != tiff[1] or tiff[0] not in (0x49, 0x4D):
        return 0
    at = _number(tiff, 4, 4, little)
    if _number(tiff, 2, 2, little) != 42 or at + 2 > size:
        return 0
    for i in range(_number(tiff, at, 2, little)):
        spot = at + 2 + 12 * i
        if spot + 12 > size:
            return 0
        if _number(tiff, spot, 2, little) == ORIENTATION:
            if _number(tiff, spot + 2, 2, little) != 3 or _number(tiff, spot + 4, 4, little) != 1:
                return 0
            turn = _number(tiff, spot + 8, 2, little)
            return turn if 1 <= turn <= 8 else 0
    return NO_TURN


@njit(cache=True, nogil=True)
def _has_xmp_turn(data):
    for spot in range(len(data) - 16):
        if data[spot] == 0x74 and _is(data, spot, b"tiff:Orientation"):
            return True
    return False


@njit(cache=True, nogil=True)
def _number(data, at, size, little):
    total = np.int64(0)
    for i in range(size):
        total = total << 8 | data[at + (size - 1 - i if little else i)]
    return total
