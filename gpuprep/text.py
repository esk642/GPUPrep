"""글자 열에서 찾고 바꾸는 계산. GPU용은 gpu/text.py에 있고 규칙이 같으니 함께 고친다."""

from functools import cache

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv
from numba import njit

from gpuprep.patterns import AT_BEGIN, AT_END, BEFORE_LAST_NEWLINE
from gpuprep.threads import over_rows

# 파이썬의 str.strip()이 지우는 글자. Arrow와 libcudf가 기본으로 지우는 것은 서로 다르다.
SPACES = "\t\n\v\f\r\x1c\x1d\x1e\x1f \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
SPACES += "\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"
# 숫자나 날짜로 바꿀 때 값이 없다는 뜻으로 보는 글자들. 숫자 열을 읽을 때와 같다.
MISSING_WORDS = *pa.csv.ConvertOptions().null_values, "NaT"
MOST_BYTES = 2**31 - 1


def unpacked(values):
    """글자나 바이너리 열의 (모든 바이트, 행마다의 경계, 빈 값이 아닌지)."""
    rows = len(values)
    _, ends, content = values.buffers()
    # 행이 없는 열에는 경계도 없을 수 있다.
    ends = np.frombuffer(ends, np.int32, rows + 1, 4 * values.offset) if rows else np.zeros(1, "i4")
    valid = values.is_valid().to_numpy(zero_copy_only=False)
    parts = np.frombuffer(content or b"", np.uint8), ends, valid
    for part in parts:
        # Numba에게는 고칠 수 있는 배열과 없는 배열이 다른 자료형이다. 섞이면 두 번 컴파일한다.
        part.flags.writeable = False
    return parts


def packed(content, ends, valid, kind=None):
    """unpacked()의 반대. kind를 주지 않으면 글자 열이다."""
    if ends[-1] > MOST_BYTES:
        raise pa.ArrowInvalid(
            "만든 글자가 2GB를 넘어 한 번에 담을 수 없습니다. read(..., chunk_size=...)를 "
            "줄여 주세요"
        )
    mask = None if valid.all() else pa.py_buffer(np.packbits(valid, bitorder="little"))
    buffers = [mask, pa.py_buffer(ends.astype(np.int32, copy=False)), pa.py_buffer(content)]
    return pa.Array.from_buffers(kind or pa.string(), len(valid), buffers)


def gathered(data, start, size, known, kind=None):
    """행마다 data의 start부터 size바이트를 모은 열. known이 거짓이면 빈 값이고 크기는 0이다."""
    ends = np.concatenate([[0], np.cumsum(size)])
    if ends[-1] > MOST_BYTES:
        return packed(data, ends, known, kind)  # 만들기 전에 오류를 낸다.
    content = np.empty(ends[-1], np.uint8)

    def work(first, last):
        _copy_slices(data, start[first:last], ends[first : last + 1], content)

    over_rows(work, len(start), len(content), ends)
    return packed(content, ends, known, kind)


@njit(cache=True, nogil=True)
def _copy_slices(data, start, ends, out):
    for row in range(len(start)):
        size = ends[row + 1] - ends[row]
        out[ends[row] : ends[row + 1]] = data[start[row] : start[row] + size]


def from_bytes(values):
    """바이트를 글자로. UTF-8이 아닌 행은 무슨 글자인지 알 수 없어서 빈 값이다."""
    content, ends, valid = unpacked(values)
    size, known = np.diff(ends).astype(np.int64), valid.copy()

    def work(first, last):
        _check_utf8(content, ends[:-1][first:last], size[first:last], known[first:last])

    over_rows(work, len(values), int(ends[-1] - ends[0]), ends)
    if (known == valid).all():
        return values.view(pa.string())
    return gathered(content, ends[:-1].astype(np.int64), np.where(known, size, 0), known)


@njit(cache=True, nogil=True)
def _check_utf8(content, start, size, known):
    for row in range(len(start)):
        known[row] = known[row] and is_utf8(content, start[row], start[row] + size[row])


@njit(cache=True, nogil=True)
def is_utf8(data, at, end):
    """gpu/reading.py의 is_utf8과 같다."""
    while at < end:
        first = data[at]
        at += 1
        if first < 0x80:
            continue
        low, high = 0x80, 0xBF
        if 0xC2 <= first <= 0xDF:
            more = 1
        elif 0xE0 <= first <= 0xEF:
            more = 2
            low = 0xA0 if first == 0xE0 else low
            high = 0x9F if first == 0xED else high
        elif 0xF0 <= first <= 0xF4:
            more = 3
            low = 0x90 if first == 0xF0 else low
            high = 0x8F if first == 0xF4 else high
        else:
            return False
        if at + more > end or data[at] < low or data[at] > high:
            return False
        for i in range(at + 1, at + more):
            if data[i] & 0xC0 != 0x80:
                return False
        at += more
    return True


def shown(value):
    """오류에 보여줄 값. 칸 하나가 책 한 권일 수도 있다."""
    return repr(value if len(value) <= 80 else f"{value[:80]}...")


def strip(values):
    return pc.utf8_trim(values, characters=SPACES)


def change_case(values, kind):
    return CASES[kind](values)


def length(values):
    return pc.utf8_length(values).cast(pa.int64())


def to_number(values, kind):
    """글자 열을 정수나 소수 열로. 앞뒤의 빈칸은 무시한다."""
    texts = pc.utf8_trim(values, characters=" \t")
    missing = pc.is_in(texts, value_set=pa.array(MISSING_WORDS))
    texts = pc.if_else(missing, pa.scalar(None, pa.string()), texts)
    # Arrow는 0x1F 같은 것도 정수로 읽는다.
    good = pc.fill_null(pc.match_substring_regex(texts, NUMBERS[kind]), True)
    if pc.all(good, min_count=0).as_py():
        try:
            return pc.cast(pc.utf8_ltrim(texts, characters="+"), kind)
        except pa.ArrowInvalid:  # 64비트에 담을 수 없는 정수다.
            good = pa.array([v is None or _fits(v) for v in texts.to_pylist()])
    bad = values[pc.index(good, False).as_py()].as_py()
    what = "정수" if kind == pa.int64() else "소수"
    raise pa.ArrowInvalid(
        f"{what}로 읽을 수 없는 값이 있습니다: {shown(bad)}. 쉼표나 단위가 섞여 있으면 "
        '.replace(",", "")처럼 먼저 지워 주세요'
    )


def part(values, start, stop):
    """파이썬의 글자[start:stop]."""
    return pc.utf8_slice_codeunits(values, start or 0, stop)


def from_values(values):
    """숫자, 참/거짓, 날짜와 시각을 글자로."""
    texts = pc.cast(values, pa.string())
    if pa.types.is_timestamp(values.type):
        # 초 아래가 없는 시각은 짧게 적는다. 파이썬의 str()과 같다.
        return pc.replace_substring_regex(texts, r"\.0+(Z?)$", r"\1")
    if pa.types.is_floating(values.type):
        # Arrow는 1.0을 1로, 1e-7을 1.E-7로 적는다. 앞의 것은 다시 읽으면 정수가 된다.
        texts = pc.replace_substring(texts, ".E", "E")
        is_short = pc.match_substring_regex(texts, "^-?[0-9]+$")
        texts = pc.if_else(is_short, pc.binary_join_element_wise(texts, ".0", ""), texts)
    return texts


def _fits(digits):
    # 파이썬은 4,300자리가 넘는 수를 읽지 않으므로 자릿수부터 본다.
    size = digits.lstrip("+-0")
    return len(size) < 20 and int(size or 0) < 2**63 + (digits[0] == "-")


NUMBERS = {
    pa.int64(): r"^[+-]?[0-9]+$",
    pa.float64(): r"^[+-]?(([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?|inf)$",
}
CASES = {"lower": pc.utf8_lower, "upper": pc.utf8_upper}


@cache
def case_table(kind):
    """글자 번호마다 바뀐 글자의 번호. libcudf는 드문 글자 수백 개를 Arrow와 다르게 바꾼다."""
    letters = [i for i in range(0x20000) if not 0xD800 <= i < 0xE000]
    changed = CASES[kind](pa.array(map(chr, letters))).to_pylist()
    table = np.arange(0x20000, dtype=np.int32)
    table[letters] = [ord(letter) for letter in changed]
    return table


def contains(values, pattern):
    content, ends, valid = unpacked(values)
    following, found = _rows(pattern.forward)
    places = pattern.forward[0].shape[1]

    def work(first, last):
        rows = ends[first : last + 1], valid[first:last]
        return _contains(content, *rows, pattern.kinds, following, found, places)

    parts = over_rows(work, len(valid), int(ends[-1]) - int(ends[0]), ends)
    return pa.array(np.concatenate(parts), mask=~valid)


def find(values, pattern):
    content, ends, valid = unpacked(values)
    tables = *_rows(pattern.forward), *_rows(pattern.backward), pattern.forward[0].shape[1]

    def work(first, last):
        rows = ends[first : last + 1], valid[first:last]
        return _find(content, *rows, pattern.kinds, *tables)

    parts = over_rows(work, len(valid), int(ends[-1]) - int(ends[0]), ends)
    changed = parts[0][0] if len(parts) == 1 else np.concatenate([part[0] for part in parts])
    sizes = np.concatenate([part[1] for part in parts])
    found = np.concatenate([part[2] for part in parts])
    return packed(changed, np.concatenate([[0], np.cumsum(sizes)]), found)


def replace(values, pattern, new):
    content, ends, valid = unpacked(values)
    new = np.frombuffer(new.encode(), np.uint8)
    tables = *_rows(pattern.forward), *_rows(pattern.backward), pattern.forward[0].shape[1]

    def work(first, last):
        rows = ends[first : last + 1], valid[first:last]
        return _replace(content, *rows, new, pattern.kinds, *tables)

    parts = over_rows(work, len(valid), int(ends[-1]) - int(ends[0]), ends)
    changed = parts[0][0] if len(parts) == 1 else np.concatenate([part for part, _ in parts])
    sizes = np.concatenate([sizes for _, sizes in parts])
    return packed(changed, np.concatenate([[0], np.cumsum(sizes)]), valid)


def _rows(table):
    """상태와 자리를 하나로 합친 표. 상태 번호 대신 표의 줄 번호(상태 * places)를 적어 둔다."""
    following, found = table
    states, places, kinds = following.shape
    return (following * np.uint16(places)).reshape(states * places, kinds), found.reshape(-1)


# 아래의 안쪽 반복에서는 배열을 다른 함수에 넘기지 않는다. 넘길 때마다 Numba가 참조 횟수를 세느라
# 글자 하나에 수십 나노초가 더 든다. 그래서 글자 하나를 읽는 일을 세 번 풀어 적었다.


@njit(inline="always")
def _place(at, begin, end, newline, places):
    """글 안의 자리."""
    if places == 1:
        return 0
    place = AT_BEGIN if at == begin else 0
    if at == end:
        return place + AT_END
    return place + BEFORE_LAST_NEWLINE if at == newline else place


@njit(cache=True, nogil=True)
def _contains(content, ends, valid, kinds, following, found, places):
    result = np.zeros(len(valid), np.bool_)
    for row in range(len(valid)):
        if not valid[row]:
            continue
        begin, end = np.int64(ends[row]), np.int64(ends[row + 1])
        newline = end - 1 if end > begin and content[end - 1] == 10 else -1
        at, state = begin, places
        while state:
            spot = state + _place(at, begin, end, newline, places)
            if found[spot]:
                result[row] = True
                break
            if at == end:
                break
            letter, size = np.uint32(content[at]), 1
            if letter >= 128:
                size = min(2 if letter < 0xE0 else 3 if letter < 0xF0 else 4, end - at)
                letter &= np.uint32(0x7F >> size)
                for i in range(1, size):
                    letter = letter << np.uint32(6) | np.uint32(content[at + i] & 0x3F)
                letter = min(letter, np.uint32(len(kinds) - 1))
            state = np.int64(following[spot, kinds[letter]])
            at += size
    return result


@njit(inline="always")
def _next_match(content, begin, after, end, kinds, following, found, before, starts, places):
    """처음 일치한 바이트 범위. 없으면 첫 위치가 -1이다."""
    newline = end - 1 if end > begin and content[end - 1] == 10 else -1
    at, state, last = after, places, -1
    while state:
        spot = state + _place(at, begin, end, newline, places)
        if found[spot]:
            last = at
        if at == end:
            break
        letter, size = np.uint32(content[at]), 1
        if letter >= 128:
            size = min(2 if letter < 0xE0 else 3 if letter < 0xF0 else 4, end - at)
            letter &= np.uint32(0x7F >> size)
            for i in range(1, size):
                letter = letter << np.uint32(6) | np.uint32(content[at + i] & 0x3F)
            letter = min(letter, np.uint32(len(kinds) - 1))
        state = np.int64(following[spot, kinds[letter]])
        at += size
    first, at, state = -1, last, places if last >= 0 else 0
    while state:
        spot = state + _place(at, begin, end, newline, places)
        if starts[spot]:
            first = at
        if at == after:
            break
        at -= 1
        while at > after and content[at] & 0xC0 == 0x80:
            at -= 1
        letter = np.uint32(content[at])
        if letter >= 128:
            size = min(2 if letter < 0xE0 else 3 if letter < 0xF0 else 4, end - at)
            letter &= np.uint32(0x7F >> size)
            for i in range(1, size):
                letter = letter << np.uint32(6) | np.uint32(content[at + i] & 0x3F)
            letter = min(letter, np.uint32(len(kinds) - 1))
        state = np.int64(before[spot, kinds[letter]])
    return first, last


@njit(cache=True, nogil=True)
def _find(content, ends, valid, kinds, following, found, before, starts, places):
    """처음 일치한 범위만 복사한다. 찾지 못한 행은 빈 값이다."""
    changed = np.empty(np.int64(ends[-1]) - np.int64(ends[0]), np.uint8)
    sizes = np.zeros(len(valid), np.int64)
    exists = np.zeros(len(valid), np.bool_)
    to = 0
    for row in range(len(valid)):
        if not valid[row]:
            continue
        begin, end = np.int64(ends[row]), np.int64(ends[row + 1])
        first, last = _next_match(
            content, begin, begin, end, kinds, following, found, before, starts, places
        )
        if 0 <= first <= last:
            exists[row] = True
            sizes[row] = last - first
            for at in range(first, last):
                changed[to] = content[at]
                to += 1
    return changed[:to].copy(), sizes, exists


@njit(cache=True, nogil=True)
def _replace(content, ends, valid, new, kinds, following, found, before, starts, places):
    """(바뀐 글자들, 행마다의 크기). 크기를 미리 모르므로 모자라면 늘리며 쓴다."""
    changed = np.empty(np.int64(ends[-1]) - np.int64(ends[0]) + len(new) + 64, np.uint8)
    sizes = np.zeros(len(valid), np.int64)
    to = 0
    for row in range(len(valid)):
        if not valid[row]:
            continue
        begin, end = np.int64(ends[row]), np.int64(ends[row + 1])
        after, row_begin = begin, to
        while after < end:
            first, last = _next_match(
                content, begin, after, end, kinds, following, found, before, starts, places
            )
            # UTF-8이 깨진 글에서는 앞으로 읽은 것과 거꾸로 읽은 것이 어긋날 수 있다.
            is_found = 0 <= first < last
            if not is_found:
                first = last = end
            if to + first - after + len(new) > len(changed):
                larger = np.empty(2 * len(changed) + first - after + len(new), np.uint8)
                larger[:to] = changed[:to]
                changed = larger
            for i in range(after, first):
                changed[to] = content[i]
                to += 1
            if is_found:
                for letter in new:
                    changed[to] = letter
                    to += 1
            after = last
        sizes[row] = to - row_begin
    return changed[:to].copy(), sizes
