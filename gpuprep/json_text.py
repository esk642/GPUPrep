"""글로 적힌 JSON에서 값의 자리를 찾고 글자를 푼다. JSONL을 읽을 때와 글자 열에서 키를 꺼낼 때 쓴다.

GPU용은 gpu/json_text.py에 있고 규칙이 같으니 함께 고친다. 문법은 파이썬의 json과 같다. NaN과
Infinity도 받는다.

짝이 없는 \\ud83d 같은 것은 UTF-8로 적을 수 없어서 알 수 없는 글자(U+FFFD)로 바꾼다.
"""

import json

import numpy as np
import pyarrow as pa
from numba import njit

from gpuprep.text import packed, shown, unpacked
from gpuprep.threads import over_rows

# 값의 종류
MISSING, INTEGER, REAL, TRUE, FALSE, PLAIN, ESCAPED, NESTED, SPECIAL = range(9)
DEEPEST = 1000

QUOTE, BACKSLASH = 34, 92

# 글자 열에 적힌 그대로의 JSON이 들어 있다는 표시. JSONL로 저장할 때 원래 모양으로 돌려놓는다.
# 값은 되돌릴 것이 시작하는 글자들이다. 나머지는 글자였을 수 있어서 글자로 둔다.
MARK = b"json"
OBJECTS = "{["
ANYTHING = "anything"  # 글자가 하나도 없는 열이라 숫자와 참/거짓도 그대로다.


def together_as_json(marks):
    """표시(없으면 None)가 다른 값들을 한 열에 모았을 때의 표시.

    키마다 표시가 다른 객체는 표시도 dict다(키 → 표시).
    """
    marks = list(marks)
    if any(isinstance(mark, dict) for mark in marks):
        keys = {key for mark in marks for key in mark or ()}
        return {key: together_as_json((mark or {}).get(key) for mark in marks) for key in keys}
    if len(set(marks)) == 1:
        return marks[0]
    # 글자였을 수 있는 숫자는 되돌리지 않고, 어느 쪽에서든 객체나 목록이었던 것만 되돌린다.
    opening = "".join(OBJECTS if mark == ANYTHING else mark or "" for mark in marks)
    return "".join(letter for letter in OBJECTS if letter in opening) or None


def marked(schema, marks):
    """marks(열 이름 → 표시)를 적어 넣은 schema. 저장하는 쪽이 mark_of()로 읽는다."""
    fields = [
        field.with_metadata({MARK: json.dumps(marks[field.name])})
        if marks.get(field.name)
        else field
        for field in schema
    ]
    return pa.schema(fields)


def mark_of(field):
    return json.loads((field.metadata or {}).get(MARK, b"null"))


@njit(inline="always")
def skip_space(data, at, end, lines):
    """lines면 줄바꿈은 빈칸이 아니라 줄의 끝이다."""
    while at < end and (
        data[at] == 32 or data[at] == 9 or data[at] == 13 or (data[at] == 10 and not lines)
    ):
        at += 1
    return at


@njit(cache=True, nogil=True)
def string_end(data, at, end):
    """따옴표로 시작하는 글자가 (끝난 다음 위치, \\\\가 있는지). 잘못됐으면 위치가 -1이다."""
    if at >= end or data[at] != QUOTE:
        return -1, False
    escaped = False
    at += 1
    while at < end:
        byte = data[at]
        if byte == QUOTE:
            return at + 1, escaped
        if byte < 32:
            return -1, False
        at += 1
        if byte == BACKSLASH:
            escaped = True
            if at >= end:
                return -1, False
            byte = data[at]
            at += 1
            if byte == 117:  # u
                if at + 4 > end:
                    return -1, False
                for i in range(at, at + 4):
                    if _hex(data[i]) < 0:
                        return -1, False
                at += 4
            elif _simple_escape(byte) < 0:
                return -1, False
    return -1, False


@njit(inline="always")
def _hex(byte):
    if 48 <= byte <= 57:
        return np.int64(byte) - 48
    lower = byte | 32
    return np.int64(lower) - 87 if 97 <= lower <= 102 else -1


@njit(cache=True, nogil=True)
def _simple_escape(byte):
    if byte in (34, 92, 47):  # " \ /
        return np.int64(byte)
    if byte == 110:
        return 10
    if byte == 116:
        return 9
    if byte == 114:
        return 13
    if byte == 98:
        return 8
    if byte == 102:
        return 12
    return -1


@njit(cache=True, nogil=True)
def _word(data, at, end, word):
    if at + len(word) > end:
        return False
    for i in range(len(word)):
        if data[at + i] != word[i]:
            return False
    return True


@njit(cache=True, nogil=True)
def _scalar_end(data, at, end):
    """글자, 숫자, true 같은 값 하나가 (끝난 다음 위치, 종류)."""
    if at >= end:
        return -1, 0
    byte = data[at]
    if byte == QUOTE:
        after, escaped = string_end(data, at, end)
        return after, (ESCAPED if escaped else PLAIN) if after >= 0 else 0
    if byte == 116:
        return (at + 4, TRUE) if _word(data, at, end, b"true") else (-1, 0)
    if byte == 102:
        return (at + 5, FALSE) if _word(data, at, end, b"false") else (-1, 0)
    if byte == 110:
        return (at + 4, MISSING) if _word(data, at, end, b"null") else (-1, 0)
    if byte == 78:
        return (at + 3, SPECIAL) if _word(data, at, end, b"NaN") else (-1, 0)
    if byte == 45:
        at += 1
    if at < end and data[at] == 73:
        return (at + 8, SPECIAL) if _word(data, at, end, b"Infinity") else (-1, 0)
    first = at
    at = _digits_end(data, at, end)
    if at == first or (data[first] == 48 and at > first + 1):
        return -1, 0
    found = INTEGER
    if at < end and data[at] == 46:
        first = at + 1
        at = _digits_end(data, first, end)
        found = REAL
        if at == first:
            return -1, 0
    if at < end and data[at] | 32 == 101:  # e
        at += 1
        if at < end and (data[at] == 43 or data[at] == 45):
            at += 1
        first = at
        at = _digits_end(data, first, end)
        found = REAL
        if at == first:
            return -1, 0
    return at, found


@njit(inline="always")
def _digits_end(data, at, end):
    while at < end and 48 <= data[at] <= 57:
        at += 1
    return at


@njit(cache=True, nogil=True)
def value_end(data, at, end, inside, lines):
    """값 하나가 (끝난 다음 위치, 종류). 객체와 목록은 속까지 문법을 확인한다.

    inside는 지금 열려 있는 것마다 객체인지를 적어 둘 자리다. 너무 깊으면 (-1, 1)이다.
    """
    if at < end and data[at] != 123 and data[at] != 91:
        return _scalar_end(data, at, end)
    depth = 0
    while True:
        # 값이 와야 하는 자리
        at = skip_space(data, at, end, lines)
        if at >= end:
            return -1, 0
        opened = data[at] == 123 or data[at] == 91
        if opened:
            if depth == len(inside):
                return -1, 1
            inside[depth] = data[at] == 123
            depth += 1
            at = skip_space(data, at + 1, end, lines)
        else:
            at, _ = _scalar_end(data, at, end)
            if at < 0:
                return -1, 0
        # 닫히는 만큼 닫고, 다음 값이 올 자리까지 간다.
        while True:
            at = skip_space(data, at, end, lines)
            if at >= end:
                return -1, 0
            if data[at] == (125 if inside[depth - 1] else 93):
                at += 1
                depth -= 1
                opened = False
                if not depth:
                    return at, NESTED
                continue
            if not opened:
                if data[at] != 44:
                    return -1, 0
                at = skip_space(data, at + 1, end, lines)
            if inside[depth - 1]:
                at, _ = string_end(data, at, end)
                if at < 0:
                    return -1, 0
                at = skip_space(data, at, end, lines)
                if at >= end or data[at] != 58:
                    return -1, 0
                at += 1
            break


@njit(cache=True, nogil=True)
def decode(data, at, end, out):
    """at의 바이트나 \\\\로 시작하는 표기 하나를 out에 풀고 (다음 위치, 바이트 수)."""
    if data[at] != BACKSLASH:
        out[0] = data[at]
        return at + 1, 1
    if data[at + 1] != 117:
        out[0] = _simple_escape(data[at + 1])
        return at + 2, 1
    letter = _unit(data, at + 2)
    at += 6
    if 0xD800 <= letter < 0xE000:
        paired = letter < 0xDC00 and at + 6 <= end and data[at] == BACKSLASH and data[at + 1] == 117
        low = _unit(data, at + 2) if paired else 0
        if 0xDC00 <= low < 0xE000:
            letter = 0x10000 + ((letter - 0xD800) << 10) + (low - 0xDC00)
            at += 6
        else:
            letter = 0xFFFD
    count = 1 if letter < 0x80 else 2 if letter < 0x800 else 3 if letter < 0x10000 else 4
    for i in range(count - 1, 0, -1):
        out[i] = 0x80 | (letter & 0x3F)
        letter >>= 6
    out[0] = letter if count == 1 else ((0xF00 >> count) & 0xFF) | letter
    return at, count


@njit(inline="always")
def _unit(data, at):
    letter = np.int64(0)
    for i in range(4):
        letter = letter << 4 | _hex(data[at + i])
    return letter


@njit(cache=True, nogil=True)
def same_when_decoded(data, at, end, names, first, last):
    letter = np.empty(4, np.uint8)
    while at < end:
        at, count = decode(data, at, end, letter)
        if first + count > last:
            return False
        for i in range(count):
            if letter[i] != names[first + i]:
                return False
        first += count
    return first == last


@njit(cache=True, nogil=True)
def gather(data, start, size, kind):
    """(값들을 이은 바이트, 행마다의 경계). 글자는 풀고, 나머지는 적힌 그대로 둔다."""
    # 풀면 늘 짧아진다.
    out = np.empty(size.astype(np.int64).sum() + 4, np.uint8)
    ends = np.empty(len(start) + 1, np.int32)
    ends[0] = to = 0
    letter = np.empty(4, np.uint8)
    for row in range(len(start)):
        at = np.int64(start[row])
        end = at + size[row]
        if kind[row] == ESCAPED:
            while at < end:
                if data[at] != BACKSLASH:
                    out[to] = data[at]
                    to += 1
                    at += 1
                    continue
                at, count = decode(data, at, end, letter)
                for i in range(count):
                    out[to + i] = letter[i]
                to += count
        else:
            for i in range(at, end):
                out[to] = data[i]
                to += 1
        ends[row + 1] = to
    return out[:to].copy(), ends


@njit(cache=True, nogil=True)
def count_items(data, start, size, kind):
    """(행마다의 경계, 목록이 아닌 첫 행이나 -1). 문법은 이미 확인한 값이다."""
    inside = np.empty(DEEPEST, np.bool_)
    ends = np.zeros(len(start) + 1, np.int64)
    for row in range(len(start)):
        found = 0
        if kind[row] != MISSING:
            at = np.int64(start[row])
            end = at + size[row]
            if kind[row] != NESTED or data[at] != 91:  # [
                return ends, row
            at = skip_space(data, at + 1, end, False)
            while data[at] != 93:  # ]
                at, _ = value_end(data, at, end, inside, False)
                at = skip_space(data, at, end, False)
                if data[at] == 44:
                    at = skip_space(data, at + 1, end, False)
                found += 1
        ends[row + 1] = ends[row] + found
    return ends, -1


@njit(cache=True, nogil=True)
def find_items(data, start, kind, ends):
    """목록에 든 항목마다 (자리, 크기, 종류)."""
    inside = np.empty(DEEPEST, np.bool_)
    count = ends[-1]
    starts, sizes = np.empty(count, np.uint32), np.empty(count, np.uint32)
    kinds = np.empty(count, np.uint8)
    for row in range(len(start)):
        at = np.int64(start[row]) + 1
        for item in range(ends[row], ends[row + 1]):
            at = skip_space(data, at, len(data), False)
            after, kinds[item] = value_end(data, at, len(data), inside, False)
            _note(starts, sizes, item, at, after, kinds[item])
            at = skip_space(data, after, len(data), False) + 1
    return starts, sizes, kinds


@njit(inline="always")
def _note(starts, sizes, i, at, after, kind):
    quoted = kind == PLAIN or kind == ESCAPED
    empty = kind == MISSING
    starts[i] = 0 if empty else at + quoted
    sizes[i] = 0 if empty else after - at - 2 * quoted


def field(values, key):
    """글로 적힌 객체에서 key의 값. 글자는 풀고 나머지는 적힌 그대로다. 객체가 아니면 빈 값이다."""
    if not len(values):
        return values
    content, ends, valid = unpacked(values)
    key = np.frombuffer(key.encode(), np.uint8)

    def work(first, last):
        rows = ends[first : last + 1], valid[first:last]
        start, size, kind, broken = _find_key(content, *rows, key)
        if broken >= 0:
            bad = shown(values[first + broken].as_py())
            raise pa.ArrowInvalid(f"객체로 읽을 수 없는 글이 있습니다: {bad}")
        return text_array(kind, *gather(content, start, size, kind))

    return pa.concat_arrays(over_rows(work, len(valid), int(ends[-1]) - int(ends[0]), ends))


def text_array(kind, content, ends):
    """gather()의 결과로 만든 글자 열."""
    return packed(content, ends, kind != MISSING)


@njit(cache=True, nogil=True)
def _find_key(data, ends, valid, key):
    """행마다 key의 값의 (자리, 크기, 종류)와, 잘못 적힌 첫 행(없으면 -1)."""
    rows = len(valid)
    inside = np.empty(DEEPEST, np.bool_)
    starts, sizes = np.zeros(rows, np.uint32), np.zeros(rows, np.uint32)
    kinds = np.zeros(rows, np.uint8)
    for row in range(rows):
        if not valid[row]:
            continue
        end = np.int64(ends[row + 1])
        at = skip_space(data, np.int64(ends[row]), end, False)
        if at >= end or data[at] != 123:  # {
            continue
        at = skip_space(data, at + 1, end, False)
        closed = at < end and data[at] == 125  # }
        at += closed
        while not closed:
            name = at
            after, escaped = string_end(data, at, end)
            if after < 0:
                return starts, sizes, kinds, row
            if escaped:
                same = same_when_decoded(data, name + 1, after - 1, key, 0, len(key))
            else:
                same = after - name - 2 == len(key)
                i = 0
                while same and i < len(key):
                    same = data[name + 1 + i] == key[i]
                    i += 1
            at = skip_space(data, after, end, False)
            if at >= end or data[at] != 58:  # :
                return starts, sizes, kinds, row
            at = skip_space(data, at + 1, end, False)
            after, kind = value_end(data, at, end, inside, False)
            if after < 0:
                return starts, sizes, kinds, row
            if same:
                kinds[row] = kind
                _note(starts, sizes, row, at, after, kind)
            at = skip_space(data, after, end, False)
            if at >= end or (data[at] != 44 and data[at] != 125):
                return starts, sizes, kinds, row
            closed = data[at] == 125
            at += 1
            if not closed:
                at = skip_space(data, at, end, False)
        if skip_space(data, at, end, False) < end:
            return starts, sizes, kinds, row
    return starts, sizes, kinds, -1
