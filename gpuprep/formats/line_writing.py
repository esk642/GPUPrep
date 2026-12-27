"""한 줄이 한 행인 형식(CSV, JSONL)이 함께 쓰는 쓰기.

숫자와 시각을 글자로 만드는 일은 Arrow가 하고, 따옴표와 괄호를 붙여 한 줄로 잇는 일은 여기서 한다.
행마다 길이를 먼저 재고 그 자리에 열을 하나씩 채워 넣으므로, 파이썬은 열의 수만큼만 돈다.
"""

import os
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numba import njit

from gpuprep.threads import over_rows

# 스레드마다 한 번에 만드는 양. 열을 하나씩 채우므로 너무 크면 CPU 캐시를 벗어난다.
PIECE_BYTES = 4 * 1024 * 1024

# 값을 적는 방법. TEXT는 JSON의 글자, QUOTED는 CSV의 글자다. 바꿀 것이 없으면 PLAIN이 된다.
NULL, EMPTY, RAW, PLAIN, TEXT, QUOTED, REAL, TIME, LIST = range(9)


class LineWriter:
    """행마다 `앞글자 값 앞글자 값 ... 뒷글자`를 적는다. 형식마다 _values(batch)를 정한다."""

    def __init__(self, path, prefixes, suffix, ends, first_line=b""):
        self._prefixes = prefixes
        self._suffix = suffix
        self._path = path
        self._file = open(path, "ab" if ends else "wb")
        if not ends:
            self._file.write(first_line)

    def write(self, batch):
        # 큰 청크를 통째로 글자로 만들면 그만큼 RAM을 더 쓴다.
        room = PIECE_BYTES * (os.cpu_count() or 1)
        rows = max(batch.num_rows * room // max(batch.nbytes, 1), 1)
        for first in range(0, batch.num_rows, rows):
            part = batch.slice(first, rows)

            def lines(begin, end, part=part):
                values = self._values(part.slice(begin, end - begin))
                return glue(values, self._prefixes, self._suffix, end - begin)[0]

            for text in over_rows(lines, part.num_rows, part.nbytes):
                self._file.write(text)
        return True

    def save_point(self):
        self._file.flush()
        return [self._path.stat().st_size]

    def close(self):
        self._file.close()

    abort = close


@dataclass
class Values:
    """행마다 content의 어디부터 어디까지를 어떻게 적을지."""

    content: np.ndarray
    begins: np.ndarray
    ends: np.ndarray
    how: np.ndarray

    def note_missing(self, values, how):
        if values.null_count:
            self.how[values.is_null().to_numpy(zero_copy_only=False)] = how


def as_texts(values, how):
    """숫자, 시각, 글자처럼 목록이나 객체가 아닌 값. 시각과 글자를 적는 방법은 형식마다 다르다."""
    kind = values.type
    # float32의 가장 짧은 표기는 float64로 읽으면 원래의 이진 값과 다를 수 있다.
    # JSON이나 CSV를 다시 읽는 쪽은 대개 float64를 쓰므로 그 값 그대로 적는다.
    if kind == pa.float32():
        values = pc.cast(values, pa.float64())
    texts = values if kind == pa.string() else pc.cast(values, pa.string())
    rows = len(texts)
    _, edges, content = texts.buffers()
    edges = np.frombuffer(edges or bytes(4), np.int32)[texts.offset : texts.offset + rows + 1]
    edges = edges.astype(np.int64)
    if pa.types.is_floating(kind) or pa.types.is_decimal(kind) and kind.scale > 0:
        how = REAL
    elif pa.types.is_integer(kind) or pa.types.is_boolean(kind) or pa.types.is_decimal(kind):
        how = RAW
    return Values(
        np.frombuffer(content or b"\0", np.uint8),
        *(edges[:-1], edges[1:], np.full(rows, how, np.uint8)),
    )


def glue(columns, prefixes, suffix, rows):
    """행마다 `앞글자 값 앞글자 값 ... 뒷글자`로 이은 바이트와 행의 경계."""
    sizes = np.full(rows + 1, len(suffix) + sum(map(len, prefixes)), np.int64)
    sizes[0] = 0
    for column in columns:
        _measure(column.content, column.begins, column.ends, column.how, sizes[1:])
    edges = np.cumsum(sizes)
    out, cursor = np.empty(edges[-1], np.uint8), edges[:-1].copy()
    for column, prefix in zip(columns, prefixes, strict=True):
        prefix = np.frombuffer(prefix, np.uint8)
        _place(column.content, column.begins, column.ends, column.how, prefix, out, cursor)
    _finish(np.frombuffer(suffix, np.uint8), out, cursor)
    out.flags.writeable = False  # 파일에서 온 바이트와 같은 종류로 두어 컴파일을 한 번만 한다.
    return out, edges


@njit(inline="always")
def _short_escape(byte):
    """\\n처럼 두 글자로 적는 것의 둘째 글자. 없으면 0."""
    if byte == 34 or byte == 92:
        return byte
    if byte == 10:
        return np.uint8(110)
    if byte == 9:
        return np.uint8(116)
    if byte == 13:
        return np.uint8(114)
    if byte == 8:
        return np.uint8(98)
    if byte == 12:
        return np.uint8(102)
    return np.uint8(0)


@njit(cache=True, nogil=True)
def _measure(data, begins, ends, how, sizes):
    """행마다 값의 길이를 sizes에 더한다. 바꿀 것이 없는 글자는 PLAIN으로 고쳐 적는다."""
    for row in range(len(how)):
        begin, end, kind = begins[row], ends[row], how[row]
        size = end - begin
        if kind == NULL:
            size = 4
        elif kind == EMPTY:
            size = 0
        elif kind == QUOTED:
            quotes = 0
            for i in range(begin, end):
                quotes += data[i] == 34
            if not quotes:
                how[row] = PLAIN
            size += quotes + 2
        elif kind == TEXT:
            changed = 0
            for i in range(begin, end):
                changed += (data[i] < 32) | (data[i] == 34) | (data[i] == 92)
            if not changed:
                how[row] = PLAIN
            else:
                for i in range(begin, end):
                    if data[i] < 32 or data[i] == 34 or data[i] == 92:
                        size += 1 if _short_escape(data[i]) else 5
            size += 2
        elif kind == PLAIN or kind == TIME:
            size += 2
        elif kind == LIST:
            size += 1 if size else 2
        elif kind == REAL:
            size += _real_change(data, begin, end)
        sizes[row] += size


@njit(inline="always")
def _real_change(data, begin, end):
    """소수는 1이 아니라 1.0으로 적어야 다시 읽을 때도 소수다. Arrow는 1.E-7처럼도 적는다."""
    if begin == end or not 48 <= data[end - 1] <= 57:  # nan, inf
        return 0
    for i in range(begin, end):
        if data[i] == 46:
            return -1 if i + 1 < end and data[i + 1] == 69 else 0
        if data[i] == 101 or data[i] == 69:
            return 0
    return 2


@njit(cache=True, nogil=True)
def _place(data, begins, ends, how, prefix, out, cursor):
    """행마다 cursor 자리에 앞글자와 값을 적고 cursor를 옮긴다."""
    for row in range(len(how)):
        at, begin, end, kind = cursor[row], begins[row], ends[row], how[row]
        for i in range(len(prefix)):
            out[at + i] = prefix[i]
        at += len(prefix)
        if kind == NULL:
            out[at], out[at + 1], out[at + 2], out[at + 3] = 110, 117, 108, 108
            cursor[row] = at + 4
            continue
        if kind == EMPTY:
            cursor[row] = at
            continue
        if kind == QUOTED:
            out[at] = 34
            at += 1
            for i in range(begin, end):
                out[at] = data[i]
                at += 1
                if data[i] == 34:
                    out[at] = 34
                    at += 1
            out[at] = 34
            cursor[row] = at + 1
            continue
        if kind == TEXT:
            out[at] = 34
            at += 1
            for i in range(begin, end):
                byte = data[i]
                if byte >= 32 and byte != 34 and byte != 92:
                    out[at] = byte
                    at += 1
                    continue
                out[at] = 92
                short = _short_escape(byte)
                if short:
                    out[at + 1] = short
                    at += 2
                    continue
                out[at + 1], out[at + 2], out[at + 3] = 117, 48, 48
                low = byte & 15
                out[at + 4] = 48 + (byte >> 4)
                out[at + 5] = 48 + low if low < 10 else 87 + low
                at += 6
            out[at] = 34
            cursor[row] = at + 1
            continue

        closing = 0
        if kind == PLAIN or kind == TIME:
            out[at] = closing = 34
            at += 1
        elif kind == LIST:
            out[at], closing = 91, 93
            at += 1
            end -= end > begin  # 마지막 쉼표
        for i in range(end - begin):
            out[at + i] = data[begin + i]
        if kind == TIME:  # 날짜와 시각 사이의 빈칸을 T로. 연도는 네 자리가 아닐 수도 있다.
            space = at
            while space < at + end - begin and out[space] != 32:
                space += 1
            if space < at + end - begin:
                out[space] = 84
        at += end - begin
        if kind == REAL:
            change = _real_change(data, begin, end)
            if change == 2:
                out[at], out[at + 1] = 46, 48
            elif change == -1:
                dot = at - 1
                while out[dot] != 46:
                    dot -= 1
                for i in range(dot, at - 1):
                    out[i] = out[i + 1]
            at += change
        if closing:
            out[at] = closing
            at += 1
        cursor[row] = at


@njit(cache=True, nogil=True)
def _finish(suffix, out, cursor):
    for row in range(len(cursor)):
        for i in range(len(suffix)):
            out[cursor[row] + i] = suffix[i]
