"""JSONL 파일 쓰기. 행 하나가 한 줄이고, 잇는 일은 line_writing.py가 한다."""

import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numba import njit

from gpuprep.arrays import is_array
from gpuprep.cells import as_lists
from gpuprep.errors import FileFormatError
from gpuprep.formats.line_writing import (
    LIST,
    NULL,
    RAW,
    TEXT,
    TIME,
    LineWriter,
    Values,
    as_texts,
    glue,
)
from gpuprep.json_text import ANYTHING, DEEPEST, mark_of, skip_space, value_end


class JsonlWriter(LineWriter):
    # 원래 객체였던 글자를 객체로 되돌려 적을 수 있다.
    KEEPS_OBJECTS = True

    def __init__(self, path, schema, ends=()):
        self.check(schema)
        self._as_json = list(map(mark_of, schema))
        super().__init__(path, _prefixes(schema.names), b"}\n", ends)

    @staticmethod
    def check(schema):
        for field in schema:
            _check(field.name, field.type)

    def _values(self, batch):
        return list(map(_values, batch.columns, self._as_json))


def _check(name, kind):
    if pa.types.is_binary(kind) or pa.types.is_map(kind):
        what = "바이너리" if pa.types.is_binary(kind) else "맵"
        raise FileFormatError(
            f"JSONL에는 {what} 열({name})을 저장할 수 없습니다. "
            "select()로 빼거나 .parquet으로 저장해 주세요."
        )
    if pa.types.is_list(kind):
        _check(name, kind.value_type)
    if pa.types.is_struct(kind):
        for field in kind:
            _check(f"{name}.{field.name}", field.type)


def _prefixes(names):
    """값 앞에 붙일 `{"이름":`과 `,"이름":`."""
    words = [json.dumps(name, ensure_ascii=False) for name in names]
    return [f"{',' if i else '{'}{word}:".encode() for i, word in enumerate(words)]


def _values(values, as_json=None):
    kind, rows = values.type, len(values)
    if is_array(kind):
        return _values(as_lists(values))
    if pa.types.is_list(kind):
        found = _lists(values, as_json)
    elif pa.types.is_struct(kind):
        names = [field.name for field in kind]
        marks = as_json or {}
        parts = [_values(values.field(i), marks.get(name)) for i, name in enumerate(names)]
        text, ends = glue(parts, _prefixes(names), b"}" if names else b"{}", rows)
        found = Values(text, ends[:-1], ends[1:], np.full(rows, RAW, np.uint8))
    else:
        found = _plain(values, as_json)
    found.note_missing(values, NULL)
    return found


def _lists(values, as_json):
    rows = len(values)
    if not rows:
        return _plain(pa.array([], pa.string()), None)
    edges = values.offsets.to_numpy().astype(np.int64)
    first, count = edges[0], edges[-1] - edges[0]
    # 항목마다 쉼표를 붙여 이어 두면, 목록 하나는 그중 한 토막이다.
    items = _values(values.values.slice(first, count), as_json)
    text, ends = glue([items], [b""], b",", count)
    ends = ends[edges - first]
    return Values(text, ends[:-1], ends[1:], np.full(rows, LIST, np.uint8))


def _plain(values, as_json):
    """목록이나 객체가 아닌 값."""
    if pa.types.is_floating(values.type):
        # JSON에는 NaN과 무한대가 없다. 그대로 적으면 파일 전체를 못 읽는 도구가 많다.
        values = pc.if_else(pc.is_finite(values), values, None)
    found = as_texts(values, TIME if pa.types.is_timestamp(values.type) else TEXT)
    found.note_missing(values, NULL)
    if as_json and values.type == pa.string():
        opening = np.frombuffer(b"" if as_json == ANYTHING else as_json.encode(), np.uint8)
        again = _find_json(found.content, found.begins, found.ends, found.how, opening)
        if len(again):
            more, edges = _without_special(found.content, found.begins, found.ends, again)
            edges += len(found.content)
            found.content = np.concatenate([found.content, more])
            found.content.flags.writeable = False
            # 둘은 한 배열을 나눠 비춘 것이라, 그대로 고치면 옆 행까지 바뀐다.
            found.begins, found.ends = found.begins.copy(), found.ends.copy()
            found.begins[again], found.ends[again] = edges[:-1], edges[1:]
    return found


@njit(cache=True, nogil=True)
def _find_json(data, begins, ends, how, opening):
    """온전한 JSON인 글자는 적힌 그대로 두게 한다. opening이 있으면 그 글자로 시작하는 것만 그런다.

    NaN이나 Infinity가 들어 있어 그대로는 적을 수 없는 행의 번호들을 돌려준다.
    """
    inside = np.empty(DEEPEST, np.bool_)
    again = np.zeros(len(how), np.bool_)
    for row in range(len(how)):
        at, end = begins[row], ends[row]
        if how[row] == NULL:
            continue
        # 줄바꿈이 든 것은 한 줄에 그대로 적을 수 없다.
        at = skip_space(data, at, end, True)
        opens = at < end and not len(opening)
        for letter in opening:
            opens |= at < end and data[at] == letter
        if not opens:
            continue
        after, _ = value_end(data, at, end, inside, True)
        if after >= 0 and skip_space(data, after, end, True) == end:
            how[row] = RAW
            again[row] = _next_special(data, at, end) < end
    return np.flatnonzero(again)


@njit(cache=True, nogil=True)
def _next_special(data, begin, end):
    """온전한 JSON에서 글자 밖에 처음 나오는 NaN이나 (-)Infinity의 위치. 없으면 end."""
    quoted = False
    at = begin
    while at < end:
        byte = data[at]
        if quoted:
            if byte == 92:
                at += 1
            quoted = byte != 34
        elif byte == 34:
            quoted = True
        elif byte == 78 or byte == 73:
            return at - (byte == 73 and at > begin and data[at - 1] == 45)
        at += 1
    return end


@njit(cache=True, nogil=True)
def _without_special(data, begins, ends, rows):
    """그 행들의 NaN과 Infinity를 null로 바꾼 (바이트, 행의 경계)."""
    size = 0
    for row in rows:
        size += ends[row] - begins[row]
    out, edges = np.empty(2 * size, np.uint8), np.zeros(len(rows) + 1, np.int64)
    to = 0
    for number, row in enumerate(rows):
        at, end = begins[row], ends[row]
        while at < end:
            special = _next_special(data, at, end)
            while at < special:
                out[to] = data[at]
                at += 1
                to += 1
            if at < end:
                out[to], out[to + 1], out[to + 2], out[to + 3] = 110, 117, 108, 108
                to += 4
                at += 3 if data[at] == 78 else 9 if data[at] == 45 else 8
        edges[number + 1] = to
    return out[:to], edges
