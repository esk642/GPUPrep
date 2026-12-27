"""JSONL 파일 읽기. 한 줄에 JSON 객체 하나가 행 하나이고, 키가 열 이름이다.

CSV처럼 자료형은 앞부분 1MB와 뒤쪽 몇 군데를 보고 처음에 한 번만 정한다. JSON에는 숫자와 글자가
구별되어 있으므로 "00123"은 글자이고, 짐작할 것은 열마다 어떤 종류가 섞여 있는지뿐이다.

- 줄에 없는 키와 null은 빈 값이다.
- 목록은 목록 열이 된다. 안에 든 것의 자료형도 열과 같은 방법으로 정한다.
- 객체와 종류가 섞인 것은 글자로 읽고, 글자가 아닌 값은 파일에 적힌 그대로 둔다. 객체는 줄마다
  키가 다를 수 있어서 열의 모양을 미리 정하지 않는다. 키는 `col("열")["키"]`가 꺼낸다.
- 같은 키가 한 줄에 여러 번 나오면 파이썬처럼 마지막 것을 쓴다.
"""

import json
import re
from contextlib import suppress

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from gpuprep import json_text, lists
from gpuprep.errors import FileFormatError
from gpuprep.exact_sum import LARGEST_EXACT
from gpuprep.formats.jsonl import cpu
from gpuprep.formats.line_reading import BOM, LineReader, one_batch, short
from gpuprep.formats.sampling import (
    chosen_types,
    first_lines,
    innermost,
    later_lines,
    type_name,
    written_type,
)
from gpuprep.json_text import ANYTHING, OBJECTS, mark_of
from gpuprep.threads import over_rows

SMALLEST, LARGEST = -(2**63), 2**63 - 1
MOST_DIGITS = len(str(SMALLEST))

# 목록 안의 목록이 이보다 깊으면 글자로 둔다. 자료형이 너무 깊은 Parquet은 다시 읽을 수 없다.
DEEPEST_LISTS = 32

# 자료형마다 받을 수 있는 값의 종류. 글자 열은 모두 받는다.
ACCEPTS = {
    pa.int64(): (json_text.MISSING, json_text.INTEGER),
    pa.float64(): (json_text.MISSING, json_text.INTEGER, json_text.REAL, json_text.SPECIAL),
    pa.bool_(): (json_text.MISSING, json_text.TRUE, json_text.FALSE),
    pa.null(): (json_text.MISSING,),
}
TEXTS = (json_text.PLAIN, json_text.ESCAPED, json_text.NESTED)


class JsonlReader(LineReader):
    OPTIONS = ("types",)
    ADVICE = "한 줄에 객체 하나씩 적힌 파일인지 확인해 주세요."
    # 값이 없는 키를 아예 적지 않는 파일이 많아서, 나뉜 파일끼리 열이 달라도 빈 값으로 채운다.
    keys_can_be_missing = True

    def __init__(self, path, types=None):
        super().__init__(path)
        found, whole = self._look()
        chosen = chosen_types(types or {}, lists=True)
        # 앞부분에 없던 키도 types에 적으면 열이 된다.
        names = dict.fromkeys([*found, *chosen])
        if not names:
            raise FileFormatError(
                f"{self.name}에 데이터가 없어 어떤 열이 있는지 알 수 없습니다. "
                "빈 파일이면 빼고 읽어 주세요."
            )
        self.schema = pa.schema([(name, chosen.get(name) or found[name].type()) for name in names])
        self.guessed = set(found) - set(chosen)
        self.blank = {name for name in self.guessed if found[name].tells_nothing()}
        # 표본에 값이 없던 열은 무엇이 나올지 모르니 객체일 때만 객체로 본다.
        marks = {name: found[name].as_json(whole) if name in found else OBJECTS for name in names}
        # 숫자를 글자로 읽으라고 정한 열은 글자로 저장하는 것이 맞다.
        marks |= {name: OBJECTS for name in chosen if marks[name]}
        self.as_json = {name: mark for name, mark in marks.items() if mark}
        # 자료형은 글자지만 숫자와 참/거짓만 있다고 보고 읽는 열. 글자가 나오면 되돌릴 수 없다.
        self.wordless = set() if whole else {n for n in self.guessed if found[n].is_wordless()}

    def _look(self):
        """(열 이름마다 파일의 몇 군데에서 본 값의 종류(Seen), 파일을 다 봤는지)."""
        sample, whole = first_lines(self.path, self.lines_end, self.unfinished)
        self.body = len(BOM) if sample[: len(BOM)].tobytes() == BOM else 0
        # 잘못된 줄은 뒤에 있을 때와 똑같은 기준으로 가린다.
        nothing = np.empty((0, 0), np.uint32), np.empty((0, 0), np.uint32), np.empty((0, 0), "u1")
        tables = Names(pa.schema([]), pa.schema([])).tables
        _, problem, at = cpu.scan(sample, self.body, len(sample), *tables, False, *nothing)
        if problem:
            raise self.explain(_line(sample, at), at, problem == cpu.TOO_DEEP)
        found = {}
        position = self.body
        for line in sample[self.body :].tobytes().split(b"\n"):
            try:
                self._note_kinds(line, found)
            except RecursionError:  # 옛 파이썬의 json은 1000겹이 되기 조금 전에 포기한다.
                raise self.explain(line, position, too_deep=True) from None
            position += len(line) + 1
        if not whole:
            for lines in later_lines(self.path, self.size, len(sample)):
                for line in lines.split(b"\n"):
                    with suppress(RecursionError):
                        self._note_kinds(line, found)
        return found, whole

    def _note_kinds(self, line, found):
        # 뒤쪽의 모양이 이상한 줄은 지나간다. 오류는 그 줄을 읽을 때 난다.
        try:
            row = json.loads(line.decode(errors="replace").strip(" \t\r\n"), parse_int=_integer)
        except ValueError:
            return
        if not isinstance(row, dict):
            return
        if any("\ufffd" in name for name in row) and not _is_utf8(line):
            raise self.not_utf8("열 이름이")
        for name, value in row.items():
            found.setdefault(_clean(name), Seen()).add(value)

    def read_as(self, schema):
        same = super().read_as(schema)
        # 다른 파일에 글자가 있는 열이면 여기에도 글자가 있어도 된다.
        same.wordless = {n for n in self.wordless if mark_of(schema.field(n)) == ANYTHING}
        return same

    def gpu_decoder(self):
        from gpuprep.formats.jsonl.gpu import GpuDecoder

        return GpuDecoder

    def lines_end(self, data):
        return cpu.last_line_end(data)

    def cuts(self, data, pieces):
        return [cpu.next_line(data, len(data) * piece // pieces) for piece in range(pieces + 1)]

    def parse(self, data, position, schema):
        names = Names(self.schema, schema)

        def work(begin, end):
            begin, end = cpu.next_line(data, begin), cpu.next_line(data, end)
            return self._parse(data, begin, end, position, names)

        batches = over_rows(work, len(data), len(data))
        for batch in batches:
            if isinstance(batch, FileFormatError):  # 여럿이면 파일의 앞쪽 것을 알린다.
                raise batch
        return batches[0] if len(batches) == 1 else one_batch(pa.Table.from_batches(batches))

    def _parse(self, data, begin, end, position, names):
        schema = names.schema
        shape = len(schema), cpu.count_lines(data, begin, end)
        start, size = np.empty((2, *shape), np.uint32)
        kind = np.empty(shape, np.uint8)
        rows, problem, at = cpu.scan(
            data, begin, end, *names.tables, names.wants_all, start, size, kind
        )
        if problem == cpu.UNKNOWN_KEY:
            return self._unknown_key(data[at:end])
        if problem:
            return self.explain(_line(data, at), position + at, problem == cpu.TOO_DEEP)
        columns = []
        for i, field in enumerate(schema):
            where = start[i, :rows], size[i, :rows], kind[i, :rows]
            column = self._column(data, *where, field)
            if isinstance(column, FileFormatError):
                return column
            columns.append(column)
        return pa.record_batch(columns, schema=schema)

    def _column(self, data, start, size, kind, field):
        """한 열의 값들. 읽을 수 없는 값이 있으면 오류를 돌려준다."""
        valid = kind != json_text.MISSING
        if pa.types.is_list(field.type):
            ends, bad = json_text.count_items(data, start, size, kind)
            if bad >= 0:
                return self._unreadable(field, _value(data, start, size, bad))
            inside = json_text.find_items(data, start, kind, ends)
            items = self._column(data, *inside, pa.field(field.name, field.type.value_type))
            if isinstance(items, FileFormatError):
                return items
            return lists.built(items, np.diff(ends), valid)
        bad = None
        if field.type != pa.string():
            bad = ~np.isin(kind, ACCEPTS[field.type])
        elif field.name in self.wordless:
            bad = np.isin(kind, TEXTS)
        if bad is not None and bad.any():
            return self._unreadable(field, _value(data, start, size, np.argmax(bad)))
        if field.type == pa.null():
            return pa.nulls(len(kind))
        if field.type == pa.bool_():
            return pa.array(kind == json_text.TRUE, mask=~valid)
        texts = json_text.text_array(kind, *json_text.gather(data, start, size, kind))
        if field.type == pa.string():
            try:
                texts.validate(full=True)
            except pa.ArrowInvalid:
                return self.not_utf8(f"{field.name!r} 열의 글자가")
            return texts
        try:
            numbers = pc.cast(texts, field.type)
        except pa.ArrowInvalid:
            values = (text.as_py() for text in texts)
            bad = next(v for v in values if v and _integer(v) is TOO_LONG)
            return self._unreadable(field, bad)
        if field.name in self.whole:
            large = np.abs(numbers.to_numpy(zero_copy_only=False)) >= LARGEST_EXACT
            if large.any():
                try:
                    self.check_whole(field.name, texts.filter(pa.array(large)))
                except FileFormatError as error:
                    return error
        return numbers

    def _unreadable(self, field, value):
        if innermost(field.type) == pa.null():
            return self.not_empty(field.name, short(value))
        # field는 목록 안에 든 것일 수도 있다. 사용자는 열의 자료형을 적어야 한다.
        whole = self.schema.field(field.name).type
        if field.type == pa.string():
            return FileFormatError(
                f"{self.name}의 {field.name!r} 열에는 숫자와 참/거짓만 있는 줄 알았는데 다른 것이 "
                f"나왔습니다: {short(value)}. 모두 글자로 읽으려면 "
                f"read(..., types={{{field.name!r}: {written_type(whole)}}})처럼 적어 주세요."
            )
        better = pa.string()
        if field.type == pa.int64() and re.fullmatch(r"-?\d+(\.\d+)?([eE][+-]?\d+)?", value):
            if not value.lstrip("-").isdigit():
                better = pa.float64()
        inner = whole
        while inner != field.type:
            inner, better = inner.value_type, pa.list_(better)
        return FileFormatError(
            f"{self.name}의 {field.name!r} 열은 {type_name(whole)}인데 읽을 수 없는 값이 "
            f"있습니다: {short(value)}. {type_name(better)}로 읽으려면 "
            f"read(..., types={{{field.name!r}: {written_type(better)}}})처럼 적어 주세요."
        )

    def _unknown_key(self, rest):
        end, _ = json_text.string_end(rest, 0, len(rest))
        key = rest[:end].tobytes()
        if not _is_utf8(key):
            return self.not_utf8("열 이름이")
        name = _clean(json.loads(key))
        return FileFormatError(
            f"{self.name}에 앞부분에서 못 본 열이 나왔습니다: {name!r}. 이 열도 읽으려면 "
            f"read(..., types={{{name!r}: str}})처럼 자료형을 적고, 필요 없으면 "
            'select("열", ...)로 쓸 열만 골라 주세요.'
        )

    def explain(self, line, position, too_deep=False):
        text = line.decode(errors="replace").strip()
        where = f"{self.name}의 {position:,}바이트 위치에서 시작하는 줄"
        if too_deep:
            return FileFormatError(f"{where}은 목록이나 객체가 {json_text.DEEPEST}겹보다 깊습니다.")
        advice = "한 줄에 {...} 하나씩 적힌 파일이어야 합니다."
        if text.startswith("["):
            advice += (
                " 전체가 [...] 목록 하나인 파일은 이렇게 바꿀 수 있습니다: "
                "jq -c '.[]' 원본.json > 새파일.jsonl"
            )
        elif text in ("{", "{}") or (text.startswith("{") and not text.endswith("}")):
            advice += (
                " 객체 하나를 여러 줄로 나눠 적은 파일은 이렇게 바꿀 수 있습니다: "
                "jq -c . 원본.json > 새파일.jsonl"
            )
        return FileFormatError(f"{where}을 읽을 수 없습니다: {short(text)}. {advice}")


class Names:
    """파일에 있는 이름들과 그중에서 읽을 열."""

    def __init__(self, known, schema):
        self.schema = schema
        # 고르지 않고 모두 읽을 때만 모르는 키에서 멈춘다. 조용히 빠뜨리면 알 길이 없다.
        self.wants_all = len(schema) == len(known)
        encoded = [name.encode() for name in known.names]
        self.tables = (
            np.frombuffer(b"".join(encoded) + b"\0", np.uint8),
            np.cumsum([0, *map(len, encoded)]),
            np.array([schema.get_field_index(name) for name in known.names], np.int64),
        )


class Seen:
    """열 하나에서, 또는 목록 안에서 본 값의 종류들."""

    def __init__(self, depth=0):
        self.kinds = set()
        self.items = None
        self._depth = depth

    def add(self, value):
        if value is None:
            return
        self.kinds.add(type(value))
        if type(value) is list and self._depth < DEEPEST_LISTS:
            self.items = self.items or Seen(self._depth + 1)
            for item in value:
                self.items.add(item)

    def _is_list(self):
        return self.kinds == {list} and self._depth < DEEPEST_LISTS

    def tells_nothing(self):
        """null과 빈 목록만 나와서 자료형을 알 수 없는지."""
        return not self.kinds or self._is_list() and self.items.tells_nothing()

    def is_wordless(self):
        """숫자와 참/거짓이 섞여 글자로 읽지만, 정말 글자인 것은 없었는지."""
        if self._is_list():
            return self.items.is_wordless()
        numbers = {int, float, bool, TooLong}
        return bool(self.kinds) and self.kinds <= numbers and self.type() == pa.string()

    def as_json(self, whole):
        """글자로 읽을 값에 적힌 그대로의 JSON이 있으면 그 표시. whole이면 파일을 다 본 것이다.

        다 보지 못했으면 뒤에 글자가 나올 수 있다. 그 글자가 우연히 JSON처럼 생겼어도 글자로 남도록
        본 적이 있는 모양만 되돌린다.
        """
        if self.tells_nothing():
            return OBJECTS
        if self._is_list():
            return self.items.as_json(whole)
        if self.is_wordless() or whole and str not in self.kinds:
            return ANYTHING
        return "".join(OBJECTS[kind is list] for kind in (dict, list) if kind in self.kinds) or None

    def type(self):
        if self.kinds == {int}:
            return pa.int64()
        if self.kinds == {bool}:
            return pa.bool_()
        if float in self.kinds and self.kinds <= {int, float, TooLong}:
            return pa.float64()
        if self._is_list():
            return pa.list_(self.items.type())
        return pa.string()


class TooLong:
    """int64에 들어가지 않는 정수. 파이썬은 아주 긴 것을 숫자로 바꾸기를 거절하기도 한다."""


TOO_LONG = TooLong()


def _integer(text):
    if len(text) > MOST_DIGITS or not SMALLEST <= int(text) <= LARGEST:
        return TOO_LONG
    return int(text)


def _is_utf8(content):
    try:
        content.decode()
    except UnicodeDecodeError:
        return False
    return True


def _clean(name):
    """짝이 없는 \\ud83d 같은 것은 UTF-8로 적을 수 없다. json_text.py와 똑같이 바꾼다."""
    return re.sub("[\ud800-\udfff]", "\ufffd", name)


def _line(data, at):
    return data[at : cpu.next_line(data, at + 1)].tobytes()


def _value(data, start, size, row):
    begin = int(start[row])
    return data[begin : begin + int(size[row])].tobytes().decode(errors="replace")
