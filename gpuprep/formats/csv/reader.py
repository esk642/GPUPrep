"""CSV 파일 읽기.

첫 줄은 열 이름이다. 자료형은 앞부분 1MB와 뒤쪽 몇 군데를 보고 정수, 소수, 참/거짓, 글자 중에서
정한다. 청크마다 다르게 정하면 청크 크기에 따라 결과가 달라지므로 처음에 한 번만 정한다.

00123이나 int64에 들어가지 않는 긴 번호는 숫자로 읽으면 값이 달라지므로 글자로 둔다.

따옴표 안의 줄바꿈은 값의 일부라서, 줄바꿈만 보고 파일을 나누면 안 된다.
"""

import re

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv
from numba import njit

from gpuprep.errors import FileFormatError
from gpuprep.exact_sum import LARGEST_EXACT
from gpuprep.formats import check_names
from gpuprep.formats.line_reading import BOM, LineReader, one_batch, short
from gpuprep.formats.sampling import TYPE_NAMES, chosen_types, first_lines, later_lines
from gpuprep.threads import over_rows, together

# Arrow는 이만큼씩 나눠 여러 스레드로 읽고, 한 줄이 두 부분을 넘어 걸치면 실패한다. 그러면 늘려서
# 다시 읽는다. 처음부터 크게 잡으면 나눌 것이 없어 스레드 하나로 읽게 된다.
BLOCK_SIZE = 1024 * 1024
LARGEST_BLOCK = 2**31 - 1

# 줄의 끝을 뒤에서부터 찾을 때 처음에 볼 크기.
TAIL = 64 * 1024


class CsvReader(LineReader):
    OPTIONS = ("separator", "types")
    ADVICE = '따옴표(")를 닫지 않은 값이 있는지 확인해 주세요.'

    def __init__(self, path, separator=None, types=None):
        super().__init__(path)
        if separator is None:
            separator = "\t" if self.path.suffix.lower() == ".tsv" else ","
        if len(separator.encode()) != 1 or separator in '"\r\n':
            raise ValueError(f"separator는 한 글자여야 합니다: {separator!r}")
        self.separator = separator
        self._mark = ord(separator)

        data, whole = first_lines(self.path, self._first_rows_end, self.unfinished)
        if data[:2].tobytes() in (b"\xff\xfe", b"\xfe\xff"):
            raise FileFormatError(
                f"{self.name}은(는) UTF-16으로 저장된 파일입니다. UTF-8로 바꿔 주세요: "
                f"iconv -f UTF-16 -t UTF-8 {self.name} > utf8{self.path.suffix}"
            )
        self.body = _header_end(data, self._mark) or len(data)
        sample = data.tobytes() + b"\n" * whole
        try:
            found = self._guess(sample)
            self.names = self._names(found)
            if not whole:
                more = self._peek(data)
                if more:
                    sample += more
                    found = self._guess(sample)
            numbers = self._real_numbers(sample, found)
        except pa.ArrowException as error:
            raise self.explain(error) from error
        chosen = chosen_types(types or {}, self.names)
        self.schema = pa.schema(
            [
                (f.name, chosen.get(f.name) or self._simple_type(f, f.name in numbers))
                for f in found.schema
            ]
        )
        self.guessed = set(self.names) - set(chosen)
        self.blank = {f.name for f in found.schema if pa.types.is_null(f.type)} & self.guessed

    @property
    def settings(self):
        return self.separator

    def _first_rows_end(self, data):
        """열 이름과 적어도 한 행이 온전히 들어 있으면 마지막 줄이 끝나는 위치, 아니면 0."""
        used = self.lines_end(data)
        header = _header_end(data, self._mark) if used else 0
        return used if 0 < header < used else 0

    def _names(self, found):
        try:
            names = found.column_names
        except UnicodeDecodeError:
            raise self.not_utf8("첫 줄(열 이름)이") from None
        check_names(self.name, names, "첫 줄에 열 이름이 있는지 확인해 주세요.")
        return names

    def _guess(self, data, names=None, types=None):
        """자료형을 짐작해 읽은 표. Arrow는 첫 덩어리만 보고 정하므로 한 덩어리로 읽게 한다."""
        # 파이썬의 메모리를 그대로 넘기면 Arrow의 스레드가 나중에 놓아준다. 옛 pyarrow에서는 파일을
        # 열어만 보고 바로 끝나는 프로그램이 그 순간과 겹쳐 비정상으로 죽었다.
        copied = pa.BufferOutputStream()
        copied.write(data)
        return pa.csv.read_csv(
            copied.getvalue(),
            pa.csv.ReadOptions(column_names=names, block_size=len(data) + 1),
            self._parse_options(),
            pa.csv.ConvertOptions(
                column_types=types, include_columns=list(types or ()), strings_can_be_null=False
            ),
        )

    def _peek(self, seen):
        """앞부분(seen) 뒤 몇 군데의 온전한 줄들."""
        # 값에 줄바꿈이 들어가는 파일은 중간부터 읽으면 어디가 줄의 끝인지 알 수 없다.
        if len(find_records(seen, self._mark)[1]) != np.count_nonzero(seen == 10):
            return b""
        found = []
        for lines in later_lines(self.path, self.size, len(seen)):
            try:
                if lines.strip(b"\r\n"):
                    self._guess(lines, self.names)
                    found.append(lines)
            except pa.ArrowException:
                # 모양이 이상한 줄로는 자료형을 정하지 않는다. 오류는 그 줄을 읽을 때 난다.
                pass
        return b"".join(found)

    def _real_numbers(self, sample, found):
        """숫자로 읽어도 값이 달라지지 않는 열의 이름."""
        numbers = {f.name for f in found.schema if f.type in (pa.int64(), pa.float64())}
        if not numbers:
            return numbers
        texts = self._guess(sample, types=dict.fromkeys(sorted(numbers), pa.string()))
        for name in sorted(numbers):
            text = pc.utf8_trim_whitespace(texts[name].filter(found[name].is_valid()))
            whole = pc.all(pc.match_substring_regex(text, r"^[+-]?\d+$")).as_py()
            too_long = found[name].type == pa.float64()
            if whole and (too_long or pc.any(pc.match_substring_regex(text, r"^0\d")).as_py()):
                numbers.remove(name)
        return numbers

    def _simple_type(self, field, is_number):
        if pa.types.is_binary(field.type):
            raise self.not_utf8(f"{field.name!r} 열이")
        # 날짜는 표기법이 여러 가지라 짐작하지 않고 글자로 둔다.
        if is_number or field.type == pa.bool_():
            return field.type
        return pa.string()

    def _parse_options(self):
        return pa.csv.ParseOptions(delimiter=self.separator, newlines_in_values=True)

    def gpu_decoder(self):
        from gpuprep.formats.csv.gpu import GpuDecoder

        return GpuDecoder

    def lines_end(self, data):
        return last_record_end(data, self._mark)

    def cuts(self, data, pieces):
        used, starts = find_records(data, self._mark)
        # 줄바꿈 없이 끝나는 마지막 줄도 한 줄이다.
        rest = [used] if used < len(data) else []
        places = np.concatenate([starts, [*rest, len(data)]])
        return places[(len(places) - 1) * np.arange(pieces + 1) // pieces]

    def guessed_integers(self, schema):
        """정수라고 짐작한 열의 이름. 직접 정한 열은 0으로 시작하는 값도 정수로 읽는다."""
        return {field.name for field in schema if field.type == pa.int64()} & self.guessed

    def parse(self, data, position, schema):
        if only_line_ends(data):
            return pa.RecordBatch.from_pylist([], schema=schema)
        self._check_leading_zeros(data, schema)
        # Arrow는 읽는 것의 맨 앞에 있는 이 표시를 지운다. 여기서는 값의 일부다.
        if data[: len(BOM)].tobytes() == BOM:
            data = np.concatenate([np.frombuffer(BOM, np.uint8), data])
        try:
            table = self._read(data, schema)
        except pa.ArrowException as error:
            if pa.bool_() not in schema.types:
                raise self.explain(error) from error
            table = self._read_spaced_bools(data, schema)
        for name in self.whole.intersection(schema.names):
            ends = pc.min_max(table[name]).as_py().values()
            if any(end is not None and abs(end) >= LARGEST_EXACT for end in ends):
                self.check_whole(name, self._read(data, pa.schema([(name, pa.string())]))[name])
        return one_batch(table)

    def _read(self, data, schema):
        block_size = BLOCK_SIZE
        while True:
            try:
                return pa.csv.read_csv(
                    pa.py_buffer(data),
                    pa.csv.ReadOptions(column_names=self.names, block_size=block_size),
                    self._parse_options(),
                    pa.csv.ConvertOptions(
                        column_types=schema, include_columns=schema.names, strings_can_be_null=False
                    ),
                )
            except pa.ArrowException as error:
                if "straddling" not in str(error) or block_size > min(len(data), LARGEST_BLOCK - 1):
                    raise
                block_size = min(16 * block_size, LARGEST_BLOCK)

    def _read_spaced_bools(self, data, schema):
        """Arrow는 숫자 옆의 빈칸은 무시하지만 참/거짓 옆의 빈칸은 오류로 본다. 숫자처럼 읽는다."""
        # 글자로 읽으면 UTF-8이 아닌 값에서 멈춰, 어느 값이 잘못됐는지 알려줄 수 없다.
        raw = pa.schema([f.with_type(pa.binary()) if f.type == pa.bool_() else f for f in schema])
        try:
            table = self._read(data, raw)
        except pa.ArrowException as error:
            raise self.explain(error) from error
        words = pa.csv.ConvertOptions()
        for at, field in enumerate(schema):
            if field.type != pa.bool_():
                continue
            text = table[field.name].cast(pa.string(), safe=False)
            trimmed = pc.ascii_trim(text, " \t")
            missing = pc.is_in(text, pa.array(words.null_values))
            yes = pc.is_in(trimmed, pa.array(words.true_values))
            known = pc.or_(yes, pc.is_in(trimmed, pa.array(words.false_values)))
            bad = table[field.name].filter(pc.invert(pc.or_(known, missing)))
            if len(bad):
                raise self._unreadable(field.name, bad[0].as_py().decode(errors="replace"))
            table = table.set_column(at, field, pc.if_else(missing, None, yes))
        return table

    def explain(self, error):
        bad = re.search(
            r"In CSV column #(\d+): CSV conversion error to \w+: invalid value '(.*)'",
            str(error),
            re.DOTALL,
        )
        if not bad:
            letters = re.search(r"In CSV column #(\d+): .*invalid UTF8 data", str(error), re.DOTALL)
            if letters:
                return self.not_utf8(f"{self.names[int(letters[1])]!r} 열이")
            return FileFormatError(f"{self.name}{_problem(str(error))}")
        return self._unreadable(self.names[int(bad[1])], bad[2])

    def _unreadable(self, name, value):
        kind = self.schema.field(name).type
        if pa.types.is_null(kind):
            return self.not_empty(name, short(value))
        better, name_of_better = "str", "글자"
        if kind == pa.int64() and re.fullmatch(r"\s*-?\d+(\.\d*)?([eE][+-]?\d+)?\s*", value):
            if not value.strip().lstrip("-").isdigit():
                better, name_of_better = "float", "소수"
        return FileFormatError(
            f"{self.name}의 {name!r} 열은 {TYPE_NAMES[kind]}인데 읽을 수 없는 값이 있습니다: "
            f"{short(value)}. {name_of_better}로 읽으려면 "
            f"read(..., types={{{name!r}: {better}}})처럼 적어 주세요."
        )

    def _check_leading_zeros(self, data, schema):
        """정수라고 짐작한 열에 00123이 있으면 오류를 낸다. 숫자로 읽으면 앞의 0이 사라진다."""
        integers = self.guessed_integers(schema)
        if not integers:
            return
        # 대부분의 파일에는 없으므로, 있을 만한 모양이 보일 때만 어느 열인지 따진다.
        mark, size = self._mark, len(data)
        if not any(over_rows(lambda *part: _may_have_leading_zero(data, mark, *part), size, size)):
            return
        guessed = np.array([name in integers for name in self.names])

        def find(begin, end):
            begin, end = _next_line(data, begin), _next_line(data, end)
            return _find_leading_zero(data, mark, guessed, begin, end)

        # 따옴표 안에는 줄바꿈이 있을 수 있어서 중간부터 읽을 수 없다.
        found = [find(0, size)] if _has_quotes(data) else over_rows(find, size, size)
        for column, begin, stop in found:
            if column >= 0:
                value = data[begin:stop].tobytes().decode()
                raise self._leading_zero(self.names[column], value)

    def _leading_zero(self, name, value):
        return FileFormatError(
            f"{self.name}의 {name!r} 열은 정수인데 0으로 시작하는 값이 있습니다: {value!r}. "
            f"앞의 0을 남기려면 read(..., types={{{name!r}: str}}), 없애도 되면 "
            f"types={{{name!r}: int}}로 적어 주세요."
        )


def last_record_end(data, separator):
    """마지막으로 온전히 끝난 줄의 다음 위치."""
    if not _has_quotes(data):
        return _after_last_newline(data)
    # 중간부터 읽으면 지금이 따옴표 안인지 모른다. 뒤쪽만 세 가지 경우로 모두 읽어 보고, 답이
    # 하나면 그것이 답이다. 따옴표 하나만 지나도 거의 언제나 하나로 모인다.
    size = TAIL
    while size < len(data):
        begin = len(data) - size

        def end(state, begin=begin):
            return find_records(data, separator, False, begin, *state)[0]

        found = set(together(end, [(False, True), (False, False), (True, False)]))
        if len(found) == 1 and min(found):
            return min(found)
        size *= 4
    return find_records(data, separator, False)[0]


@njit(cache=True, nogil=True)
def only_line_ends(data):
    for byte in data:
        if byte != 10 and byte != 13:
            return False
    return True


@njit(cache=True, nogil=True)
def _has_quotes(data):
    found = 0
    for byte in data:
        found += byte == 34
    return found > 0


@njit(cache=True, nogil=True)
def _after_last_newline(data):
    for at in range(len(data) - 1, -1, -1):
        if data[at] == 10 or _is_lone_return(data, at):
            return at + 1
    return 0


@njit(cache=True, nogil=True)
def _next_line(data, at):
    """at이나 그 뒤에서 처음으로 줄이 시작하는 곳. 따옴표가 없을 때만 맞다."""
    if at <= 0:
        return 0
    at -= 1
    while at < len(data) and data[at] != 10 and not _is_lone_return(data, at):
        at += 1
    return min(at + 1, len(data))


@njit(cache=True, nogil=True)
def _is_lone_return(data, at):
    """\\r만으로 끝나는 줄인지. 맨 끝의 \\r은 뒤에 \\n이 올지 모르므로 아직 아니다."""
    return data[at] == 13 and at + 1 < len(data) and data[at + 1] != 10


@njit(cache=True, nogil=True)
def find_records(data, separator, keep=True, begin=0, quoted=False, field_begins=True):
    """(마지막으로 끝난 줄의 다음 위치, 줄마다의 시작 위치).

    따옴표는 칸의 첫 글자일 때만 특별하다. `5" 파이프`처럼 중간에 나오면 그냥 글자다.
    begin부터 읽으려면 그 자리가 따옴표 안인지, 칸의 첫 글자인지를 알려야 한다. 따옴표를 막 닫은
    자리는 칸의 첫 글자와 똑같이 움직인다. 끝난 줄이 없으면 위치는 0이다.
    """
    size = 1
    if keep:
        for byte in data:
            size += byte == 10 or byte == 13
    starts = np.empty(size, np.int64)
    number = 0
    used = 0
    at = begin
    while at < len(data):
        byte = data[at]
        at += 1
        if quoted:
            if byte == 34:
                if at < len(data) and data[at] == 34:
                    at += 1
                else:
                    quoted = False
        elif byte == 34 and field_begins:
            quoted = True
            field_begins = False
        elif byte == 10 or _is_lone_return(data, at - 1):
            if keep:
                starts[number] = used
                number += 1
            used = at
            field_begins = True
        else:
            field_begins = byte == separator
    return used, starts[:number]


def _header_end(data, separator):
    """비어 있지 않은 첫 줄(열 이름)이 끝나는 위치. 끝나지 않으면 0."""
    start = len(BOM) if data[: len(BOM)].tobytes() == BOM else 0
    filled = np.flatnonzero((data[start:] != 10) & (data[start:] != 13))
    if not len(filled):
        return 0
    start += int(filled[0])
    size = TAIL
    while True:
        used, starts = find_records(data[start : start + size], separator)
        if len(starts):
            return start + int(starts[1] if len(starts) > 1 else used)
        if start + size >= len(data):
            return 0
        size *= 8


@njit(cache=True, nogil=True)
def _may_have_leading_zero(data, separator, begin, end):
    """begin부터 end까지에 0으로 시작하는 정수만 든 칸처럼 보이는 곳이 있는지.

    따옴표 안의 글일 수도 있다. `09:30`처럼 뒤에 다른 것이 붙은 흔한 값은 여기서 걸러진다.
    """
    size = len(data)
    for at in range(begin, min(end, size - 1)):
        if data[at] != 48 or not 48 <= data[at + 1] <= 57:
            continue
        # 34 이하에는 칸의 앞에 올 수 있는 줄바꿈, 빈칸, 따옴표가 모두 들어간다.
        if at and data[at - 1] > 34 and data[at - 1] != separator:
            continue
        if _integer_end(data, at, separator) >= 0:
            return True
    return False


@njit(inline="always")
def _integer_end(data, at, separator):
    """at부터 숫자만 이어지다 칸이 끝나면 숫자의 끝, 아니면 -1."""
    size = len(data)
    while at < size and 48 <= data[at] <= 57:
        at += 1
    after = at
    while after < size and data[after] != separator and data[after] in (9, 32):
        after += 1
    if after == size or data[after] == separator or data[after] in (10, 13, 34):
        return at
    return -1


@njit(cache=True, nogil=True)
def _find_leading_zero(data, separator, guessed, begin, end):
    """guessed인 열에서 00123 같은 첫 값의 (열 번호, 시작, 끝). 없으면 열 번호가 -1이다.

    begin은 줄이 시작하는 곳이어야 한다.
    """
    size = len(data)
    column = 0
    quoted = False
    field_begins = True
    at = begin
    while at < end:
        if field_begins and column < len(guessed) and guessed[column]:
            first = at + (data[at] == 34)
            while first < size and data[first] != separator and data[first] in (9, 32):
                first += 1
            if first + 1 < size and data[first] == 48 and 48 <= data[first + 1] <= 57:
                stop = _integer_end(data, first, separator)
                if stop >= 0:
                    return column, first, stop
        byte = data[at]
        at += 1
        if quoted:
            if byte == 34:
                if at < size and data[at] == 34:
                    at += 1
                else:
                    quoted = False
        elif byte == 34 and field_begins:
            quoted = True
            field_begins = False
        elif byte == 10 or _is_lone_return(data, at - 1):
            column = 0
            field_begins = True
        else:
            field_begins = byte == separator
            column += field_begins
    return -1, 0, 0


def _problem(error):
    """Arrow의 오류에서 무엇이 잘못됐고 어떻게 고치는지."""
    if "Empty CSV" in error:
        return "에 내용이 없습니다. 첫 줄에 열 이름을 적어 주세요."
    counts = re.search(r"Expected (\d+) columns, got (\d+)(?:: (.*))?", error, re.DOTALL)
    if counts:
        line = f": {short(counts[3])}" if counts[3] else ""
        return (
            f"에 칸의 수가 맞지 않는 줄이 있습니다. {counts[1]}칸이어야 하는데 "
            f"{counts[2]}칸입니다{line}. 값에 구분 글자나 줄바꿈이 들어 있으면 큰따옴표로 "
            "감싸고, 구분 글자가 다르면 "
            'separator=";"처럼 적어 주세요.'
        )
    return f"의 CSV 형식이 올바르지 않습니다. 따옴표가 닫혔는지 확인해 주세요. 원래 오류: {error}"
