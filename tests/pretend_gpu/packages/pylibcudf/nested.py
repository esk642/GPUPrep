"""목록과 글자.

확실하지 않아서 받지 않는 것: 빈 글자로 자르거나 다듬기(무엇을 공백으로 보는지), 뜻이 파이썬의 re와
같은지 알 수 없는 정규식 문법, 음수 자리로 글자 자르기를 열로 하는 것.
"""

import re
from enum import IntEnum

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pretend_device import PretendGpuError

from pylibcudf.column import (
    Column,
    Scalar,
    Table,
    fixed,
    from_host,
    host_type,
    is_text,
    marks_of,
    sliced,
    to_host,
    valid_rows,
    values_of,
)
from pylibcudf.rows import _order, expect, take
from pylibcudf.types import TypeId, is_whole

SideType = IntEnum("SideType", "LEFT RIGHT BOTH", start=0)
SeparatorOnNulls = IntEnum("SeparatorOnNulls", "YES NO", start=0)
OutputIfEmptyList = IntEnum("OutputIfEmptyList", "EMPTY_STRING NULL_ELEMENT", start=0)
RegexFlags = IntEnum("RegexFlags", {"DEFAULT": 0, "MULTILINE": 8, "DOTALL": 16, "ASCII": 256})


def _refuse_the_middle(column, name):
    if column.offset():
        raise PretendGpuError(
            f"{name}에 중간부터 잘라 온 열을 넘겼습니다. 진짜는 오류 없이 엉뚱한 행을 계산합니다."
        )


# ------------------------------------------------------------------ 목록


def _lists(column):
    """(항목 열, 0부터 시작하는 행의 경계, 값이 있는 행)"""
    expect(column.type().id() == TypeId.LIST, "lists_column_view only supports lists")
    host = to_host(column)
    ends = np.asarray(host.offsets).astype(np.int64)
    if not len(host):
        return None, np.zeros(1, np.int64), np.empty(0, bool)
    begin = int(values_of(column.child(0))[column.offset()])
    items = sliced(column.child(1), begin, begin + int(ends[-1]))
    return items, ends, valid_rows(column)


def _as_lists(items, ends, valid):
    """항목(Arrow 배열)을 경계대로 묶은 열."""
    buffers = [marks_of(valid), pa.py_buffer(ends.astype(np.int32))]
    kind = pa.list_(items.type)
    return from_host(pa.Array.from_buffers(kind, len(valid), buffers, children=[items]))


def count_elements(input, stream=None, mr=None):
    _, ends, valid = _lists(input)
    return fixed(np.diff(ends), TypeId.INT32, valid)


def explode_outer(input, explode_column_idx, stream=None, mr=None):
    """항목마다 한 행. 빈 목록과 빈 값도 한 행을 남긴다."""
    columns = list(input.columns())
    items, ends, _ = _lists(columns[explode_column_idx])
    if items is None:
        inside = pa.array([], host_type(columns[explode_column_idx]).value_type)
        columns[explode_column_idx] = from_host(inside)
        return Table([column.copy() for column in columns])
    sizes = np.diff(ends)
    rows = np.repeat(np.arange(len(sizes)), np.maximum(sizes, 1))
    expect(len(rows) < 2**31, "Size of output exceeds the column size limit", OverflowError)
    places = np.full(len(rows), -1)
    places[np.repeat(sizes > 0, np.maximum(sizes, 1))] = np.arange(ends[-1])
    made = list(take(input, rows).columns())
    [made[explode_column_idx]] = take(Table([items]), places).columns()
    return Table(made)


def extract_list_element(input, index, stream=None, mr=None):
    _refuse_the_middle(input, "lists.extract_list_element")
    items, ends, _ = _lists(input)
    rows = input.size()
    if isinstance(index, Column):
        expect(index.size() == rows, "Index column must have as many elements as lists column.")
        known, at = valid_rows(index), values_of(index).astype(np.int64)
    else:
        known, at = np.ones(rows, bool), np.full(rows, index)
    if items is None:
        return from_host(pa.array([], host_type(input).value_type))
    sizes = np.diff(ends)
    at = np.where(at < 0, at + sizes, at)
    inside = known & (at >= 0) & (at < sizes)
    return take(Table([items]), np.where(inside, ends[:-1] + at, -1)).columns()[0]


def apply_retention_mask(input, retention_mask, stream=None, mr=None):
    items, ends, valid = _lists(input)
    flags, others, _ = _lists(retention_mask)
    expect(input.size() == retention_mask.size(), "Number of rows must match")
    if items is None:
        return input.copy()
    expect(flags.type().id() == TypeId.BOOL8, "retention_mask must be a lists column of bools")
    if (ends != others).any():
        raise PretendGpuError("목록과 표시의 길이가 다른 행이 있습니다.")
    keep = np.asarray(to_host(flags).fill_null(False)).astype(bool)
    kept = np.append(0, np.cumsum(keep))
    return _as_lists(to_host(items).filter(pa.array(keep)), kept[ends], valid)


def sort_lists(input, sort_order, na_position, stable=False, stream=None, mr=None):
    items, ends, valid = _lists(input)
    if items is None:
        return input.copy()
    order = _order(Table([items]), [sort_order], [na_position], stable)
    row = np.repeat(np.arange(len(valid)), np.diff(ends))
    order = order[np.argsort(row[order], kind="stable")]
    return _as_lists(to_host(items).take(pa.array(order)), ends, valid)


# ------------------------------------------------------------------ 글자


def _texts(column):
    expect(is_text(column), "strings_column_view only supports strings", TypeError)
    return to_host(column)


def _word(scalar):
    expect(scalar.type().id() == TypeId.STRING, "string scalar", TypeError)
    expect(scalar.is_valid(), "Parameter must be valid.")
    return scalar._value[0].as_py()


def count_characters(source_strings, stream=None, mr=None):
    texts = _texts(source_strings)
    if not len(texts):
        return fixed(np.empty(0), TypeId.INT32)
    _, ends, content = texts.buffers()
    ends = np.frombuffer(ends, np.int64)
    first = (np.frombuffer(content or b"", np.uint8) & 0xC0) != 0x80
    counts = np.append(0, np.cumsum(first))[ends]
    return fixed(np.diff(counts), TypeId.INT32, valid_rows(source_strings))


def split_record(strings, delimiter, maxsplit, stream=None, mr=None):
    _refuse_the_middle(strings, "strings.split.split.split_record")
    word = _word(delimiter)
    if not word:
        raise NotImplementedError("빈 글자(공백류)로 자르는 것은 흉내 내지 않습니다.")
    limit = maxsplit if maxsplit > 0 else None
    parts = pc.split_pattern(_texts(strings), word, max_splits=limit)
    return from_host(parts.cast(pa.list_(parts.type.value_type)))


def strip(input, side=SideType.BOTH, to_strip=None, stream=None, mr=None):
    letters = _word(to_strip).decode() if to_strip is not None else ""
    if not letters:
        raise NotImplementedError("지울 글자를 적지 않은 strip은 흉내 내지 않습니다.")
    texts = _texts(input).cast(pa.large_string())
    trim = {
        SideType.LEFT: pc.utf8_ltrim,
        SideType.RIGHT: pc.utf8_rtrim,
        SideType.BOTH: pc.utf8_trim,
    }[side]
    return from_host(trim(texts, letters))


def join_list_elements(
    lists_strings_column, separator, separator_narep, string_narep, separate_nulls,
    empty_list_policy, stream=None, mr=None,
):  # fmt: skip
    """빈 값인 항목이 있는 목록은 받지 않는다. 진짜는 separator가 글자 하나일 때 string_narep을
    버리고 separator_narep을 그 자리에 쓴다(combine.pyx). 이름과 달라서 기대면 안 된다."""
    if not isinstance(separator, Scalar):
        raise NotImplementedError("행마다 다른 separator는 흉내 내지 않습니다.")
    word, (items, ends, valid) = _word(separator), _lists(lists_strings_column)
    _word(string_narep)
    _word(separator_narep)
    if items is None:
        return from_host(pa.array([], pa.large_binary()))
    if items.null_count():
        raise PretendGpuError("join_list_elements의 목록에 빈 값인 항목이 있습니다.")
    texts = _texts(items)
    lists = pa.LargeListArray.from_arrays(pa.array(ends, pa.int64()), texts)
    joined = pc.binary_join(
        lists.cast(pa.list_(pa.large_binary())), pa.scalar(word, pa.large_binary())
    )
    empty = np.zeros(len(valid), bool)
    if empty_list_policy == OutputIfEmptyList.NULL_ELEMENT:
        empty = np.diff(ends) == 0
    return from_host(pc.if_else(pa.array(valid & ~empty), joined, None))


def concatenate(
    strings_columns, separator, narep=None, col_narep=None,
    separate_nulls=SeparatorOnNulls.YES, stream=None, mr=None,
):  # fmt: skip
    """narep이 유효하지 않으면 하나라도 빈 값인 행은 빈 값이다. 주지 않으면 ""로 본다."""
    if not isinstance(separator, Scalar) or col_narep is not None:
        raise NotImplementedError("행마다 다른 separator는 흉내 내지 않습니다.")
    if narep is None or narep.is_valid():
        raise NotImplementedError("빈 값을 다른 글자로 바꾸는 것은 흉내 내지 않습니다.")
    word = pa.scalar(_word(separator), pa.large_binary())
    texts = [_texts(column).cast(pa.large_binary()) for column in strings_columns.columns()]
    return from_host(pc.binary_join_element_wise(*texts, word))


class RegexProgram:
    @staticmethod
    def create(pattern, flags=RegexFlags.DEFAULT):
        """글자, [글자 모음], (묶음), \\d와 되풀이만 받는다. 나머지는 뜻이 파이썬과 다를 수 있다."""
        letter = r"[^\\\[\](){}.*+?^$|]|\\[d.*+?()\[\]{}\\^$|]"
        some = r"\[\^?(?:[^\\\[\]]|\\[d\]\\])+\]"
        plain = rf"(?:{letter}|{some}|[()*+?]|\{{\d+(?:,\d*)?\}})*"
        if flags != RegexFlags.DEFAULT or not re.fullmatch(plain, pattern) or "(?" in pattern:
            raise NotImplementedError(
                f"가짜 libcudf가 뜻을 확인하지 못한 정규식입니다: {pattern!r}"
            )
        made = object.__new__(RegexProgram)
        made._regex = re.compile(pattern, re.ASCII)
        return made

    def pattern(self):
        return self._regex.pattern


def extract(input, prog, stream=None, mr=None):
    """처음 맞은 곳의 묶음마다 글자 열 하나. 안 맞은 행은 빈 값이다."""
    expect(prog._regex.groups, "Group indicators not found in regex pattern")
    texts = _texts(input).cast(pa.large_string()).to_pylist()
    found = [None if text is None else prog._regex.search(text) for text in texts]
    return Table(
        [
            from_host(pa.array([one and one[i + 1] for one in found], pa.large_string()))
            for i in range(prog._regex.groups)
        ]
    )


def extract_single(input, prog, group, stream=None, mr=None):
    return extract(input, prog).columns()[group]


def slice_strings(input, start=None, stop=None, step=None, stream=None, mr=None):
    """글자(바이트가 아니라) 자리로 자른다."""
    texts = _texts(input).cast(pa.large_string())
    if isinstance(start, Column) or isinstance(stop, Column):
        if step is not None:
            raise ValueError("Column-wise slice does not support step")
        if start is None or stop is None:
            raise ValueError("start and stop must be provided for Column-wise slice")
        same = start.type() == stop.type() and is_whole(start.type().id())
        expect(same, "Parameters starts and stops must be of the same integer type.", TypeError)
        expect(start.size() == stop.size() == len(texts), "same number of rows as strings")
        expect(not start.null_count() and not stop.null_count(), "must not contain nulls")
        begins, ends = values_of(start), values_of(stop)
        if (begins < 0).any() or (ends < -1).any():
            raise NotImplementedError("열로 자를 때 음수 자리의 뜻을 확인하지 못했습니다.")
        ends = [None if end == -1 else end for end in ends.tolist()]
        cut = [
            None if text is None else text[begin:end]
            for text, begin, end in zip(texts.to_pylist(), begins.tolist(), ends, strict=True)
        ]
        return from_host(pa.array(cut, pa.large_string()))
    if not all(one is None or isinstance(one, int) for one in (start, stop, step)):
        raise ValueError("start, stop, and step must be either Column or int")
    if step is not None and step <= 0:
        raise NotImplementedError("거꾸로 자르는 것은 흉내 내지 않습니다.")
    return from_host(pc.utf8_slice_codeunits(texts, start or 0, stop, step or 1))
