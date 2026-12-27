"""행을 고르고, 옮기고, 줄 세우고, 짝짓는 함수들.

헤더에 순서가 정해져 있지 않다고 적힌 것(sorted_order의 같은 값끼리, join의 짝, 묶음)은 일부러
섞는다. 진짜에서는 데이터가 작을 때 우연히 순서대로 나와서 틀린 코드가 테스트를 통과하곤 한다.
"""

import os
from enum import IntEnum

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import rmm
from pretend_device import PretendGpuError

from pylibcudf import types as t
from pylibcudf.column import (
    Column,
    Scalar,
    Table,
    fixed,
    from_host,
    is_text,
    sliced,
    to_host,
    valid_rows,
    values_of,
)
from pylibcudf.types import NullEquality, NullOrder, Order, TypeId

SHUFFLE = np.random.default_rng(int(os.environ.get("PRETEND_GPU_SEED", 0)))

OutOfBoundsPolicy = IntEnum("OutOfBoundsPolicy", "NULLIFY DONT_CHECK", start=0)
ReplacePolicy = IntEnum("ReplacePolicy", "PRECEDING FOLLOWING", start=0)
HashId = IntEnum("HashId", "HASH_IDENTITY HASH_MURMUR3", start=0)

# left_join에서 짝이 없는 행의 오른쪽 번호(join.hpp의 JoinNoMatch).
NO_MATCH = -(2**31)


def expect(condition, message, error=RuntimeError):
    """libcudf의 CUDF_EXPECTS. cudf::logic_error는 파이썬에서 RuntimeError가 된다."""
    if not condition:
        raise error(message)


def working_space(size):
    """정렬이나 짝짓기에 잠깐 드는 자리. 정확한 양은 몰라서 다루는 것만큼으로 친다."""
    return rmm.DeviceBuffer(size=size)


def take(table, places):
    """places는 행 번호의 NumPy 배열. 음수면 빈 행이 된다."""
    chosen = pa.array(places, pa.int64(), mask=places < 0)
    return Table(
        [from_host(to_host(column).take(chosen), column.type()) for column in table.columns()],
        len(places),
    )


def _places(places, rows, policy):
    """gather_map을 0부터 rows-1까지의 번호로. 밖을 가리키면 -1."""
    expect(t.is_whole(places.type().id()), "gather map must be integral", TypeError)
    expect(not places.null_count(), "gather_map contains nulls", ValueError)
    places = values_of(places).astype(np.int64)
    places = np.where(places < 0, places + rows, places)
    outside = (places < 0) | (places >= rows)
    if policy == OutOfBoundsPolicy.DONT_CHECK and outside.any():
        raise PretendGpuError(
            f"gather가 {rows}행짜리 표의 밖을 가리킵니다. DONT_CHECK에서는 어떻게 될지 모릅니다."
        )
    return np.where(outside, -1, places)


def gather(source_table, gather_map, bounds_policy, stream=None, mr=None):
    return take(source_table, _places(gather_map, source_table.num_rows(), bounds_policy))


def _flags(mask, rows):
    """참인 행. 빈 값은 거짓이다."""
    expect(mask.type().id() == TypeId.BOOL8, "mask must be boolean", TypeError)
    expect(mask.size() == rows, "mask size mismatch", ValueError)
    return valid_rows(mask) & (np.asarray(to_host(mask).fill_null(False)).astype(bool))


def apply_retention_mask(source_table, retention_mask, stream=None, mr=None):
    if not source_table.num_rows():
        return take(source_table, np.empty(0, np.int64))
    return take(source_table, np.flatnonzero(_flags(retention_mask, source_table.num_rows())))


def slice(input, indices, stream=None):
    expect(len(indices) % 2 == 0, "indices size must be even", ValueError)
    rows = input.num_rows() if isinstance(input, Table) else input.size()
    parts = []
    for first, last in zip(indices[::2], indices[1::2], strict=True):
        expect(first <= last, "Range values must be non-decreasing", ValueError)
        expect(0 <= first and last <= rows, "Slice range out of bounds", IndexError)
        if isinstance(input, Table):
            parts.append(Table([sliced(one, first, last) for one in input.columns()], last - first))
        else:
            parts.append(sliced(input, first, last))
    return parts


def concatenate(objects, stream=None, mr=None):
    objects = list(objects)
    expect(objects, "input list may not be empty", ValueError)
    if isinstance(objects[0], Table):
        columns = [one.columns() for one in objects]
        expect(len({len(one) for one in columns}) == 1, "Mismatch in table columns to concatenate")
        rows = sum(one.num_rows() for one in objects)
        return Table([concatenate(same) for same in zip(*columns, strict=True)], rows)
    kind = objects[0].type()
    expect(all(one.type() == kind for one in objects), "Type mismatch in columns to concatenate")
    expect(sum(one.size() for one in objects) < 2**31, "Total number of rows", OverflowError)
    # 행이 없는 목록이나 객체는 안쪽의 자료형을 모를 때가 있다.
    hosts = [to_host(one) for one in objects]
    filled = [host for host in hosts if len(host)] or hosts[:1]
    expect(len({host.type for host in filled}) == 1, "Type mismatch in columns to concatenate")
    return from_host(pa.concat_arrays(filled), kind)


# ------------------------------------------------------------------ 두 열 중에서


def _one_or_all(value, rows):
    return (
        value._value.take(pa.array(np.zeros(rows, np.int64)))
        if isinstance(value, Scalar)
        else to_host(value)
    )


def _choose(first, second, use_first, kind):
    """행마다 둘 중 하나. 객체와 목록까지 되는 방법이다."""
    rows = len(use_first)
    both = pa.concat_arrays([first, second])
    return from_host(both.take(pa.array(np.arange(rows) + np.where(use_first, 0, rows))), kind)


def copy_if_else(lhs, rhs, boolean_mask, stream=None, mr=None):
    for one in (lhs, rhs):
        expect(isinstance(one, (Column, Scalar)), "lhs and rhs must be Column or Scalar", TypeError)
        nested = one.type().id() in (TypeId.LIST, TypeId.STRUCT)
        expect(not (nested and isinstance(one, Scalar)), "scalar of nested type", RuntimeError)
        expect(isinstance(one, Scalar) or one.size() == boolean_mask.size(), "size", ValueError)
    expect(lhs.type() == rhs.type(), "Both columns must be of the same type", TypeError)
    rows = boolean_mask.size()
    flags = _flags(boolean_mask, rows)
    if not rows:
        return from_host(pa.array([], _one_or_all(lhs, 0).type), lhs.type())
    return _choose(_one_or_all(lhs, rows), _one_or_all(rhs, rows), flags, lhs.type())


def replace_nulls(source_column, replacement, stream=None, mr=None):
    rows, valid = source_column.size(), valid_rows(source_column)
    if isinstance(replacement, ReplacePolicy):
        places = np.where(valid, np.arange(rows), -1)
        if replacement == ReplacePolicy.PRECEDING:
            places = np.maximum.accumulate(places)
        else:
            places = np.where(valid, places, rows)
            places = np.minimum.accumulate(places[::-1])[::-1]
            places = np.where(places == rows, -1, places)
        return take(Table([source_column]), places).columns()[0]
    if not isinstance(replacement, (Column, Scalar)):
        raise TypeError("replacement must be a Column, Scalar, or ReplacePolicy")
    expect(replacement.type() == source_column.type(), "Data type mismatch", TypeError)
    if isinstance(replacement, Column):
        expect(replacement.size() == rows, "Column size mismatch")
    if not rows:
        return source_column.copy()
    other = _one_or_all(replacement, rows)
    return _choose(to_host(source_column), other, valid, source_column.type())


def _scattered(target, places, sources):
    """places[i]번째 행을 sources의 i번째 행으로 바꾼 표."""
    rows = target.num_rows()
    picked = np.arange(rows)
    picked[places] = rows + np.arange(len(places))
    columns = []
    for column, source in zip(target.columns(), sources, strict=True):
        both = pa.concat_arrays([to_host(column), source]) if rows else source
        columns.append(from_host(both.take(pa.array(picked)), column.type()))
    return Table(columns, rows)


def scatter(source, scatter_map, target_table, stream=None, mr=None):
    whole = isinstance(source, Table)
    given = source.columns() if whole else source
    expect(len(given) == target_table.num_columns(), "Number of columns", ValueError)
    for one, column in zip(given, target_table.columns(), strict=True):
        expect(one.type() == column.type(), "Column types do not match", TypeError)
    if whole:
        expect(source.num_rows() == scatter_map.size(), "Size of scatter map", ValueError)
    places = _places(scatter_map, target_table.num_rows(), OutOfBoundsPolicy.DONT_CHECK)
    if len(np.unique(places)) != len(places):
        raise PretendGpuError("scatter가 같은 행에 두 번 씁니다. 어느 것이 남을지 모릅니다.")
    return _scattered(target_table, places, [_one_or_all(one, len(places)) for one in given])


def boolean_mask_scatter(input, target, boolean_mask, stream=None, mr=None):
    whole = isinstance(input, Table)
    given = input.columns() if whole else input
    expect(len(given) == target.num_columns(), "Mismatch in number of columns", ValueError)
    for one, column in zip(given, target.columns(), strict=True):
        expect(one.type() == column.type(), "Type mismatch in input and target", TypeError)
    places = np.flatnonzero(_flags(boolean_mask, target.num_rows()))
    if whole:
        expect(len(places) <= input.num_rows(), "number of true > input rows", ValueError)
    sources = [_one_or_all(one, len(places)).slice(0, len(places)) for one in given]
    return _scattered(target, places, sources)


def shift(input, offset, fill_value, stream=None, mr=None):
    kind = input.type()
    expect(kind.id() not in (TypeId.LIST, TypeId.STRUCT), "shift does not support", TypeError)
    expect(fill_value.type() == kind, "shift requires matching types", TypeError)
    rows = input.size()
    places = np.arange(rows) - offset
    inside = (places >= 0) & (places < rows)
    if not rows:
        return input.copy()
    both = pa.concat_arrays([to_host(input), fill_value._value])
    return from_host(both.take(pa.array(np.where(inside, places, rows))), kind)


# ------------------------------------------------------------------ 되풀이하고 엇갈리기


def repeat(input_table, count, stream=None, mr=None):
    rows = input_table.num_rows()
    if isinstance(count, Column):
        expect(count.type().id() == TypeId.INT32, "count must be size_type")
        expect(not count.null_count() and count.size() == rows, "count")
        count = values_of(count)
    times = np.asarray(count)
    if (times < 0).any():
        raise PretendGpuError("repeat의 횟수가 음수입니다.")
    places = np.repeat(np.arange(rows), times)
    expect(len(places) < 2**31, "result exceeds size_type", OverflowError)
    return take(input_table, places)


def tile(source_table, count, stream=None, mr=None):
    expect(count >= 0, "count must be non-negative")
    return take(source_table, np.tile(np.arange(source_table.num_rows()), count))


def interleave_columns(source_table, stream=None, mr=None):
    columns, rows = source_table.columns(), source_table.num_rows()
    expect(columns, "input must have at least one column to determine dtype.")
    expect(len({column.type() for column in columns}) == 1, "Input columns must have the same type")
    joined = Table([concatenate(columns)])
    places = np.arange(rows * len(columns)).reshape(len(columns), rows).T.ravel()
    return take(joined, places).columns()[0]


# ------------------------------------------------------------------ 크기 견주기


def ranks(columns):
    """열들을 이어서 매긴 순위. 같은 값은 같은 순위, 빈 값은 -1, NaN은 가장 크다.

    libcudf처럼 0.0과 -0.0은 같고 NaN끼리도 같다(row_operator의 비교). 글자는 바이트로 견준다.
    """
    kinds = {column.type().id() for column in columns}
    expect(len(kinds) == 1, "Mismatched column types", TypeError)
    [kind] = kinds
    valid = np.concatenate([valid_rows(column) for column in columns])
    found = np.full(len(valid), -1, np.int64)
    if is_text(columns[0]):
        hosts = pa.concat_arrays([to_host(column) for column in columns])
        words = hosts.drop_null().dictionary_encode()
        order = pc.sort_indices(words.dictionary).to_numpy()
        places = np.empty(len(order), np.int64)
        places[order] = np.arange(len(order))
        found[valid] = places[words.indices.to_numpy()]
        return found
    if kind not in t.FIXED:
        raise NotImplementedError("목록과 객체의 크기를 견주는 것은 흉내 내지 않습니다.")
    values = np.concatenate([values_of(column) for column in columns])[valid]
    if t.is_floating(kind):
        odd = np.isnan(values)
        places = np.empty(len(values), np.int64)
        different, places[~odd] = np.unique(values[~odd] + 0.0, return_inverse=True)
        places[odd] = len(different)
    else:
        places = np.unique(values, return_inverse=True)[1]
    found[valid] = places
    return found


def _order(table, column_order, null_precedence, stable):
    """진짜의 순서대로 세운 행 번호. 빈 값의 자리도 내림차순이면 함께 뒤집힌다."""
    columns = table.columns()
    expect(columns, "sort keys")
    for given in (column_order, null_precedence):
        expect(len(given) in (0, len(columns)), "Mismatch between number of columns and orders")
    keys = []
    for i, column in enumerate(columns):
        rank = ranks([column])
        if null_precedence and null_precedence[i] == NullOrder.AFTER:
            rank[rank < 0] = np.iinfo(np.int64).max
        keys.append(-rank if column_order and column_order[i] == Order.DESCENDING else rank)
    ties = np.arange(table.num_rows())
    if not stable:
        SHUFFLE.shuffle(ties)
    held = working_space(16 * table.num_rows())
    order = np.lexsort([ties, *reversed(keys)])
    del held
    return order


def sorted_order(source_table, column_order, null_precedence, stream=None, mr=None):
    order = _order(source_table, column_order, null_precedence, stable=False)
    return fixed(order, TypeId.INT32)


def stable_sorted_order(source_table, column_order, null_precedence, stream=None, mr=None):
    order = _order(source_table, column_order, null_precedence, stable=True)
    return fixed(order, TypeId.INT32)


def _sort_by_key(values, keys, column_order, null_precedence, stable):
    expect(values.num_rows() == keys.num_rows(), "Mismatch in number of rows for values and keys")
    return take(values, _order(keys, column_order, null_precedence, stable))


def sort_by_key(values, keys, column_order, null_precedence, stream=None, mr=None):
    return _sort_by_key(values, keys, column_order, null_precedence, stable=False)


def stable_sort_by_key(values, keys, column_order, null_precedence, stream=None, mr=None):
    return _sort_by_key(values, keys, column_order, null_precedence, stable=True)


def sort(source_table, column_order, null_precedence, stream=None, mr=None):
    return _sort_by_key(source_table, source_table, column_order, null_precedence, stable=False)


def merge(tables_to_merge, key_cols, column_order, null_precedence, stream=None, mr=None):
    """이미 정렬된 표들을 합친다. 값이 같은 행의 순서는 헤더에 적혀 있지 않아서 섞는다."""
    expect(key_cols, "Empty key_cols")
    expect(len(key_cols) == len(column_order), "Mismatched size between key_cols and column_order")
    joined, begin = concatenate(tables_to_merge), 0
    keys = Table([joined.columns()[i] for i in key_cols])
    order = _order(keys, column_order, null_precedence, stable=True)
    place = np.empty(len(order), np.int64)
    place[order] = np.arange(len(order))
    for table in tables_to_merge:
        if (np.diff(place[begin : begin + table.num_rows()]) < 0).any():
            raise PretendGpuError("merge에 정렬되지 않은 표를 넘겼습니다. 진짜는 조용히 틀립니다.")
        begin += table.num_rows()
    return take(joined, _order(keys, column_order, null_precedence, stable=False))


# ------------------------------------------------------------------ 같은 값 찾기


def same_rows(tables):
    """표마다, 행의 값이 같으면 같은 번호. 그리고 빈 값이 하나라도 있는 행인지."""
    rows = sum(table.num_rows() for table in tables)
    numbers, missing = np.zeros(rows, np.int64), np.zeros(rows, bool)
    for columns in zip(*(table.columns() for table in tables), strict=True):
        rank = ranks(columns)
        missing |= rank < 0
        numbers = np.unique(numbers * (rank.max(initial=0) + 2) + rank + 1, return_inverse=True)[1]
    ends = np.cumsum([table.num_rows() for table in tables])[:-1]
    return np.split(numbers, ends), np.split(missing, ends)


def _pairs(left_keys, right_keys, nulls_equal, keep_left):
    expect(
        left_keys.num_columns() == right_keys.num_columns(),
        "Mismatch in number of columns",
        ValueError,
    )
    expect(left_keys.num_columns(), "Selected right dataset is empty", ValueError)
    (left, right), (left_empty, right_empty) = same_rows([left_keys, right_keys])
    held = working_space(16 * len(right))
    if nulls_equal == NullEquality.UNEQUAL:
        left, right = np.where(left_empty, -1, left), np.where(right_empty, -2, right)
    order = SHUFFLE.permutation(len(right))
    order = order[np.argsort(right[order], kind="stable")]
    lined = right[order]
    begin, end = np.searchsorted(lined, left), np.searchsorted(lined, left, side="right")
    counts = end - begin
    mine = np.repeat(np.arange(len(left)), counts)
    inside = np.arange(len(mine)) - np.repeat(np.cumsum(counts) - counts, counts)
    others = order[np.repeat(begin, counts) + inside]
    if keep_left:
        alone = np.flatnonzero(counts == 0)
        mine = np.concatenate([mine, alone])
        others = np.concatenate([others, np.full(len(alone), NO_MATCH)])
    expect(len(mine) < 2**31, "Join output exceeds the column size limit", OverflowError)
    mixed = SHUFFLE.permutation(len(mine))
    del held
    return fixed(mine[mixed], TypeId.INT32), fixed(others[mixed], TypeId.INT32)


def inner_join(left_keys, right_keys, nulls_equal, stream=None, mr=None):
    return _pairs(left_keys, right_keys, nulls_equal, keep_left=False)


def left_join(left_keys, right_keys, nulls_equal, stream=None, mr=None):
    return _pairs(left_keys, right_keys, nulls_equal, keep_left=True)


def contains(haystack, needles, stream=None, mr=None):
    expect(haystack.type() == needles.type(), "DTYPE mismatch")
    whole, wanted = ranks([haystack, needles])[: haystack.size()], None
    wanted = ranks([haystack, needles])[haystack.size() :]
    return fixed(np.isin(wanted, whole[whole >= 0]), TypeId.BOOL8, wanted >= 0)


def hash_partition(
    input, keys, num_partitions, hash_function=HashId.HASH_MURMUR3, seed=0, stream=None, mr=None
):
    """같은 키는 같은 조각으로 간다. 어느 조각인지와 조각 안의 순서는 진짜와 다르다."""
    if not isinstance(keys, Table):
        keys = Table([input.columns()[i] for i in keys], input.num_rows() if keys else None)
    if not keys.num_columns() or num_partitions < 1:
        return take(input, np.empty(0, np.int64)), [0] * (max(num_partitions, 0) + 1)
    expect(keys.num_rows() == input.num_rows(), "keys", ValueError)
    # 값이 정하는 조각이어야 다른 표를 나눌 때도 같은 키가 같은 조각으로 간다.
    parts = np.full(input.num_rows(), seed, np.uint64)
    for column in keys.columns():
        parts = parts * np.uint64(0x9E3779B97F4A7C15) + _hashes(column)
        parts ^= parts >> np.uint64(29)
    parts = (parts % np.uint64(num_partitions)).astype(np.int64)
    order = SHUFFLE.permutation(len(parts))
    order = order[np.argsort(parts[order], kind="stable")]
    return take(input, order), [
        0,
        *np.cumsum(np.bincount(parts, minlength=num_partitions)).tolist(),
    ]


def _hashes(column):
    if is_text(column):
        words = to_host(column).fill_null(b"").dictionary_encode()
        different = words.dictionary.to_pylist()
        found = [int.from_bytes(word[-6:], "big") + len(word) for word in different]
        values = np.array(found or [0], np.uint64)[words.indices.to_numpy()]
    else:
        ranks([column])  # 견줄 수 없는 자료형이면 여기서 멈춘다.
        values = values_of(column)
        if values.dtype.kind == "f":
            values = (
                np.where(np.isnan(values), np.nan, values + 0.0).astype(np.float64).view(np.uint64)
            )
        values = values.astype(np.uint64)
    return np.where(valid_rows(column), values, np.uint64(12345))
