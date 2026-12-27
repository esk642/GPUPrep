"""열의 계산, 모으기, 묶기.

계산의 자료형은 C++의 규칙을 따른다. int64와 float32를 더하면 float32가 되고, int64와 uint64를
견주면 둘 다 부호 없는 수로 본다. 값이 있는 행에서 답이 정해져 있지 않은 계산을 하면 오류를 낸다.
"""

import operator
from enum import IntEnum

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pretend_device import PretendGpuError

from pylibcudf import types as t
from pylibcudf.column import (
    Column,
    DataType,
    Scalar,
    Table,
    fixed,
    from_host,
    is_text,
    to_host,
    upload,
    valid_rows,
    values_of,
)
from pylibcudf.rows import SHUFFLE, expect, ranks, same_rows, take, working_space
from pylibcudf.types import Interpolation, NullPolicy, Sorted, TypeId

UnaryOperator = IntEnum(
    "UnaryOperator",
    "SIN COS TAN ARCSIN ARCCOS ARCTAN SINH COSH TANH ARCSINH ARCCOSH ARCTANH EXP LOG SQRT CBRT "
    "CEIL FLOOR ABS RINT BIT_COUNT BIT_INVERT NOT NEGATE NEG_OVERFLOW ABS_OVERFLOW",
    start=0,
)
BinaryOperator = IntEnum(
    "BinaryOperator",
    "ADD SUB MUL DIV TRUE_DIV FLOOR_DIV MOD PMOD PYMOD POW INT_POW LOG_BASE ATAN2 SHIFT_LEFT "
    "SHIFT_RIGHT SHIFT_RIGHT_UNSIGNED BITWISE_AND BITWISE_OR BITWISE_XOR LOGICAL_AND LOGICAL_OR "
    "EQUAL NOT_EQUAL LESS GREATER LESS_EQUAL GREATER_EQUAL NULL_EQUALS NULL_NOT_EQUALS NULL_MAX "
    "NULL_MIN GENERIC_BINARY NULL_LOGICAL_AND NULL_LOGICAL_OR ADD_OVERFLOW SUB_OVERFLOW "
    "MUL_OVERFLOW DIV_OVERFLOW MOD_OVERFLOW",
    start=0,
)
RoundingMethod = IntEnum("RoundingMethod", "HALF_UP HALF_EVEN", start=0)
ScanType = IntEnum("ScanType", "INCLUSIVE EXCLUSIVE", start=0)
DatetimeComponent = IntEnum(
    "DatetimeComponent",
    "YEAR MONTH DAY WEEKDAY HOUR MINUTE SECOND MILLISECOND MICROSECOND NANOSECOND",
    start=0,
)
NANOSECONDS = {"D": 86400 * 10**9, "s": 10**9, "ms": 10**6, "us": 1000, "ns": 1}


def _not_here(what):
    return NotImplementedError(
        f"가짜 pylibcudf에는 {what}이(가) 없습니다. libcudf의 헤더에서 뜻을 확인하고 "
        "tests/pretend_gpu/packages/pylibcudf에 더해 주세요."
    )


# ------------------------------------------------------------------ 열 하나


def is_null(input, stream=None, mr=None):
    return fixed(~valid_rows(input), TypeId.BOOL8)


def is_valid(input, stream=None, mr=None):
    return fixed(valid_rows(input), TypeId.BOOL8)


def is_nan(input, stream=None, mr=None):
    """빈 값인 행은 NaN이 아니다."""
    expect(t.is_floating(input.type().id()), "NAN is only valid for floating point types")
    return fixed(valid_rows(input) & np.isnan(values_of(input)), TypeId.BOOL8)


def is_not_nan(input, stream=None, mr=None):
    expect(t.is_floating(input.type().id()), "NAN is only valid for floating point types")
    return fixed(~(valid_rows(input) & np.isnan(values_of(input))), TypeId.BOOL8)


def _unit(kind):
    """시각과 간격의 단위가 몇 나노초인지."""
    return NANOSECONDS["D" if kind.name.endswith("_DAYS") else t.UNITS[kind.name.split("_")[1]]]


def convert(values, valid, before, after):
    """C++의 static_cast. 담을 수 없는 소수를 정수로 바꾸는 것은 장치마다 답이 다르다."""
    stored = t.STORED[after]
    if after == TypeId.BOOL8:
        return values != 0
    if values.dtype.kind == "f" and stored.kind in "iu":
        limits = np.iinfo(stored)
        good = (values > float(limits.min) - 1) & (values < float(limits.max) + 1)
        if not good[valid].all():
            raise PretendGpuError(f"{after.name}에 담을 수 없는 소수를 정수로 바꿨습니다.")
        values = np.where(good, values, 0)
    with np.errstate(all="ignore"):
        return values.astype(stored)


def cast(input, data_type, stream=None, mr=None):
    before, after = input.type().id(), data_type.id()
    expect(
        before in t.FIXED and after in t.FIXED, "Unary cast type must be fixed-width.", TypeError
    )
    valid, values = valid_rows(input), values_of(input)
    if t.is_number(before) and t.is_number(after):
        return fixed(convert(values, valid, before, after), after, valid)
    if t.is_timestamp(before) and t.is_timestamp(after):
        # 더 큰 단위로 바꿀 때는 1970년 전에도 아래로 내린다.
        ratio = _unit(before) / _unit(after)
        if ratio <= 1:
            values = np.floor_divide(values.astype(np.int64), round(1 / ratio))
        else:
            wide = values.astype(np.int64)
            values = wide * int(ratio)
            if (values // int(ratio) != wide)[valid].any():
                raise PretendGpuError("시각의 단위를 바꾸다 넘쳤습니다. 진짜는 조용히 틀립니다.")
        return fixed(values, after, valid)
    raise _not_here(f"{before.name}에서 {after.name}(으)로 바꾸기")


def bit_cast(input, data_type, stream=None, mr=None):
    before, after = t.STORED[input.type().id()], t.STORED[data_type.id()]
    expect(before.itemsize == after.itemsize, "Data types must be the same size")
    return fixed(values_of(input).view(after), data_type.id(), valid_rows(input))


def is_supported_cast(from_, to):
    kinds = from_.id(), to.id()
    return all(map(t.is_number, kinds)) or all(map(t.is_timestamp, kinds))


def unary_operation(input, op, stream=None, mr=None):
    kind, valid, values = input.type().id(), valid_rows(input), values_of(input)
    if op == UnaryOperator.NOT:
        expect(t.is_number(kind), "Unsupported type for operator", TypeError)
        return fixed(values == 0, TypeId.BOOL8, valid)
    if op in (UnaryOperator.RINT, UnaryOperator.SQRT):
        expect(t.is_floating(kind), "Unsupported type for operator", TypeError)
    simple = {
        UnaryOperator.CEIL: np.ceil,
        UnaryOperator.FLOOR: np.floor,
        UnaryOperator.RINT: np.rint,
        UnaryOperator.SQRT: np.sqrt,
        UnaryOperator.ABS: np.abs,
        UnaryOperator.NEGATE: np.negative,
        UnaryOperator.BIT_INVERT: np.invert,
    }
    whole = op in (UnaryOperator.CEIL, UnaryOperator.FLOOR) and not t.is_floating(kind)
    if op not in simple or kind == TypeId.BOOL8 or not t.is_number(kind) or whole:
        raise _not_here(f"{kind.name} 열의 {op.name}")
    with np.errstate(all="ignore"):
        return fixed(simple[op](values), kind, valid)


def round_(source, decimal_places=0, round_method=RoundingMethod.HALF_UP, stream=None, mr=None):
    """소수를 정수 자리에서 반올림하는 것만 흉내 낸다.

    자릿수가 있을 때 진짜가 곱하고 나누는 순서는 헤더에 없어서 끝자리를 맞출 수 없다.
    """
    kind = source.type().id()
    if decimal_places or not t.is_floating(kind):
        raise _not_here(f"{kind.name} 열을 소수점 아래 {decimal_places}자리로 반올림하기")
    values = values_of(source)
    with np.errstate(all="ignore"):
        half_up = np.trunc(values) + np.trunc(2 * (values - np.trunc(values)))
        rounded = half_up if round_method == RoundingMethod.HALF_UP else np.rint(values)
    return fixed(np.copysign(rounded, values), kind, valid_rows(source))


def bools_to_mask(input, stream=None, mr=None):
    """참인 행의 비트를 켠 표시와 꺼진 비트의 수. 빈 값은 거짓이다."""
    expect(input.type().id() == TypeId.BOOL8, "Input is not of type bool")
    rows = input.size()
    if not rows:
        return upload(np.empty(0, np.uint8)), 0
    host = to_host(input).fill_null(False)
    flags = np.zeros(-(-rows // 512) * 512, bool)
    flags[:rows] = np.asarray(host)
    return upload(np.packbits(flags, bitorder="little")), rows - int(flags.sum())


def extract_datetime_component(input, component, stream=None, mr=None):
    """결과는 INT16. 요일은 월요일이 1이다."""
    kind = input.type().id()
    expect(t.is_timestamp(kind), "Extract component requires timestamp column")
    ticks, valid = values_of(input).astype(np.int64), valid_rows(input)
    ticks = np.where(valid, ticks, 0)
    unit = _unit(kind)
    days = ticks // (NANOSECONDS["D"] // unit)
    inside = (ticks - days * (NANOSECONDS["D"] // unit)) * unit
    C = DatetimeComponent
    if component in (C.YEAR, C.MONTH, C.DAY):
        dates = days.astype("M8[D]")
        months = dates.astype("M8[M]")
        found = {
            C.YEAR: dates.astype("M8[Y]").astype(np.int64) + 1970,
            C.MONTH: months.astype(np.int64) % 12 + 1,
            C.DAY: (dates - months.astype("M8[D]")).astype(np.int64) + 1,
        }[component]
    elif component == C.WEEKDAY:
        found = (days + 3) % 7 + 1
    else:
        size, most = {
            C.HOUR: (3600 * 10**9, 24),
            C.MINUTE: (60 * 10**9, 60),
            C.SECOND: (10**9, 60),
            C.MILLISECOND: (10**6, 1000),
            C.MICROSECOND: (1000, 1000),
            C.NANOSECOND: (1, 1000),
        }[component]
        found = inside // size % most
    return fixed(found, TypeId.INT16, valid)


# ------------------------------------------------------------------ 두 열


def _common(left, right):
    """C++에서 두 수를 함께 계산할 때의 자료형(std::common_type)."""
    if "f" in (left.kind, right.kind):
        return np.dtype("f8" if np.dtype("f8") in (left, right) else "f4")
    left, right = (np.dtype("i4") if kind.itemsize < 4 else kind for kind in (left, right))
    if left.itemsize != right.itemsize:
        return max(left, right, key=lambda kind: kind.itemsize)
    return left if left.kind == "u" else right


COMPARE = {
    BinaryOperator.EQUAL: operator.eq,
    BinaryOperator.NOT_EQUAL: operator.ne,
    BinaryOperator.LESS: operator.lt,
    BinaryOperator.GREATER: operator.gt,
    BinaryOperator.LESS_EQUAL: operator.le,
    BinaryOperator.GREATER_EQUAL: operator.ge,
}
ARITHMETIC = {
    BinaryOperator.ADD: operator.add,
    BinaryOperator.SUB: operator.sub,
    BinaryOperator.MUL: operator.mul,
    BinaryOperator.ADD_OVERFLOW: operator.add,
    BinaryOperator.SUB_OVERFLOW: operator.sub,
    BinaryOperator.MUL_OVERFLOW: operator.mul,
}
BITS = {
    BinaryOperator.BITWISE_AND: operator.and_,
    BinaryOperator.BITWISE_OR: operator.or_,
    BinaryOperator.BITWISE_XOR: operator.xor,
}


def binary_operation(lhs, rhs, op, output_type, stream=None, mr=None):
    if isinstance(lhs, Scalar) and isinstance(rhs, Scalar):
        raise ValueError("lhs and rhs cannot both be scalars")
    rows = (rhs if isinstance(lhs, Scalar) else lhs).size()
    left, right = (
        Column.from_scalar(one, rows) if isinstance(one, Scalar) else one for one in (lhs, rhs)
    )
    expect(left.size() == right.size(), "Column sizes don't match", ValueError)
    kinds, after = (left.type().id(), right.type().id()), output_type.id()
    valids = valid_rows(left), valid_rows(right)
    both = valids[0] & valids[1]

    if op in COMPARE:
        expect(after == TypeId.BOOL8, "output_type must be bool for comparison")
        if kinds == (TypeId.STRING, TypeId.STRING):
            rank = ranks([left, right])
            values = COMPARE[op](rank[:rows], rank[rows:])
        else:
            same_time = kinds[0] == kinds[1] and not t.is_number(kinds[0]) and kinds[0] in t.FIXED
            if not (same_time or all(map(t.is_number, kinds))):
                raise _not_here(f"{kinds[0].name}와 {kinds[1].name}의 비교")
            a, b = values_of(left), values_of(right)
            kind = _common(a.dtype, b.dtype)
            values = COMPARE[op](_as(a, kind), _as(b, kind))
        return fixed(values, TypeId.BOOL8, both)

    if op in (BinaryOperator.NULL_LOGICAL_AND, BinaryOperator.NULL_LOGICAL_OR):
        expect(after == TypeId.BOOL8, "output_type must be bool for logical operations")
        expect(all(map(t.is_number, kinds)), "Unsupported operator for these types", TypeError)
        # 한쪽만 알아도 답이 정해지면 빈 값이 아니다.
        settles = op == BinaryOperator.NULL_LOGICAL_OR
        a, b = values_of(left) != 0, values_of(right) != 0
        settled = (valids[0] & (a == settles)) | (valids[1] & (b == settles))
        return fixed(np.where(settled, settles, not settles), TypeId.BOOL8, settled | both)

    if not all(map(t.is_number, (*kinds, after))):
        raise _not_here(f"{kinds[0].name}와 {kinds[1].name}의 {op.name}")
    a, b = values_of(left), values_of(right)
    kind = _common(a.dtype, b.dtype)
    if op == BinaryOperator.SHIFT_RIGHT:
        expect(all(map(t.is_whole, kinds)), "Unsupported operator for these types", TypeError)
        kind = _common(a.dtype, a.dtype)
        if ((b < 0) | (b >= kind.itemsize * 8))[both].any():
            raise PretendGpuError("자료형의 폭만큼 또는 그보다 많이 밀었습니다.")
        values = a.astype(kind) >> np.where(both, b, 0).astype(kind)
    elif op in BITS:
        expect(all(map(t.is_whole, kinds)), "Unsupported operator for these types", TypeError)
        values = BITS[op](a.astype(kind), b.astype(kind))
    elif op == BinaryOperator.DIV:
        if kind.kind != "f" and ((b == 0) & both).any():
            raise PretendGpuError("정수를 0으로 나눴습니다. 진짜는 쓰레기 값을 냅니다.")
        with np.errstate(all="ignore"):
            if kind.kind == "f":
                values = _as(a, kind) / _as(b, kind)
            else:
                b = np.where(b == 0, 1, b)
                values = (
                    np.trunc(a / b)
                    if max(abs(a).max(initial=0), abs(b).max(initial=0)) < 2**53
                    else None
                )
                if values is None:
                    raise _not_here("큰 정수의 나눗셈")
    elif op in ARITHMETIC:
        checked = op.name.endswith("_OVERFLOW")
        if checked:
            expect(kinds[0] == kinds[1] == after and t.is_whole(after), "type mismatch", TypeError)
            kind = t.STORED[after]
        with np.errstate(all="ignore"):
            values = ARITHMETIC[op](_as(a, kind), _as(b, kind))
        if checked and _overflows(op, a, b, values)[both].any():
            raise RuntimeError("Operator evaluation failed: ARITHMETIC_OVERFLOW")
    else:
        raise _not_here(op.name)
    return fixed(convert(values, both, None, after), after, both)


def _as(values, kind):
    with np.errstate(all="ignore"):
        return values.astype(kind)


def _overflows(op, a, b, result):
    if op == BinaryOperator.MUL_OVERFLOW:
        near = a.astype(np.float64) * b.astype(np.float64)
        # 어림해도 답과 2^62보다 가까우면 넘치지 않은 것이다. 넘치면 2^64의 배수만큼 어긋난다.
        half = 2.0 ** (8 * result.dtype.itemsize - 2)
        return np.abs(near - result.astype(np.float64)) > half
    if result.dtype.kind == "u":
        return result < a if op == BinaryOperator.ADD_OVERFLOW else a < b
    sign = b if op == BinaryOperator.ADD_OVERFLOW else ~b
    return ((a ^ result) & (sign ^ result)) < 0


# ------------------------------------------------------------------ 모으기


class Aggregation:
    def __init__(self, name, **options):
        self.name, self.options = name, options


def _simple(name):
    return lambda: Aggregation(name)


sum_, min_, max_, mean, median = map(_simple, ("sum", "min", "max", "mean", "median"))


def count(null_handling=NullPolicy.EXCLUDE):
    return Aggregation("count", nulls=null_handling)


def nunique(null_handling=NullPolicy.EXCLUDE):
    return Aggregation("nunique", nulls=null_handling)


def quantile(quantiles, interp=Interpolation.LINEAR):
    return Aggregation("quantile", quantiles=list(quantiles), interp=interp)


def nth_element(n, null_handling=NullPolicy.INCLUDE):
    return Aggregation("nth_element", n=n, nulls=null_handling)


def variance(ddof=1):
    return Aggregation("variance", ddof=ddof)


def std(ddof=1):
    return Aggregation("std", ddof=ddof)


def scan(col, agg, inclusive, stream=None, mr=None):
    """처음부터 그 자리까지 모은다. 소수는 더하는 순서가 정해져 있지 않아서 정수만 한다."""
    kind, functions = col.type().id(), {"sum": np.add, "min": np.minimum, "max": np.maximum}
    if not t.is_whole(kind) or inclusive != ScanType.INCLUSIVE or agg.name not in functions:
        raise _not_here(f"{kind.name} 열의 {agg.name} scan")
    valid, values = valid_rows(col), values_of(col)
    edge = {"sum": 0, "min": np.iinfo(values.dtype).max, "max": np.iinfo(values.dtype).min}
    values = np.where(valid, values, edge[agg.name]).astype(values.dtype)
    return fixed(functions[agg.name].accumulate(values), kind, valid)


def minmax(col, stream=None, mr=None):
    found = [_groups(col, np.zeros(col.size(), np.int64), 1, one()) for one in (min_, max_)]
    return tuple(column.to_scalar() for column in found)


def reduce(col, agg, data_type, stream=None, mr=None):
    expect(agg.name in ("sum", "min", "max", "mean"), "reduce", NotImplementedError)
    if agg.name in ("min", "max"):
        expect(col.type() == data_type, "min/max output type must match input", ValueError)
    found = _groups(col, np.zeros(col.size(), np.int64), 1, agg)
    return (found if found.type() == data_type else cast(found, data_type)).to_scalar()


def _groups(column, group, groups, agg):
    """group[i]는 i번째 행이 든 묶음. 결과의 자료형은 aggregation.hpp의 target_type이다."""
    kind, valid = column.type().id(), valid_rows(column)
    name = agg.name
    if name == "nth_element":
        rows = (
            np.arange(len(group))
            if agg.options["nulls"] == NullPolicy.INCLUDE
            else np.flatnonzero(valid)
        )
        rows = rows[np.argsort(group[rows], kind="stable")]
        sizes = np.bincount(group[rows], minlength=groups)
        n = agg.options["n"]
        at = np.cumsum(sizes) - sizes + (n if n >= 0 else sizes + n)
        inside = (n < sizes) if n >= 0 else (-n <= sizes)
        places = np.where(inside, np.append(rows, 0)[np.where(inside, at, 0)], -1)
        return take(Table([column]), places).columns()[0]
    whole = agg.options.get("nulls") == NullPolicy.INCLUDE
    if name == "count":
        return fixed(np.bincount(group if whole else group[valid], minlength=groups), TypeId.INT32)
    if name in ("min", "max", "nunique"):
        rank = ranks([column])
        used = np.ones(len(group), bool) if whole else valid
        if name == "nunique":
            pairs = np.unique(group[used] * (rank.max(initial=0) + 2) + rank[used] + 1)
            found = pairs // (rank.max(initial=0) + 2)
            return fixed(np.bincount(found, minlength=groups), TypeId.INT32)
        if kind in t.FIXED and t.is_floating(kind) and np.isnan(values_of(column)[valid]).any():
            raise PretendGpuError(
                "NaN이 있는 소수의 min, max는 어떤 값이 나올지 헤더에 적혀 있지 않습니다."
            )
        # 같은 값(0.0과 -0.0)이면 아무 행이나 고른다.
        rows = SHUFFLE.permutation(np.flatnonzero(valid))
        rows = rows[np.lexsort([rank[rows] if name == "min" else -rank[rows], group[rows]])]
        first = np.searchsorted(group[rows], np.arange(groups))
        found = np.zeros(groups, bool)
        found[group[rows]] = True
        places = np.where(found, np.append(rows, 0)[first], -1)
        return take(Table([column]), places).columns()[0]

    expect(t.is_number(kind), f"Unsupported aggregation {name} for {kind.name}")
    values, group = values_of(column)[valid], group[valid]
    counts = np.bincount(group, minlength=groups)
    if name == "sum":
        if values.dtype.kind == "f":
            # 더하는 순서에 따라 끝자리가 달라진다. 진짜도 부를 때마다 다를 수 있다.
            mixed = SHUFFLE.permutation(len(values))
            values, group = values[mixed], group[mixed]
        total = np.zeros(groups, values.dtype if values.dtype.kind == "f" else np.int64)
        with np.errstate(all="ignore"):
            np.add.at(total, group, values.astype(total.dtype))
        return fixed(total, kind if t.is_floating(kind) else TypeId.INT64, counts > 0)
    values = values.astype(np.float64)
    with np.errstate(all="ignore"):
        if name in ("mean", "variance", "std"):
            total = np.bincount(group, values, groups)
            average = total / counts
            if name == "mean":
                return fixed(average, TypeId.FLOAT64, counts > 0)
            spare = counts - agg.options["ddof"]
            spread = np.bincount(group, (values - average[group]) ** 2, groups) / spare
            return fixed(
                spread if name == "variance" else np.sqrt(spread), TypeId.FLOAT64, spare > 0
            )
        if name in ("median", "quantile"):
            return _quantiles(values, group, counts, agg)
    raise _not_here(f"{name} 집계")


def _quantiles(values, group, counts, agg):
    """묶음마다 quantiles의 수만큼의 행이 차례로 나온다. NaN은 가장 크다."""
    wanted = np.array(agg.options.get("quantiles", [0.5]))
    if agg.options.get("interp", Interpolation.LINEAR) != Interpolation.LINEAR:
        raise _not_here("LINEAR가 아닌 분위수")
    lined = np.append(values[np.lexsort([values, group])], 0.0)
    begin = np.repeat(np.cumsum(counts) - counts, len(wanted))
    counts = np.repeat(counts, len(wanted))
    at = np.tile(wanted, len(begin) // len(wanted)) * np.maximum(counts - 1, 0)
    low = np.floor(at).astype(np.int64)
    high = np.minimum(low + 1, np.maximum(counts - 1, 0))
    a, b = lined[np.where(counts, begin + low, 0)], lined[np.where(counts, begin + high, 0)]
    return fixed(a + (at - low) * (b - a), TypeId.FLOAT64, counts > 0)


class GroupByRequest:
    def __init__(self, values, aggregations):
        self._values, self._aggregations = values, list(aggregations)


class GroupBy:
    """결과의 묶음은 순서가 정해져 있지 않다. 한 묶음 안에서는 원래 순서가 남는다(get_groups)."""

    def __init__(
        self, keys, null_handling=NullPolicy.EXCLUDE, keys_are_sorted=Sorted.NO,
        column_order=None, null_precedence=None,
    ):  # fmt: skip
        self._keys = keys
        (numbers,), (missing,) = same_rows([keys])
        if keys_are_sorted == Sorted.YES:
            # 이웃한 같은 값끼리만 묶는다. 떨어져 있으면 다른 묶음이 된다.
            numbers = np.cumsum(np.append(False, numbers[1:] != numbers[:-1])[: len(numbers)])
        self._used = np.ones(len(numbers), bool)
        if null_handling == NullPolicy.EXCLUDE:
            self._used = ~missing
        found, inverse = np.unique(numbers[self._used], return_inverse=True)
        self._count = len(found)
        self._numbers = inverse

    def _mixed(self):
        """부를 때마다 다른 순서로 묶음에 번호를 매긴다."""
        return SHUFFLE.permutation(self._count)[self._numbers]

    def aggregate(self, requests, stream=None, mr=None):
        group, rows = self._mixed(), np.flatnonzero(self._used)
        held = working_space(16 * len(rows))
        some = np.zeros(self._count, np.int64)
        mixed = SHUFFLE.permutation(len(rows))
        some[group[mixed]] = rows[mixed]  # 0.0과 -0.0처럼 같은 키 중 어느 것이 남을지는 모른다.
        results = []
        for request in requests:
            expect(request._values.size() == self._keys.num_rows(), "Size mismatch")
            values = request._values
            if len(rows) != values.size():
                values = take(Table([values]), rows).columns()[0]
            found = [_groups(values, group, self._count, one) for one in request._aggregations]
            results.append(found)
        del held
        # 한 요청의 결과마다 행의 수가 다를 수 있는 것은 quantile뿐이다.
        return take(self._keys, some), [Table(found) for found in results]

    def get_groups(self, values=None, stream=None, mr=None):
        group, rows = self._mixed(), np.flatnonzero(self._used)
        order = rows[np.argsort(group, kind="stable")]
        ends = [0, *np.cumsum(np.bincount(group, minlength=self._count)).tolist()]
        return ends, take(self._keys, order), None if values is None else take(values, order)


# ------------------------------------------------------------------ 숫자와 글자


def from_integers(integers, stream=None, mr=None):
    expect(t.is_whole(integers.type().id()), "Values for from_integers must be an integral type.")
    host = pc.cast(to_host(integers), pa.string())
    return from_host(host)


def to_integers(input, output_type, stream=None, mr=None):
    """맨 앞의 부호와 숫자까지만 읽는다. 숫자가 아니면 0이 되고 오류는 없다."""
    expect(
        is_text(input) and t.is_whole(output_type.id()),
        "Output for to_integers must be integral type.",
    )
    texts = pc.extract_regex(to_host(input).cast(pa.binary()), r"^(?P<n>[+-]?[0-9]+)").field(0)
    numbers = [int(one.as_py() or 0) for one in texts]
    stored = t.STORED[output_type.id()]
    if any(not np.iinfo(stored).min <= number <= np.iinfo(stored).max for number in numbers):
        raise PretendGpuError(f"{output_type}에 담을 수 없는 숫자입니다. 진짜는 조용히 넘칩니다.")
    return fixed(np.array(numbers, stored), output_type.id(), valid_rows(input))


def from_floats(floats, stream=None, mr=None):
    raise NotImplementedError(
        "from_floats가 소수를 몇 자리까지, 어떤 모양으로 적는지는 헤더에 없습니다. 자릿수가 줄어 "
        "다시 읽으면 다른 값이 될 수 있어서 흉내 내지 않습니다."
    )


def from_booleans(booleans, true_string, false_string, stream=None, mr=None):
    expect(booleans.type().id() == TypeId.BOOL8, "Input column must be boolean type")
    for word in (true_string, false_string):
        expect(word.is_valid() and word._value[0].as_py(), "Parameter must not be empty.")
    flags = to_host(booleans)
    words = pa.concat_arrays([false_string._value, true_string._value])
    return from_host(words.take(pc.cast(flags, pa.int64())), DataType(TypeId.STRING))
