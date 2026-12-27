"""자료형과 선택지들. 번호는 libcudf/include/cudf의 헤더에 적힌 순서와 같다."""

from enum import IntEnum

import numpy as np
import pyarrow as pa


def _names(title, names, start=0):
    return IntEnum(title, names, start=start)


TypeId = _names(
    "TypeId",
    "EMPTY INT8 INT16 INT32 INT64 UINT8 UINT16 UINT32 UINT64 FLOAT32 FLOAT64 BOOL8 "
    "TIMESTAMP_DAYS TIMESTAMP_SECONDS TIMESTAMP_MILLISECONDS TIMESTAMP_MICROSECONDS "
    "TIMESTAMP_NANOSECONDS DURATION_DAYS DURATION_SECONDS DURATION_MILLISECONDS "
    "DURATION_MICROSECONDS DURATION_NANOSECONDS DICTIONARY32 STRING LIST DECIMAL32 DECIMAL64 "
    "DECIMAL128 STRUCT",
)
NullOrder = _names("NullOrder", "AFTER BEFORE")
Order = _names("Order", "ASCENDING DESCENDING")
NullPolicy = _names("NullPolicy", "EXCLUDE INCLUDE")
NullEquality = _names("NullEquality", "EQUAL UNEQUAL")
Sorted = _names("Sorted", "NO YES")
Interpolation = _names("Interpolation", "LINEAR LOWER HIGHER MIDPOINT NEAREST NEAREST_HALF_UP")

UNITS = {"SECONDS": "s", "MILLISECONDS": "ms", "MICROSECONDS": "us", "NANOSECONDS": "ns"}
# 값 하나의 바이트가 정해져 있는 자료형. (담는 NumPy 자료형, Arrow 자료형)
FIXED = {
    **{TypeId[f"{kind}{bits}"]: (f"{letter}{bits // 8}", f"{kind.lower()}{bits}")
       for kind, letter in (("INT", "i"), ("UINT", "u")) for bits in (8, 16, 32, 64)},
    TypeId.FLOAT32: ("f4", "float32"),
    TypeId.FLOAT64: ("f8", "float64"),
    TypeId.BOOL8: ("u1", "bool"),
    TypeId.TIMESTAMP_DAYS: ("i4", "date32[day]"),
    **{TypeId[f"TIMESTAMP_{name}"]: ("i8", f"timestamp[{unit}]") for name, unit in UNITS.items()},
    **{TypeId[f"DURATION_{name}"]: ("i8", f"duration[{unit}]") for name, unit in UNITS.items()},
}  # fmt: skip
STORED = {kind: np.dtype(stored) for kind, (stored, _) in FIXED.items()}
ARROW = {kind: pa.type_for_alias(alias) for kind, (_, alias) in FIXED.items()}
FROM_ARROW = {arrow: kind for kind, arrow in ARROW.items()}


class DataType:
    def __init__(self, type_id, scale=0):
        if scale:
            raise NotImplementedError("소수점 자리가 정해진 십진수는 흉내 내지 않습니다.")
        self._id = TypeId(type_id)

    def id(self):
        return self._id

    def scale(self):
        return 0

    def __eq__(self, other):
        return isinstance(other, DataType) and self._id == other._id

    def __hash__(self):
        return hash(self._id)

    def __repr__(self):
        return f"DataType({self._id.name})"

    @staticmethod
    def from_arrow(kind):
        return DataType(id_of(kind))


def id_of(kind):
    """Arrow 자료형을 담는 libcudf의 자료형."""
    if pa.types.is_timestamp(kind):
        kind = pa.timestamp(kind.unit)  # libcudf는 시간대를 모른다.
    if kind in FROM_ARROW:
        return FROM_ARROW[kind]
    if pa.types.is_string(kind) or pa.types.is_large_string(kind):
        return TypeId.STRING
    if pa.types.is_list(kind):
        return TypeId.LIST
    if pa.types.is_struct(kind):
        return TypeId.STRUCT
    # binary도 여기로 온다. libcudf의 from_arrow가 어떻게 읽는지 확인하지 못했다.
    raise TypeError(f"가짜 pylibcudf는 {kind}을 열로 바꾸지 않습니다.")


def is_number(kind):
    return TypeId.INT8 <= kind <= TypeId.BOOL8


def is_whole(kind):
    return TypeId.INT8 <= kind <= TypeId.UINT64


def is_floating(kind):
    return kind in (TypeId.FLOAT32, TypeId.FLOAT64)


def is_timestamp(kind):
    return TypeId.TIMESTAMP_DAYS <= kind <= TypeId.TIMESTAMP_NANOSECONDS


def is_duration(kind):
    return TypeId.DURATION_DAYS <= kind <= TypeId.DURATION_NANOSECONDS
