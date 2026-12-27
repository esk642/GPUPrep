"""열, 표, 값 하나. 그리고 열을 RAM의 Arrow 배열로 풀고(to_host) 다시 올리는(from_host) 일.

가짜 연산은 모두 "풀어서 NumPy나 Arrow로 계산하고 새로 올리기"로 한다. 풀 때는 진짜 libcudf가 조용히
틀리는 모양의 열을 찾아 오류를 내고, 올릴 때는 빈 값 자리를 쓰레기 값으로 채운다.
"""

import os

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import rmm
from pretend_device import PretendGpuError, view

from pylibcudf.types import ARROW, FIXED, STORED, DataType, TypeId, id_of

# 글자가 이보다 많으면 경계가 64비트가 된다. 진짜도 이 환경 변수를 읽는다.
LARGE_TEXT = min(int(os.environ.get("LIBCUDF_LARGE_STRINGS_THRESHOLD", 2**31 - 1)), 2**31 - 1)
GARBAGE = 0xA5


class gpumemoryview:
    """GPU 메모리를 가리키기만 한다. 가리키는 것이 사라지지 않게 붙들고는 있다."""

    def __init__(self, data):
        if not hasattr(data, "__cuda_array_interface__"):
            raise ValueError("gpumemoryview needs an object supporting the CUDA array interface")
        self.obj = data
        self.cai = dict(data.__cuda_array_interface__)
        if self.cai.get("strides"):
            raise ValueError("gpumemoryview는 이어진 메모리만 볼 수 있습니다.")
        self.ptr = self.cai["data"][0]
        self.size = self.nbytes = (
            int(np.prod(self.cai["shape"])) * np.dtype(self.cai["typestr"]).itemsize
        )

    @property
    def __cuda_array_interface__(self):
        return self.cai

    def __len__(self):
        return self.cai["shape"][0]


class _Buffer:
    """libcudf가 만든 버퍼. 자료형을 몰라서 언제나 바이트로 보인다."""

    def __init__(self, size):
        self._memory = rmm.DeviceBuffer(size=size)
        self.__cuda_array_interface__ = {
            "shape": (size,),
            "typestr": "|u1",
            "version": 3,
            "strides": None,
            "data": (self._memory.ptr, False),
        }


def upload(host):
    """NumPy 배열을 지금의 메모리 풀에 올린다."""
    host = np.ascontiguousarray(host)
    made = gpumemoryview(_Buffer(host.nbytes))
    view(made.ptr, host.nbytes)[:] = np.frombuffer(host, np.uint8) if host.size else []
    return made


def _is_span(given):
    return hasattr(given, "ptr") and hasattr(given, "size")


class Column:
    __hash__ = None

    def __init__(self, data_type, size, data, mask, null_count, offset, children, validate=True):
        if not isinstance(data_type, DataType):
            raise TypeError("data_type은 DataType이어야 합니다.")
        children = list(children)
        if not all(isinstance(child, Column) for child in children):
            raise ValueError("All children must be pylibcudf Column objects")
        for name, given in (("data", data), ("mask", mask)):
            if given is not None and not _is_span(given):
                raise TypeError(f"{name} must satisfy Span protocol (have .ptr and .size)")
        for number in (size, null_count, offset):
            if not -(2**31) <= number < 2**31:
                raise OverflowError("value too large to convert to size_type")
        self._type, self._size, self._data, self._mask = data_type, size, data, mask
        self._null_count, self._offset, self._children = null_count, offset, children

    def type(self):
        return self._type

    def size(self):
        return self._size

    def offset(self):
        return self._offset

    def null_count(self):
        return self._null_count

    def data(self):
        return self._data

    def null_mask(self):
        return self._mask

    def child(self, index):
        return self._children[index]

    def children(self):
        return self._children

    def num_children(self):
        return len(self._children)

    def device_buffer_size(self):
        mine = sum(part.size for part in (self._data, self._mask) if part is not None)
        return mine + sum(child.device_buffer_size() for child in self._children)

    def with_mask(self, mask, null_count, validate=True):
        if mask is None and null_count > 0:
            raise ValueError("Empty mask must have null count of zero")
        shape = self._data, mask, null_count, self._offset, self._children
        return Column(self._type, self._size, *shape)

    def copy(self, stream=None, mr=None):
        return from_host(to_host(self), self._type)

    @staticmethod
    def from_arrow(obj, dtype=None, stream=None, mr=None):
        if dtype is not None:
            raise NotImplementedError("Creating a Column with the dtype argument specified.")
        if not isinstance(obj, pa.Array):
            raise ValueError(f"가짜 pylibcudf는 Arrow 배열만 올립니다: {type(obj)}")
        _refuse_bits_from_the_middle(obj)
        return from_host(obj)

    def to_arrow(self, metadata=None, stream=None):
        if metadata is not None or self._type.id() in (TypeId.LIST, TypeId.STRUCT):
            raise NotImplementedError("목록과 객체를 to_arrow()로 내리는 것은 흉내 내지 않습니다.")
        host = to_host(self)
        if self._type.id() != TypeId.STRING:
            return host
        wide = self._size and self._children[0].type().id() == TypeId.INT64
        if wide:
            return host.view(pa.large_string())
        return host.cast(pa.binary()).view(pa.string())

    @staticmethod
    def from_scalar(scalar, size, stream=None, mr=None):
        places = pa.array(np.zeros(size, np.int64))
        return from_host(scalar._value.take(places), scalar._type)

    def to_scalar(self, stream=None, mr=None):
        if self._size != 1:
            raise ValueError("to_scalar only works for columns of size 1")
        return Scalar._of(to_host(self), self._type)


def _refuse_bits_from_the_middle(array):
    bits = array.null_count or pa.types.is_boolean(array.type)
    if array.offset and bits:
        raise RuntimeError(
            "빈 값이나 참/거짓이 있는 열을 중간부터 잘라 올리면 진짜는 실패할 때가 있습니다."
        )
    if pa.types.is_list(array.type):
        _refuse_bits_from_the_middle(array.values)
    elif pa.types.is_struct(array.type) and not array.offset:
        for i in range(array.type.num_fields):
            _refuse_bits_from_the_middle(array.field(i))


class Table:
    __hash__ = None

    def __init__(self, columns, num_rows=None):
        self._columns = tuple(columns)
        if not all(isinstance(column, Column) for column in self._columns):
            raise ValueError("All columns must be pylibcudf Column objects")
        first = self._columns[0].size() if self._columns else 0
        self._rows = first if num_rows is None else num_rows
        # 진짜는 만들 때 보지 않고 함수에 넘길 때 "Column size mismatch"로 멈춘다.
        if any(column.size() != self._rows for column in self._columns):
            raise PretendGpuError(
                f"표의 열마다 행의 수가 다릅니다: {[column.size() for column in self._columns]}"
            )

    def columns(self):
        return self._columns

    def num_columns(self):
        return len(self._columns)

    def num_rows(self):
        return self._rows


class Scalar:
    """값 하나. 길이가 1인 Arrow 배열로 들고 있는다."""

    @classmethod
    def _of(cls, value, kind):
        made = object.__new__(cls)
        made._value, made._type = value, kind
        return made

    @staticmethod
    def from_arrow(pa_val, dtype=None, stream=None):
        if not isinstance(pa_val, pa.Scalar):
            raise TypeError("from_arrow에는 Arrow의 값을 넘겨야 합니다.")
        array = pa.array([pa_val.as_py()], pa_val.type)
        return Column.from_arrow(array, dtype).to_scalar()

    def type(self):
        return self._type

    def is_valid(self, stream=None):
        return not self._value.null_count

    def to_arrow(self, metadata=None, stream=None):
        return Column.from_scalar(self, 1).to_arrow(metadata)[0]


# ------------------------------------------------------------------ 풀기


def is_text(column):
    return column.type().id() == TypeId.STRING


def valid_rows(column):
    """행마다 값이 있는지. 적어 둔 빈 값의 수가 표시와 다르면 진짜는 어떻게 될지 모른다."""
    rows, mask = column.size(), column.null_mask()
    if mask is None or not rows:
        if column.null_count():
            raise PretendGpuError("빈 값 표시가 없는데 null_count가 0이 아닙니다.")
        return np.ones(rows, bool)
    first = column.offset()
    bits = view(mask.ptr, (first + rows + 7) // 8)
    valid = np.unpackbits(bits, count=first + rows, bitorder="little")[first:].astype(bool)
    missing = rows - int(np.count_nonzero(valid))
    if missing != column.null_count():
        raise PretendGpuError(
            f"null_count는 {column.null_count()}인데 표시에서 센 빈 값은 {missing}개입니다. "
            "진짜 libcudf는 조용히 틀립니다."
        )
    return valid


def values_of(column):
    """값 하나의 크기가 정해진 열의 NumPy 배열. 빈 값 자리에는 쓰레기 값이 있을 수 있다."""
    kind = STORED[column.type().id()]
    if not column.size():
        return np.empty(0, kind)
    start = column.data().ptr + column.offset() * kind.itemsize
    return view(start, column.size(), kind, column.data())


def _boundaries(column, valid):
    """글자나 목록 열의 경계. 빈 값인 행에 내용이 남아 있으면 진짜 libcudf가 틀릴 때가 있다."""
    child = column.child(0)
    kinds = (TypeId.INT32, TypeId.INT64) if is_text(column) else (TypeId.INT32,)
    if child.type().id() not in kinds or child.offset() or child.null_count():
        raise PretendGpuError("경계 열의 자료형이 다르거나, 중간부터 시작하거나, 빈 값이 있습니다.")
    kind = STORED[child.type().id()]
    if child.size() < column.offset() + column.size() + 1:
        raise PretendGpuError("경계의 수가 행의 수보다 하나 더 많아야 합니다.")
    start = child.data().ptr + column.offset() * kind.itemsize
    ends = view(start, column.size() + 1, kind).astype(np.int64)
    sizes = np.diff(ends)
    if ends[0] < 0 or (sizes < 0).any():
        raise PretendGpuError("경계가 줄어드는 곳이 있습니다.")
    if sizes[~valid].any():
        raise PretendGpuError(
            "빈 값인 행에 내용이 남아 있습니다. 진짜는 이런 열을 조용히 잘못 계산할 때가 있습니다."
        )
    return ends


def to_host(column):
    """열을 RAM의 Arrow 배열로. 글자는 UTF-8이 아닐 수도 있어서 large_binary로 푼다."""
    kind, rows = column.type().id(), column.size()
    if not rows:
        return pa.array([], host_type(column))
    valid = valid_rows(column)
    marks = marks_of(valid)
    if kind == TypeId.STRUCT:
        first = column.offset()
        fields = [to_host(sliced(child, first, first + rows)) for child in column.children()]
        return pa.Array.from_buffers(
            _struct_type([field.type for field in fields]), rows, [marks], children=fields
        )
    if kind in (TypeId.STRING, TypeId.LIST):
        ends = _boundaries(column, valid)
        first, last = int(ends[0]), int(ends[-1])
        if kind == TypeId.LIST:
            items = to_host(sliced(column.child(1), first, last))
            ends = pa.py_buffer((ends - first).astype(np.int32))
            return pa.Array.from_buffers(
                pa.list_(items.type), rows, [marks, ends], children=[items]
            )
        content = b""
        if last > first:
            content = view(column.data().ptr + first, last - first).copy()
        buffers = [marks, pa.py_buffer(ends - first), pa.py_buffer(content)]
        return pa.Array.from_buffers(pa.large_binary(), rows, buffers)
    values = values_of(column)
    if kind == TypeId.BOOL8:
        if (values[valid] > 1).any():
            raise PretendGpuError(
                "참/거짓 열에 0과 1이 아닌 값이 있습니다. 쓰레기 값을 읽은 것 같습니다."
            )
        values = np.packbits(values == 1, bitorder="little")
    else:
        values = values.copy()
    return pa.Array.from_buffers(ARROW[kind], rows, [marks, pa.py_buffer(values)])


def marks_of(valid):
    """Arrow가 쓰는 빈 값 표시. 모두 값이 있으면 없다."""
    return None if valid.all() else pa.py_buffer(np.packbits(valid, bitorder="little"))


def _struct_type(kinds):
    return pa.struct([(str(i), kind) for i, kind in enumerate(kinds)])


def host_type(column):
    kind = column.type().id()
    if kind == TypeId.STRING:
        return pa.large_binary()
    if kind == TypeId.STRUCT:
        return _struct_type([host_type(child) for child in column.children()])
    if kind == TypeId.LIST:
        # 행이 없는 목록 열은 안쪽 열이 없을 수도 있다.
        return pa.list_(host_type(column.child(1)) if column.num_children() else pa.int8())
    return ARROW[kind]


def sliced(column, first, last):
    """복사하지 않고 일부 행만 보는 열. 자식은 그대로 두고 어디부터 보는지만 바꾼다."""
    if (first, last) == (0, column.size()):
        return column
    part = Column(
        column.type(), last - first, column.data(), column.null_mask(), 0,
        column.offset() + first, column.children(),
    )  # fmt: skip
    if column.null_count() and last > first:
        begin, end = part.offset(), part.offset() + part.size()
        bits = np.unpackbits(view(part._mask.ptr, (end + 7) // 8), count=end, bitorder="little")
        part._null_count = part.size() - int(np.count_nonzero(bits[begin:]))
    return part


# ------------------------------------------------------------------ 올리기


def from_host(array, kind=None):
    """Arrow 배열을 새 열로 올린다. 빈 값 자리에는 쓰레기 값을 넣는다."""
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
        array = array if isinstance(array, pa.Array) else pa.concat_arrays(array.chunks)
    if kind is None:
        kind = DataType(_id_of_host(array.type))
    rows = len(array)
    if not rows and kind.id() == TypeId.STRING:
        return Column(kind, 0, None, None, 0, 0, [])  # 진짜도 빈 글자 열에는 경계가 없다.
    valid = np.asarray(array.is_valid())
    mask = None
    if array.null_count:
        # 진짜는 표시를 64바이트 단위로 잡고, 행이 없는 자리의 비트는 정해져 있지 않다.
        bits = np.full(-(-rows // 512) * 64, GARBAGE, np.uint8)
        whole = np.unpackbits(bits, bitorder="little")
        whole[:rows] = valid
        mask = upload(np.packbits(whole, bitorder="little"))
    shape = mask, array.null_count, 0
    if kind.id() == TypeId.STRUCT:
        fields = [from_host(array.field(i)) for i in range(array.type.num_fields)]
        return Column(kind, rows, None, *shape, fields)
    if kind.id() == TypeId.LIST:
        sizes = np.where(valid, np.diff(np.asarray(array.offsets)), 0)
        ends = np.concatenate([[0], np.cumsum(sizes)])
        if ends[-1] >= 2**31:
            raise OverflowError("목록에 든 항목이 2^31개를 넘습니다.")
        return Column(
            kind, rows, None, *shape, [_ends(ends, wide=False), from_host(array.flatten())]
        )
    if kind.id() == TypeId.STRING:
        content, ends = _joined(array, valid)
        ends = _ends(ends, wide=ends[-1] >= LARGE_TEXT)
        return Column(kind, rows, upload(content), *shape, [ends])
    stored = STORED[kind.id()]
    buffer, first = array.buffers()[1], array.offset
    if pa.types.is_boolean(array.type):
        bits = np.frombuffer(buffer, np.uint8)
        values = np.unpackbits(bits, count=first + rows, bitorder="little")[first:].copy()
    elif buffer is None:
        values = np.zeros(rows, stored)
    else:
        values = np.frombuffer(buffer, stored, rows, first * stored.itemsize).copy()
    if array.null_count:
        values[~valid] = np.frombuffer(bytes([GARBAGE]) * stored.itemsize, stored)
    return Column(kind, rows, upload(values), *shape, [])


def _id_of_host(kind):
    return TypeId.STRING if pa.types.is_large_binary(kind) else id_of(kind)


def _ends(ends, wide):
    kind = TypeId.INT64 if wide else TypeId.INT32
    return Column(DataType(kind), len(ends), upload(ends.astype(STORED[kind])), None, 0, 0, [])


def _joined(array, valid):
    """글자 배열의 (빈 값의 내용을 뺀 모든 바이트, 0부터 시작하는 행마다의 경계)."""
    large = pa.types.is_large_binary(array.type) or pa.types.is_large_string(array.type)
    _, ends, content = array.buffers()
    ends = np.frombuffer(ends, np.int64 if large else np.int32)
    ends = ends[array.offset : array.offset + len(array) + 1].astype(np.int64)
    content = np.frombuffer(content or b"", np.uint8)
    sizes = np.diff(ends)
    if sizes[~valid].any():
        kept = pc.fill_null(array.cast(pa.large_binary()), b"")
        return _joined(kept, np.ones(len(array), bool))
    return content[ends[0] : ends[-1]], ends - ends[0]


def fixed(values, kind, valid=None):
    """NumPy 배열로 값의 크기가 정해진 열을 만든다. valid가 거짓인 행은 빈 값이다."""
    stored = STORED[kind]
    values = np.ascontiguousarray(values).astype(stored, copy=True)
    if valid is None or valid.all():
        return Column(DataType(kind), len(values), upload(values), None, 0, 0, [])
    values[~valid] = np.frombuffer(bytes([GARBAGE]) * stored.itemsize, stored)
    padded = np.full(-(-len(values) // 512) * 512, 1, np.uint8)
    padded[: len(values)] = valid
    missing = len(values) - int(np.count_nonzero(valid))
    mask = upload(np.packbits(padded, bitorder="little"))
    return Column(DataType(kind), len(values), upload(values), mask, missing, 0, [])


def is_fixed(kind):
    return kind in FIXED
