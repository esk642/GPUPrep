"""칸마다 크기가 같은 숫자 배열. 크기를 맞춘 그림과 길이를 맞춘 소리가 여기에 담긴다.

Arrow의 fixed_shape_tensor를 쓰지 않은 이유: Parquet이 그것을 숫자 하나하나의 목록으로 저장해서,
224x224 그림을 쓰고 읽는 데 바이트 한 덩어리로 저장할 때의 열 배쯤 걸렸다. 그래서 칸마다 바이트 한
덩어리로 둔다.
이 패키지 없이 읽으면 그냥 바이트라서 np.frombuffer(칸, np.uint8).reshape(크기)로 쓴다. 소리는
np.uint8 대신 np.float32다.

모든 칸의 길이가 같지만 길이가 정해진 바이트(fixed_size_binary)로 두지도 않는다. libcudf가 그 길이를
255까지만 바르게 저장한다. 경계가 64비트라서 한 열이 2GB를 넘어도 된다.
"""

import json
import math

import numpy as np
import pyarrow as pa


class ArrayValue(pa.ExtensionScalar):
    def as_py(self, **_):
        if not self.is_valid:
            return None
        return np.frombuffer(self.value.as_py(), self.type.dtype).reshape(self.type.shape)


class ArrayValues(pa.ExtensionArray):
    def to_numpy(self, zero_copy_only=False, **_):
        """(행, *크기) 모양의 배열. 빈 값인 행은 0으로 채워져 있다."""
        kept, valid = self.present()
        if valid.all():
            return kept
        found = np.zeros((len(valid), *self.type.shape), self.type.dtype)
        found[valid] = kept
        return found

    def present(self):
        """(빈 값이 아닌 행만 모은 배열, 행마다 빈 값이 아닌지)."""
        storage, kind = self.storage, self.type
        valid = storage.is_valid().to_numpy(zero_copy_only=False)
        shape = (int(valid.sum()), *kind.shape)
        if not shape[0]:
            return np.empty(shape, kind.dtype), valid
        _, ends, content = storage.buffers()
        ends = np.frombuffer(ends, np.int64)[storage.offset : storage.offset + len(storage) + 1]
        content = np.frombuffer(content, np.uint8)[ends[0] : ends[-1]]
        if len(content) != shape[0] * kind.nbytes:
            # 빈 값인 행에도 바이트가 남아 있다.
            rows = ends[:-1][valid] - ends[0]
            content = content[rows[:, None] + np.arange(kind.nbytes)].ravel()
        return content.view(kind.dtype).reshape(shape), valid


class ArrayType(pa.ExtensionType):
    """숫자(그림은 uint8, 소리는 float32)로 된, shape 크기의 배열."""

    def __init__(self, shape, dtype="uint8"):
        self.shape = tuple(shape)
        self.dtype = np.dtype(dtype)
        self.nbytes = math.prod(self.shape) * self.dtype.itemsize
        super().__init__(pa.large_binary(), "gpuprep.array")

    def __str__(self):
        size = "x".join(map(str, self.shape))
        return f"{size} 배열" if self.dtype == np.uint8 else f"{size} {self.dtype} 배열"

    def __eq__(self, other):
        """크기까지 본다. 안 그러면 pyarrow가 2x4x3과 4x2x3 그림을 한 열에 섞어 읽는다."""
        if not isinstance(other, ArrayType):
            return NotImplemented
        return (self.shape, self.dtype) == (other.shape, other.dtype)

    def __hash__(self):
        return hash((self.shape, self.dtype))

    def __reduce__(self):
        return ArrayType, (self.shape, self.dtype.name)

    def __arrow_ext_serialize__(self):
        return json.dumps({"dtype": self.dtype.name, "shape": self.shape}).encode()

    @classmethod
    def __arrow_ext_deserialize__(cls, storage_type, serialized):
        kind = json.loads(serialized)
        return cls(kind["shape"], kind["dtype"])

    def __arrow_ext_class__(self):
        return ArrayValues

    def __arrow_ext_scalar_class__(self):
        return ArrayValue


pa.register_extension_type(ArrayType((1,)))


def from_rows(rows, shape, valid):
    """행마다 칸 하나의 값이 이어진 2차원 NumPy 배열을 복사하지 않고 열로 쓴다."""
    kind = ArrayType(shape, rows.dtype)
    ends = np.arange(len(rows) + 1, dtype=np.int64) * kind.nbytes
    mask = None
    if not valid.all():
        mask = pa.py_buffer(np.packbits(valid, bitorder="little"))
    buffers = [mask, pa.py_buffer(ends), pa.py_buffer(rows)]
    storage = pa.Array.from_buffers(kind.storage_type, len(rows), buffers)
    return pa.ExtensionArray.from_storage(kind, storage)


def from_present(kept, shape, valid):
    """present()의 반대. kept에는 빈 값이 아닌 행의 값만 차례로 이어져 있다."""
    kind = ArrayType(shape, kept.dtype)
    ends = np.concatenate([[0], np.cumsum(valid * np.int64(kind.nbytes))])
    mask = None if valid.all() else pa.py_buffer(np.packbits(valid, bitorder="little"))
    buffers = [mask, pa.py_buffer(ends), pa.py_buffer(np.ascontiguousarray(kept))]
    storage = pa.Array.from_buffers(kind.storage_type, len(valid), buffers)
    return pa.ExtensionArray.from_storage(kind, storage)


def numpy_type(kind):
    """Arrow의 숫자 자료형에 맞는 NumPy 자료형.

    Arrow의 to_pandas_dtype()은 쓰지 않는다. 옛 pyarrow에서는 pandas가 없으면 멈춘다.
    """
    return pa.array([], kind).to_numpy(zero_copy_only=False).dtype.type


def is_array(kind):
    return isinstance(kind, ArrayType)


def holds_many(kind):
    """칸 하나에 값이 여럿 드는 자료형인지. 객체는 이름이 다른 칸을 묶은 것이라 아니다."""
    return is_array(kind) or pa.types.is_list(kind)


def item_type(kind):
    """칸에 든 항목 하나의 자료형. 배열은 첫 축을 따라 나눈 것이 항목이다."""
    if not is_array(kind):
        return kind.value_type
    inside = kind.shape[1:]
    return ArrayType(inside, kind.dtype) if inside else pa.from_numpy_dtype(kind.dtype)
