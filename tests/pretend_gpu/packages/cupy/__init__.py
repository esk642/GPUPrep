"""가짜 cupy. NumPy 배열을 감싸되, 진짜 cupy가 거절하거나 다르게 하는 것은 그대로 한다.

- NumPy 배열과 섞어 쓰면 TypeError다. RAM으로 내리는 길은 get()뿐이다.
- empty()는 쓰레기 값으로 채워져 있다.
- 배열로 고를 때 자리가 배열을 넘으면 진짜는 조용히 앞으로 돌아간다. 여기서는 오류를 낸다. 같은
  자리에 다른 값을 두 번 쓰는 것도 진짜는 어느 것이 남을지 몰라서 오류를 낸다.
- 소수를 더하는 순서는 진짜와 맞출 수 없어 소수의 sum()은 없다.

여기 없는 함수를 쓰면 이름을 알려주는 오류가 난다. CuPy 문서에서 뜻과 결과의 자료형을 확인하고
더한다.
"""

import operator
import os

import numpy as np
from numpy import (  # noqa: F401
    bool_,
    float32,
    float64,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
)
from pretend_device import PretendGpuError, view

if "CUPY_CACHE_IN_MEMORY" not in os.environ:
    # 진짜도 불러올 때 폴더를 만들고, 만들지 못하면 불러오는 것부터 실패한다.
    os.makedirs(
        os.environ.get("CUPY_CACHE_DIR", os.path.expanduser("~/.cupy/kernel_cache")), exist_ok=True
    )

NO_NUMPY = "Implicit conversion to a NumPy array is not allowed. Please use `.get()`."


def __getattr__(name):
    raise AttributeError(
        f"가짜 cupy에는 {name}이 없습니다. CuPy 문서에서 뜻을 확인하고 "
        "tests/pretend_gpu/packages/cupy/__init__.py에 더해 주세요."
    )


def _check_type(kind):
    kind = np.dtype(kind)
    if kind.kind not in "biufc" or kind.itemsize > 16:
        raise TypeError(f"Unsupported dtype {kind}")
    return kind


class ndarray:
    """GPU에 있는 배열. _host는 같은 메모리를 보는 NumPy 배열이고, 이 파일과 가짜 GPU만 쓴다."""

    __array_ufunc__ = None  # NumPy의 연산자가 먼저 나서지 않게 한다.
    __hash__ = None

    def __init__(self, shape, dtype=float, data=None):
        kind = _check_type(dtype)
        size = int(np.prod(shape, dtype=np.int64))
        if size < 0:
            raise ValueError("Negative dimensions are not allowed")
        pointer = data if data is not None else cuda.alloc(size * kind.itemsize)
        self._set(view(pointer.ptr, size, kind, pointer).reshape(shape), pointer)

    def _set(self, host, pointer):
        self._host = host
        # 진짜의 주소. 0바이트짜리는 host의 주소가 뜻이 없다.
        self.data = pointer
        self.dtype, self.shape = host.dtype, host.shape
        self.size, self.nbytes, self.ndim = host.size, host.nbytes, host.ndim

    def _part(self, host):
        """같은 메모리의 일부를 보는 배열."""
        part = object.__new__(ndarray)
        moved = host.ctypes.data - self._host.ctypes.data if host.size else 0
        part._set(host, cuda.MemoryPointer(self.data._owner, self.data.ptr + moved))
        return part

    @property
    def __cuda_array_interface__(self):
        steps = None if self._host.flags.c_contiguous else self._host.strides
        return {
            "shape": self.shape,
            "typestr": self.dtype.str,
            "descr": self.dtype.descr,
            "version": 3,
            "strides": steps,
            "data": (self.data.ptr, False),
        }

    def __array__(self, *_, **__):
        raise TypeError(NO_NUMPY)

    def __repr__(self):
        return f"가짜 cupy {self._host!r}"

    # ---- RAM으로 내리기

    def get(self, *, out=None):
        if out is None:
            return self._host.copy()
        if not isinstance(out, np.ndarray) or out.dtype != self.dtype or out.shape != self.shape:
            raise TypeError("out은 자료형과 모양이 같은 NumPy 배열이어야 합니다.")
        out[...] = self._host
        return out

    def tolist(self):
        return self._host.tolist()

    def item(self):
        return self._host.item()

    def __int__(self):
        return int(self._host)

    def __float__(self):
        return float(self._host)

    def __bool__(self):
        return bool(self._host)

    def __index__(self):
        return operator.index(self._host[()])

    def __len__(self):
        return len(self._host)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    # ---- 모양과 자료형

    def view(self, dtype):
        return self._part(self._host.view(_check_type(dtype)))

    def reshape(self, *shape):
        host = self._host.reshape(*shape)
        return self._part(host) if np.shares_memory(host, self._host) else _upload(host)

    def ravel(self):
        return self.reshape(-1)

    def astype(self, dtype, copy=True):
        if not copy and self.dtype == dtype:
            return self
        with np.errstate(all="ignore"):
            return _upload(self._host.astype(_check_type(dtype)))

    def copy(self):
        return _upload(self._host)

    # ---- 고르고 넣기

    def __getitem__(self, key):
        key, picks = _host_key(key, self._host)
        found = self._host[key]
        return _upload(found) if picks else self._part(np.asarray(found))

    def __setitem__(self, key, value):
        key, picks = _host_key(key, self._host)
        if isinstance(value, ndarray):
            value = value._host
            if picks and value.ndim and not isinstance(key, tuple) and key.dtype != bool:
                written = np.empty_like(self._host[key])
                written[...] = value
                before = self._host.copy()
                before[key] = written
                if not np.array_equal(before[key], written, equal_nan=written.dtype.kind == "f"):
                    raise PretendGpuError(
                        "cupy 배열의 같은 자리에 다른 값을 두 번 썼습니다. 무엇이 남을지 모릅니다."
                    )
        elif not np.isscalar(value):
            raise ValueError("non-scalar numpy.ndarray cannot be used for fill")
        self._host[key] = value

    def fill(self, value):
        self[...] = value

    # ---- 모으기

    def _exact(self):
        if self.dtype.kind not in "biu":
            raise NotImplementedError("소수를 모으는 순서는 진짜와 맞출 수 없습니다.")
        return self._host

    def sum(self):
        return _upload(np.asarray(self._exact().sum()))

    def min(self):
        return _upload(np.asarray(self._exact().min()))

    def max(self):
        return _upload(np.asarray(self._exact().max()))

    def any(self):
        return _upload(np.asarray(self._host.any()))

    def all(self):
        return _upload(np.asarray(self._host.all()))


def _host_key(key, target):
    """NumPy가 쓸 자리와, 배열로 골라서 결과가 새 배열인지."""
    parts = key if isinstance(key, tuple) else (key,)
    picks, given = False, []
    for part in parts:
        if isinstance(part, ndarray):
            if part.dtype.kind not in "iub":
                raise IndexError("arrays used as indices must be of integer or boolean type")
            picks = picks or part.ndim > 0
            part = part._host if part.ndim else part._host[()]
        elif not (part is None or part is Ellipsis or isinstance(part, slice)):
            if not isinstance(part, (int, np.integer)) or isinstance(part, bool):
                raise IndexError(
                    f"cupy 배열은 {type(part)}으로 고를 수 없습니다. cp.asarray로 바꿔 주세요."
                )
        given.append(part)
    key = tuple(given) if isinstance(key, tuple) else given[0]
    if picks:
        try:
            target[key]
        except IndexError as error:
            raise PretendGpuError(
                f"cupy 배열의 밖을 골랐습니다({error}). 진짜는 오류 없이 앞으로 돌아갑니다."
            ) from None
    return key, picks


def _upload(host):
    host = np.asarray(host)
    made = ndarray(host.shape, host.dtype)
    made._host[...] = host
    return made


def _operand(value):
    if isinstance(value, ndarray):
        return value._host
    if isinstance(value, (bool, int, float, np.generic)):
        return value
    raise TypeError(f"Unsupported type {type(value)}")


def _operators():
    names = "add sub mul truediv floordiv mod and_ or_ xor lshift rshift eq ne lt le gt ge".split()
    for name in names:
        compute = getattr(operator, name)

        def forward(self, other, compute=compute):
            with np.errstate(all="ignore"):
                return _upload(compute(self._host, _operand(other)))

        def backward(self, other, compute=compute):
            with np.errstate(all="ignore"):
                return _upload(compute(_operand(other), self._host))

        def in_place(self, other, compute=compute):
            with np.errstate(all="ignore"):
                result = compute(self._host, _operand(other))
            np.copyto(self._host, result, casting="same_kind")
            return self

        name = name.strip("_")
        setattr(ndarray, f"__{name}__", forward)
        if name not in ("eq", "ne", "lt", "le", "gt", "ge"):
            setattr(ndarray, f"__r{name}__", backward)
            setattr(ndarray, f"__i{name}__", in_place)
    for name in ("invert", "neg", "abs"):
        compute = getattr(operator, name)

        def alone(self, compute=compute):
            return _upload(compute(self._host))

        setattr(ndarray, f"__{name}__", alone)


_operators()

# ------------------------------------------------------------------ 만들기


def empty(shape, dtype=float):
    return ndarray(shape, dtype)


def zeros(shape, dtype=float):
    return full(shape, 0, dtype)


def full(shape, fill_value, dtype=None):
    made = ndarray(shape, np.asarray(fill_value).dtype if dtype is None else dtype)
    made._host[...] = _operand(fill_value)
    return made


def empty_like(prototype, dtype=None):
    return ndarray(prototype.shape, dtype or prototype.dtype)


def arange(start, stop=None, step=1, dtype=None):
    return _upload(
        np.arange(start, stop, step, dtype) if stop is not None else np.arange(start, dtype=dtype)
    )


def asarray(a, dtype=None):
    if hasattr(a, "__cuda_array_interface__") and not isinstance(a, ndarray):
        shown = a.__cuda_array_interface__
        if shown.get("strides"):
            raise NotImplementedError("띄엄띄엄 놓인 GPU 배열은 흉내 내지 않습니다.")
        a = ndarray(shown["shape"], shown["typestr"], cuda.MemoryPointer(a, shown["data"][0]))
    if isinstance(a, ndarray):
        return a.astype(dtype or a.dtype, copy=False)
    if isinstance(a, (list, tuple)) and any(isinstance(one, ndarray) for one in a):
        raise NotImplementedError("cupy 배열의 목록은 흉내 내지 않습니다.")
    host = np.asarray(a)
    _check_type(host.dtype)
    return _upload(host if dtype is None else host.astype(_check_type(dtype)))


def array(obj, dtype=None):
    made = asarray(obj, dtype)
    return made.copy() if made is obj or hasattr(obj, "__cuda_array_interface__") else made


# ------------------------------------------------------------------ 계산


def _hosts(*arrays):
    for one in arrays:
        if not isinstance(one, ndarray):
            raise TypeError(f"Only cupy arrays can be used, not {type(one)}")
    return [one._host for one in arrays]


def concatenate(tup):
    return _upload(np.concatenate(_hosts(*tup)))


def sort(a):
    return _upload(np.sort(*_hosts(a)))


def argsort(a, kind=None):
    if kind not in (None, "stable"):
        raise ValueError("kind은 None이나 'stable'이어야 합니다.")
    return _upload(np.argsort(*_hosts(a), kind="stable"))


def cumsum(a, dtype=None):
    a._exact()
    return _upload(np.cumsum(*_hosts(a), dtype=dtype))


def diff(a):
    return _upload(np.diff(*_hosts(a)))


def flatnonzero(a):
    return _upload(np.flatnonzero(*_hosts(a)))


from cupy import cuda  # noqa: E402
from cupy.cuda import RawModule  # noqa: E402, F401
