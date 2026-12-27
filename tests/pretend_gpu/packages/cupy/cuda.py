"""가짜 cupy.cuda. 커널에 넘기는 값의 수와 자료형이 선언과 맞는지 여기서 본다.

진짜는 넘긴 값의 바이트를 그대로 옮길 뿐이라, int를 받는 자리에 64비트를 넘기거나 순서를 바꿔도 오류
없이 틀린 답을 낸다.
"""

import os

import numpy as np
from pretend_device import Memory, PretendGpuError, Program, view

import cupy

MOST_IN_BLOCK = 1024  # CUDA의 한계.


class CUDARuntimeError(RuntimeError):
    pass


class CompileException(Exception):
    pass


# ------------------------------------------------------------------ 장치와 메모리


class Device:
    _process = None  # GPU를 켠 프로세스. fork로 만든 프로세스는 이어서 쓸 수 없다.

    def __init__(self, device=0):
        if device != 0:
            raise CUDARuntimeError("cudaErrorInvalidDevice: invalid device ordinal")
        self.id = device

    def use(self):
        Device._process = Device._process or os.getpid()
        if Device._process != os.getpid():
            raise CUDARuntimeError("cudaErrorInitializationError: initialization error")

    @property
    def mem_info(self):
        return Memory.left(), Memory.TOTAL


class MemoryPointer:
    def __init__(self, owner, address):
        self._owner = owner
        self.ptr = address

    def memset(self, value, size):
        view(self.ptr, size)[:] = value


def _straight(size):
    memory = Memory(size)
    return MemoryPointer(memory, memory.address)


_allocator = _straight


def alloc(size):
    Device().use()
    return _allocator(size)


def get_allocator():
    return _allocator


def set_allocator(allocator=None):
    global _allocator
    _allocator = allocator or _straight


class PinnedMemoryPool:
    def malloc(self, size):
        return np.full(size, 0xA5, np.uint8)

    def free_all_blocks(self):
        pass


# ------------------------------------------------------------------ 커널


class RawModule:
    def __init__(self, code=None, *, options=()):
        if list(options) != ["-fmad=false"]:
            raise PretendGpuError(
                f"가짜 GPU는 곱셈과 덧셈을 합치지 않는 설정(-fmad=false)만 흉내 냅니다: {options}"
            )
        try:
            self._program = Program(code)
        except RuntimeError as error:
            raise CompileException(str(error)) from error

    def get_function(self, name):
        if name not in self._program.kernels:
            raise CUDARuntimeError("CUDA_ERROR_NOT_FOUND: named symbol not found")
        return Function(self._program.kernels[name])


class Function:
    def __init__(self, kernel):
        self._kernel = kernel

    def __call__(self, global_size, block_size, args):
        blocks, block = (_only(size) for size in (global_size, block_size))
        if not 0 < block <= MOST_IN_BLOCK or blocks < 1:
            raise CUDARuntimeError("CUDA_ERROR_INVALID_VALUE: invalid argument")
        name, wanted = self._kernel.name, self._kernel.arguments
        if len(args) != len(wanted):
            raise PretendGpuError(
                f"커널 {name}은 값 {len(wanted)}개를 받는데 {len(args)}개를 넘겼습니다."
            )
        values = []
        for place, (argument, value) in enumerate(zip(wanted, args, strict=True)):
            sent, problem = _as_bytes(argument, value)
            if problem:
                raise PretendGpuError(f"커널 {name}의 {place}번째 값이 선언과 다릅니다: {problem}")
            values.append(sent)
        self._kernel.run(blocks, block, values)


def _only(size):
    size = size if isinstance(size, tuple) else (size,)
    if len(size) != 1:
        raise NotImplementedError("가짜 GPU는 한 방향으로만 늘어놓은 스레드를 흉내 냅니다.")
    return int(size[0])


def _fits(array, size):
    """포인터가 가리키는 것의 크기와 맞는지. 작은 값들을 8바이트씩 묶어 지우는 커널이 있어서, 배열의
    자료형이 더 작은 것은 받는다. 실수로 그랬다면 커널이 배열의 끝을 넘어 걸린다."""
    return array.dtype.itemsize <= size and array.nbytes % size == 0


def _as_bytes(argument, value):
    """커널에 넘길 바이트와, 선언과 다르면 무엇이 다른지."""
    kind, size = argument.kind.decode(), argument.size
    inner, inner_size = argument.inner.decode(), argument.inner_size
    if isinstance(value, cupy.ndarray):
        problem = None
        if kind != "p":
            problem = "포인터가 아닌데 배열을 넘겼습니다"
        elif not value._host.flags.c_contiguous:
            problem = "띄엄띄엄 놓인 배열입니다. 커널은 이어져 있다고 보고 읽습니다"
        elif inner == "s" and value.nbytes % inner_size:
            # 구조체 안이 어떤 모양인지는 알 수 없다. 크기만 본다.
            problem = (
                f"{inner_size}바이트짜리 구조체에 {value.nbytes}바이트의 {value.dtype}를 넘겼습니다"
            )
        elif inner not in "sv" and inner_size != 1 and not _fits(value, inner_size):
            problem = f"{inner_size}바이트짜리를 가리키는데 {value.dtype} 배열을 넘겼습니다"
        return np.uint64(value.data.ptr).tobytes(), problem
    # 파이썬의 수는 cupy가 64비트로 바꾼다.
    for python, numpy in ((bool, np.bool_), (int, np.int64), (float, np.float64)):
        if type(value) is python:
            value = numpy(value)
    if not isinstance(value, np.generic):
        return b"", f"cupy가 넘길 수 없는 값입니다 {type(value)}"
    given = {"b": "i", "i": "i", "u": "i", "f": "f", "V": "s"}.get(value.dtype.kind)
    if kind == "p":
        problem = None if given == "i" and value == 0 and value.itemsize == 8 else "주소가 아닙니다"
    else:
        problem = (
            None
            if (given, value.itemsize) == (kind, size)
            else (
                f"{ {'i': '정수', 'f': '소수'}.get(kind, '구조체') } {size}바이트를 받는데 "
                f"{value.dtype}({value.itemsize}바이트)를 넘겼습니다"
            )
        )
    return value.tobytes(), problem
