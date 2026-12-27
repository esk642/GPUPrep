"""가짜 GPU의 메모리와 커널 실행기. cupy, rmm, pylibcudf 흉내가 모두 이것 위에 있다.

가짜 VRAM의 주소는 이 프로세스의 진짜 주소다. 그래서 cupy와 pylibcudf가 진짜처럼 주소만으로 메모리를
나눠 쓰고, 커널에 넘기는 구조체 속에 주소를 넣어도 그대로 통한다.
"""

import atexit
import ctypes
import hashlib
import itertools
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
FOLDER = Path(
    os.environ.get("PRETEND_GPU_KERNELS")
    or Path(tempfile.gettempdir(), f"pretend-gpu-{os.getuid()}")
)

# 벽을 할당의 어느 쪽에 바로 붙일지. "back"은 끝을 넘은 것을 한 바이트부터 찾는다. "front"는 앞으로
# 넘은 것을 찾고, 진짜처럼 할당의 시작이 맞춰져 있어서 자료형에 안 맞는 주소로 읽는 것도 찾는다.
WALL = os.environ.get("PRETEND_GPU_WALL", "back")
# 스레드를 도는 순서. 정하지 않으면 커널을 부를 때마다 바꾼다.
ORDERS = ("forward", "backward", "shuffled")
ORDER = os.environ.get("PRETEND_GPU_ORDER")
for name, value, allowed in (("WALL", WALL, ("back", "front")), ("ORDER", ORDER, (None, *ORDERS))):
    if value not in allowed:
        raise ValueError(f"PRETEND_GPU_{name}는 {allowed} 중 하나여야 합니다: {value!r}")

FLAGS = ["-std=c++17", "-shared", "-fPIC", "-Bsymbolic", "-w", "-x", "c++", "-"]
# 곱셈과 덧셈을 합치지 않는 것(-fmad=false)과 정수가 넘치면 돌아가는 것은 진짜와 같게 한다. 뜻이
# 정해져 있지 않은 계산(자료형의 폭만큼 밀기, 정수로 담을 수 없는 소수 바꾸기, 정해진 크기의 배열을
# 넘기, 0으로 나누기)은 진짜와 답이 다를 수 있으므로 그 자리에서 멈춘다.
KERNEL_FLAGS = [
    "-O2",
    "-fno-tree-vectorize",
    "-ffp-contract=off",
    "-fwrapv",
    "-fno-strict-aliasing",
    "-fsanitize=bounds,shift-exponent,float-cast-overflow,integer-divide-by-zero,unreachable,return"
    + (",alignment" if WALL == "front" else ""),
    "-fsanitize-undefined-trap-on-error",
    *(["-DSTARTS_ARE_ALIGNED"] if WALL == "front" else []),
    # 값을 넣지 않은 지역 변수를 읽으면 부를 때마다 다른 값이 아니라 늘 이상한 값이 나오게 한다.
    "-ftrivial-auto-var-init=pattern",
]
SIGNALS = {
    4: "뜻이 정해져 있지 않은 계산을 했습니다(너무 많이 밀기, 정수로 담을 수 없는 소수를 정수로 "
    "바꾸기, 0으로 나누기, 크기가 정해진 배열을 넘기, 자료형에 안 맞는 주소)",
    8: "정수를 0으로 나눴습니다",
}

# 찾은 문제들. framework가 오류를 삼키고 CPU로 넘어가도 테스트가 알 수 있게 남겨 둔다.
PROBLEMS = []


class PretendGpuError(Exception):
    """진짜 GPU라면 조용히 틀리거나 어떻게 될지 모르는 일을 했다."""

    def __init__(self, message):
        super().__init__(message)
        PROBLEMS.append(message)


def build(source, flags):
    """컴파일한 라이브러리의 경로. 같은 코드는 다시 컴파일하지 않는다."""
    name = hashlib.sha256("\0".join([source, *flags, *FLAGS]).encode()).hexdigest()[:32]
    path = FOLDER / f"{name}.so"
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True, mode=0o700)
        # 함께 도는 다른 프로세스가 만들다 만 것을 읽지 않게, 다 만든 뒤에 이름을 바꾼다.
        part = FOLDER / f"{name}.{os.getpid()}.{threading.get_ident()}"
        try:
            done = subprocess.run(
                ["g++", *flags, *FLAGS, "-o", str(part)],
                input=source,
                capture_output=True,
                text=True,
                env=os.environ | {"CCACHE_DISABLE": "1", "LC_ALL": "C"},
            )
        except FileNotFoundError:
            raise RuntimeError("가짜 GPU를 쓰려면 g++가 있어야 합니다.") from None
        if done.returncode:
            raise RuntimeError(done.stderr[:4000])
        os.replace(part, path)
    if path.stat().st_uid != os.getuid():
        raise RuntimeError(f"다른 사용자가 만든 파일이라 쓰지 않습니다: {path}")
    return str(path)


_C = ctypes.CDLL(build((HERE / "memory.cpp").read_text(), ["-O2"]))
_C.device_allocate.restype = ctypes.c_void_p
_C.device_allocate.argtypes = [ctypes.c_size_t, ctypes.c_int]
_C.device_free.argtypes = [ctypes.c_void_p]
_C.device_left.restype = ctypes.c_longlong
_C.device_left.argtypes = [ctypes.c_size_t]
_C.device_near.argtypes = [ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p]
_C.device_broken.restype = ctypes.c_longlong
_C.device_broken.argtypes = [ctypes.c_void_p, ctypes.c_int]
_C.device_run.argtypes = [
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_longlong,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
]


# ------------------------------------------------------------------ 메모리


class Memory:
    """VRAM 한 덩어리. 쓰레기 값으로 채워져 있고, 아무도 쓰지 않으면 사라진다."""

    # 잠근 채로 쓰레기 수집이 돌면 같은 스레드가 다른 것을 해제하러 다시 들어온다.
    _lock = threading.RLock()
    _used = 0
    # 장치 전체의 크기. 다른 프로그램은 없는 것으로 친다.
    TOTAL = int(float(os.environ.get("PRETEND_GPU_VRAM_GB", 8)) * 1024**3)

    def __init__(self, size):
        self.size = size
        self.address = 0  # 0바이트면 진짜처럼 주소가 0이다.
        if not size:
            return
        with Memory._lock:
            if Memory._used + size > Memory.TOTAL:
                raise MemoryError(f"가짜 VRAM이 모자랍니다. {size}바이트가 더 필요합니다.")
            Memory._used += size
        self.address = _C.device_allocate(size, WALL == "front") or 0
        if not self.address:
            raise MemoryError(f"이 컴퓨터의 RAM에서 {size}바이트를 잡지 못했습니다.")

    def __del__(self, free=_C.device_free, lock=_lock):
        if not self.address:
            return
        with lock:
            Memory._used -= self.size
        if free(self.address) == 1:
            # 여기서 낸 오류는 전해지지 않으므로 테스트가 보게 남긴다.
            PROBLEMS.append(
                "할당 밖에 쓴 자국이 있습니다. 해제할 때 알아서 어느 커널인지는 모릅니다."
            )

    @classmethod
    def left(cls):
        return cls.TOTAL - cls._used


def view(address, size, dtype=np.uint8, owner=None):
    """GPU 메모리를 NumPy 배열로 본다. 살아 있는 할당을 벗어나면 오류를 낸다.

    owner를 주면 이 배열과 그 일부를 보는 동안 메모리가 사라지지 않는다.
    """
    dtype = np.dtype(dtype)
    if not size:
        return np.empty(0, dtype)
    left = _C.device_left(address)
    if left < size * dtype.itemsize:
        raise PretendGpuError(
            f"{size * dtype.itemsize}바이트를 읽으려 했지만 {_where(address)} "
            f"남은 것은 {max(left, 0)}바이트입니다."
        )
    memory = (ctypes.c_char * (size * dtype.itemsize)).from_address(address)
    memory.owner = owner
    return np.frombuffer(memory, dtype)


def _where(address):
    size, distance = ctypes.c_longlong(), ctypes.c_longlong()
    state = _C.device_near(address, ctypes.byref(size), ctypes.byref(distance))
    if not state:
        return f"주소 {address:#x}는 할당한 적이 없는 곳입니다."
    kind = "이미 해제한 " if state == 2 else ""
    far = distance.value
    return f"주소가 {kind}{size.value}바이트짜리 할당의 처음에서 {far}바이트 떨어져 있습니다."


# ------------------------------------------------------------------ 커널


class Argument(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_char),
        ("size", ctypes.c_int),
        ("inner", ctypes.c_char),
        ("inner_size", ctypes.c_int),
    ]


class Program:
    """CUDA C++ 코드 하나를 g++로 컴파일한 것."""

    def __init__(self, code):
        names = re.findall(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(', code)
        if code.count("__global__") != len(names):
            raise RuntimeError(
                '커널은 모두 extern "C" __global__ void 이름(...) 모양이어야 합니다.'
            )
        ends = "".join(
            f'extern "C" const Argument* arguments_of_{name}() '
            f"{{ return Launcher<decltype({name})>::arguments; }}\n"
            f'extern "C" void launch_{name}(void** given, long long blocks, int block, int order) '
            f"{{ Launcher<decltype({name})>::run<{name}>(given, blocks, block, order); }}\n"
            for name in names
        )
        source = (HERE / "kernel.h").read_text() + "#line 1\n" + code + "\n#line 1\n" + ends
        self._library = ctypes.CDLL(build(source, KERNEL_FLAGS))
        self.kernels = {name: self._kernel(name) for name in names}

    def _kernel(self, name):
        listed = getattr(self._library, f"arguments_of_{name}")
        listed.restype = ctypes.POINTER(Argument)
        arguments = list(itertools.takewhile(lambda one: one.size, listed()))
        launch = ctypes.cast(getattr(self._library, f"launch_{name}"), ctypes.c_void_p).value
        return Kernel(name, launch, arguments, self._library)


class Kernel:
    turn = itertools.count()

    def __init__(self, name, launch, arguments, library):
        self.name = name
        self.arguments = arguments
        self._launch = launch
        self._library = library

    def run(self, blocks, block, values):
        """values는 인자마다의 바이트. 모든 스레드를 정해진 순서로 하나씩 돈다."""
        order = ORDER or ORDERS[next(self.turn) % 3]
        holders = [ctypes.create_string_buffer(value, len(value)) for value in values]
        pointers = (ctypes.c_void_p * max(len(holders), 1))(*map(ctypes.addressof, holders))
        address, writing = ctypes.c_size_t(), ctypes.c_int()
        signal = _C.device_run(
            self._launch,
            pointers,
            blocks,
            block,
            ORDERS.index(order),
            ctypes.byref(address),
            ctypes.byref(writing),
        )
        if signal:
            places = [
                ctypes.c_int.in_dll(self._library, place).value
                for place in ("blockIdx", "threadIdx")
            ]
            what = SIGNALS.get(signal)
            if what is None:
                verb = "썼습니다" if writing.value else "읽었습니다"
                what = f"할당 밖을 {verb}. {_where(address.value)}"
            raise PretendGpuError(
                f"커널 {self.name}의 {places[0] * block + places[1]}번 스레드가 {what} "
                f"(순서: {order}, 스레드 {blocks * block}개)"
            )
        given = [
            int.from_bytes(value, "little")
            for argument, value in zip(self.arguments, values, strict=True)
            if argument.kind == b"p"
        ]
        broken = _C.device_broken((ctypes.c_size_t * len(given))(*given), len(given))
        if broken >= 0:
            raise PretendGpuError(
                f"커널 {self.name}이 {broken}바이트짜리 할당의 바로 바깥에 썼습니다 (순서: {order})"
            )


def _report():
    if PROBLEMS:
        print("가짜 GPU가 찾은 문제:", *dict.fromkeys(PROBLEMS), sep="\n  ", file=sys.stderr)


atexit.register(_report)
