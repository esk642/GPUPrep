"""CPU와 GPU 중 어디서 처리할지 고르고, 둘을 같은 모양으로 쓰게 한다."""

import ctypes
import importlib.util
import multiprocessing
import os
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

from gpuprep.conveyor import Clock, undisturbed
from gpuprep.errors import GpuError, OptionError, warn
from gpuprep.formats import find_writer
from gpuprep.formats.reading import Reading
from gpuprep.gpu.types import missing_types
from gpuprep.ram import Ram

INSTALL_HINT = "GPU용 패키지를 설치해 주세요: uv sync --extra gpu (Linux나 WSL2, 파이썬 3.12 이상)"


# GPU를 켜는 데 1초 가까이 들어서 이보다 적은 양은 CPU가 먼저 끝난다. 켜진 뒤에는 훨씬 작은
# 파일부터 GPU가 빠르다.
WORTH_WAKING = 256 * 1024 * 1024
WORTH_USING = 32 * 1024 * 1024


class CpuEngine:
    device = "CPU"
    vram = None
    # CPU의 해석은 하나를 여러 스레드가 나눠 하고 있어서, 함께 해석하는 청크를 늘리지 않는다.
    workers = 1

    def __init__(self, reader, columns, steps, ram=None):
        ram = ram or Ram()
        self.reading, self.decoding = Reading(ram.chunk_size), Clock()
        self._source = reader.open(columns, "cpu", self.reading)
        self.chunks = self._source.chunks
        self.steps = steps

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._source.close()
        self.reading.close()

    def gpu_busy(self):
        return None

    def decoded(self, chunks):
        """청크마다 (청크, 그 행들). 행들은 (표, 청크의 끝까지인지)를 차례로 준다."""
        for chunk in chunks:
            yield chunk, self._decode(chunk)
            del chunk

    def _decode(self, chunk):
        yield self._source.decode(chunk, 0, chunk.pieces), True

    def open_writer(self, path, schema, final_path, ends=()):
        return find_writer(final_path)(path, schema, ends)

    def give_arrow(self):
        """결과를 파일로 저장하지 않을 때 부른다. GPU에 있는 결과는 RAM으로 내려야 한다."""


class Usage:
    """device를 정하지 않았을 때, 처리할 양을 보고 GPU를 쓸 만한지 정한다.

    작은 파일을 여러 번 처리하는 사람도 있다. 지금까지 CPU로 처리한 양을 더해 두었다가, 그것까지
    합쳐 GPU를 켤 만해지면 켠다. 앞으로 얼마나 더 할지 몰라도 크게 손해 보지 않는다.
    """

    def __init__(self):
        self.awake = False
        self._done_on_cpu = 0

    def is_worth(self, size):
        if self.awake:
            return size >= WORTH_USING
        self._done_on_cpu += size
        return self._done_on_cpu >= WORTH_WAKING


USAGE = Usage()


def open_engine(wanted, reader, columns, steps, ram, vram=None, size=None):
    """size는 읽을 양 전체. join()으로 붙일 표까지 합친 것이다."""
    # 그림은 풀면 훨씬 커져서, 파일의 크기만 보면 GPU가 빠른 일도 CPU에 맡기게 된다. 3은 224x224로
    # 맞춘 사진 몇 천 장에서 GPU를 켜는 시간까지 합쳐 둘이 비슷해지는 곳에 맞춘 값이다.
    added = sum(step.added_bytes() for step in steps)
    work = (size or reader.size) + added * getattr(reader, "rows", 0) // 3
    if wanted == "auto" and vram is None and any(step.is_faster_on_cpu() for step in steps):
        wanted = "cpu"
    device = _pick(wanted, reader, columns, ram, vram, work)
    ram.use(device)
    if device == "cpu":
        return CpuEngine(reader, columns, steps, ram)
    # GPU용 패키지는 선택 설치라서 GPU를 쓸 때만 불러온다.
    from gpuprep.gpu.engine import GpuEngine

    return GpuEngine(reader, columns, steps, ram, vram)


def _pick(wanted, reader, columns, ram, vram, size):
    """이 일을 "cpu"와 "gpu" 중 어디서 할지. GPU를 켜지 않고 알 수 있는 것부터 본다."""
    if wanted in ("auto", "gpu"):
        missing = missing_types(reader.schema, columns)
        if missing:
            if wanted == "gpu":
                warn(
                    f"GPU에서 다룰 수 없는 열이 있어 CPU로 처리합니다: {missing}. "
                    "필요 없는 열이면 select()로 빼 주세요."
                )
            return "cpu"
    # vram을 정한 사람은 GPU를 쓰려는 것이다.
    if wanted == "auto" and vram is None:
        if not (ram.is_enough_for("gpu") and USAGE.is_worth(size)):
            return "cpu"
    device = choose_device(wanted)
    if device == "cpu":
        return "cpu"
    from gpuprep.gpu.memory import free_bytes, has_room

    if wanted == "auto" and not has_room():
        warn(
            f"비어 있는 GPU 메모리가 {free_bytes() >> 20}MB뿐이라 CPU로 처리합니다. "
            "GPU를 쓰는 다른 프로그램을 닫으면 GPU로 처리합니다."
        )
        return "cpu"
    USAGE.awake = True
    return "gpu"


def parse_size(size, name="vram"):
    """ "4GB", "512MB"나 바이트 수를 바이트로 바꾼다."""
    units = {"MB": 1024**2, "GB": 1024**3}
    if isinstance(size, str):
        number, unit = size.strip()[:-2], size.strip()[-2:].upper()
        try:
            size = int(float(number) * units[unit])
        except (KeyError, ValueError, OverflowError):
            size = 0
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        raise OptionError(f'{name}은(는) "4GB"나 "512MB"처럼 적거나 바이트 수로 적어 주세요.')
    return size


def choose_device(wanted):
    """ "auto"는 GPU를 쓸 수 있으면 GPU, 아니면 CPU. "gpu"는 쓸 수 없으면 오류를 낸다."""
    if wanted not in ("auto", "cpu", "gpu"):
        raise OptionError(f'device는 "auto", "cpu", "gpu" 중 하나여야 합니다: {wanted!r}')
    if wanted == "cpu":
        return "cpu"

    # 설치하지 않았으면 켤 이유가 없다.
    if importlib.util.find_spec("pylibcudf"):
        # daemon으로 두면, 켜는 도중에 프로그램이 끝날 때 드라이버가 정리된 메모리를 건드려 죽는다.
        with undisturbed():
            threading.Thread(target=_wake, name="gpuprep-wake").start()
    try:
        with _kernel_cache():
            import cupy
            import pylibcudf  # noqa: F401
    except ImportError as error:
        # 설치하지 않은 것은 CPU로 쓰겠다는 뜻이므로 auto에서는 알리지 않는다.
        if wanted == "auto":
            return "cpu"
        raise GpuError(f"{error.name}이(가) 없어 GPU를 쓸 수 없습니다. {INSTALL_HINT}") from error
    except Exception as error:
        # 함께 설치되는 CUDA 라이브러리를 찾지 못하면 ImportError가 아닌 오류가 난다. 설치가 덜
        # 됐거나, uv run --with처럼 가상환경을 겹쳐 쓸 때 생긴다.
        reason = str(error).partition("\n")[0]
        problem = f"GPU용 패키지를 불러올 수 없습니다 ({reason}). {INSTALL_HINT}"
        if wanted == "gpu":
            raise GpuError(problem) from error
        warn(f"{problem} 이번에는 CPU로 처리합니다.")
        return "cpu"

    try:
        # 장치 수만 세면 드라이버가 맞지 않는 경우를 놓친다. 실제로 메모리를 잡아 본다.
        cupy.cuda.Device(0).use()
        cupy.cuda.alloc(1)
    except Exception as error:
        advice = "그래픽 드라이버를 확인해 주세요."
        if multiprocessing.parent_process() and "InitializationError" in str(error):
            advice = (
                "GPU를 이미 쓴 프로그램이 fork로 만든 프로세스에서는 GPU를 켤 수 없습니다. "
                'multiprocessing.get_context("spawn")으로 만들어 주세요.'
            )
        problem = f"NVIDIA GPU를 쓸 수 없습니다 ({error}). {advice}"
        if wanted == "gpu":
            raise GpuError(problem) from error
        warn(f"{problem} CPU로 처리합니다.")
        return "cpu"
    return "gpu"


@contextmanager
def _kernel_cache():
    """CuPy가 컴파일한 GPU 코드를 남겨 둘 폴더에 쓸 수 없으면, 남기지 않고 쓰게 한다.

    CuPy는 그 폴더를 만들지 못하면 불러오는 것부터 실패한다. 공용 서버나 컨테이너에서 생긴다.
    """
    if "cupy" in sys.modules or "CUPY_CACHE_IN_MEMORY" in os.environ:
        yield
        return
    chosen = os.environ.get("CUPY_CACHE_DIR")
    folder = Path(chosen or Path("~/.cupy/kernel_cache").expanduser())
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError:
        pass
    else:
        yield
        return
    warn(
        f"컴파일한 GPU 코드를 {folder}에 저장할 수 없어 실행할 때마다 다시 준비합니다. "
        "환경 변수 CUPY_CACHE_DIR에 쓸 수 있는 폴더를 적으면 다음부터 빨라집니다."
    )
    os.environ["CUPY_CACHE_IN_MEMORY"] = "1"
    # 불러올 때 폴더가 있는지만 본다. 여기에는 아무것도 쓰지 않고 읽지도 않는다.
    os.environ["CUPY_CACHE_DIR"] = tempfile.gettempdir()
    try:
        yield
    finally:
        if chosen is None:
            del os.environ["CUPY_CACHE_DIR"]
        else:
            os.environ["CUPY_CACHE_DIR"] = chosen


def _wake():
    """패키지를 불러오는 동안 GPU를 미리 켠다. 둘 다 0.15초쯤 걸리는데 서로 상관이 없다.

    여기서는 문제가 생겨도 알리지 않는다. choose_device가 곧 메모리를 잡아 보며 확인한다.
    """
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return
    device, context = ctypes.c_int(), ctypes.c_void_p()
    if not cuda.cuInit(0) and not cuda.cuDeviceGet(ctypes.byref(device), 0):
        cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), device)
