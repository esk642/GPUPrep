"""GPU가 없는 컴퓨터에서 GPU용 코드를 한 줄도 바꾸지 않고 돌려 보는 가짜 GPU.

    PRETEND_GPU=1 uv run pytest
    PRETEND_GPU=1 uv run python tests/random_work.py 0 1000

켜면 packages/에 있는 가짜 cupy, rmm, pylibcudf가 진짜보다 먼저 잡힌다. 켜지 않으면 아무 영향이
없다. g++가 있어야 한다. 진짜 GPU와 드라이버는 건드리지 않는다.

흉내 내는 것
- CUDA 커널: 코드를 그대로 g++로 컴파일해 스레드를 하나씩 돈다. 도는 순서를 부를 때마다 바꿔서
  (앞에서, 뒤에서, 섞어서) 순서에 기대는 커널을 찾는다.
- 메모리: 할당한 곳의 끝을 한 칸이라도 넘거나 해제한 곳을 읽고 쓰면 어느 커널인지 알려준다. 새로
  잡은 메모리는 쓰레기 값으로 차 있다. 풀의 상한을 넘으면 진짜처럼 실패한다.
- 인자: 커널에 넘긴 값의 수나 자료형이 선언과 다르면 오류다. 진짜 GPU는 조용히 틀린다.
- CuPy: NumPy와 섞어 쓰면 TypeError다. RAM으로는 .get()과 .tolist()로만 내려온다.
- libcudf: 헤더와 .pyx에서 확인한 뜻대로. 순서가 약속되지 않은 결과는 일부러 섞고, 진짜가 조용히
  틀리는 모양의 열을 넘기면 오류를 낸다. 자세한 것은 packages/pylibcudf/__init__.py에 있다.

흉내 내지 못하는 것
- 속도. 여기서 잰 시간은 아무 뜻이 없다.
- 스레드가 정말로 동시에 돌 때만 생기는 문제. 한 스레드가 끝까지 돈 뒤에 다음 스레드가 돌기 때문에,
  두 스레드가 같은 자리에 잠금 없이 더하는 버그는 찾지 못한다.
- 드라이버, VRAM의 조각난 빈자리, libcudf가 임시로 쓰는 VRAM의 정확한 양, 커널의 스택 크기.
- g++와 CUDA 컴파일러의 차이. 진짜에서만 나는 컴파일 오류가 있을 수 있다.
- libcudf의 버그 중 여기에 따로 흉내 내지 않은 것.
그래서 여기서 통과해도 진짜 GPU에서 한 번은 돌려 봐야 한다.

환경 변수
- PRETEND_GPU_WALL=front: 할당한 곳의 앞으로 넘는 것과 자료형에 안 맞는 주소를 찾는다. 평소에는 뒤로
  넘는 것을 찾는다. 둘을 한 번에 볼 수는 없다.
- PRETEND_GPU_ORDER=forward, backward, shuffled: 스레드의 순서를 하나로 고정한다.
- PRETEND_GPU_SEED: 순서가 약속되지 않은 결과를 섞는 난수의 씨앗. 기본은 0이다.
- PRETEND_GPU_VRAM_GB: 장치의 크기. 기본은 8이다.
- PRETEND_GPU_KERNELS: 컴파일한 커널을 두는 폴더. 기본은 임시 폴더다.

새 함수를 쓰게 되면 "가짜 pylibcudf에는 ...이(가) 없습니다"로 멈춘다. libcudf의 헤더
(site-packages/libcudf/include/cudf)와 pylibcudf의 .pyx에서 인자, 자료형, 빈 값, 순서를 확인해
packages에 넣고, pylibcudf/__init__.py의 이름 목록에 더한다. 확실하지 않은 입력은 받지 말고
NotImplementedError로 거절한다. 가짜가 너그러우면 틀린 코드가 통과한다.
"""

import ctypes
import os
import shutil
import sys
from pathlib import Path

PACKAGES = Path(__file__).parent / "packages"
# 가짜 GPU가 찾은 문제들. framework가 오류를 삼키고 CPU로 넘어가 답이 맞더라도 남는다.
PROBLEMS = []
ON = os.environ.get("PRETEND_GPU", "0") not in ("", "0")

DRIVER = """
extern "C" int cuInit(unsigned) { return 0; }
extern "C" int cuDeviceGet(int* device, int) { *device = 0; return 0; }
extern "C" int cuDevicePrimaryCtxRetain(void** context, int) { *context = nullptr; return 0; }
"""


def _put_first(name, folder):
    """테스트가 새로 띄우는 프로세스도 같은 것을 쓰게 한다."""
    before = os.environ.get(name)
    os.environ[name] = str(folder) + (os.pathsep + before if before else "")


if ON:
    sys.path.insert(0, str(PACKAGES))
    _put_first("PYTHONPATH", PACKAGES)
    import pretend_device

    PROBLEMS = pretend_device.PROBLEMS
    # engine.py가 미리 켜 보는 드라이버. 먼저 불러 두면 같은 이름을 찾을 때 이것이 잡힌다.
    built = pretend_device.build(DRIVER, ["-Wl,-soname,libcuda.so.1"])
    folder = Path(f"{built}.driver")
    folder.mkdir(exist_ok=True)
    part = folder / f"{os.getpid()}"
    shutil.copy(built, part)
    os.replace(part, folder / "libcuda.so.1")
    _put_first("LD_LIBRARY_PATH", folder)
    ctypes.CDLL(str(folder / "libcuda.so.1"))
