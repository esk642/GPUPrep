"""사용자에게 보여줄 오류. 무엇이 잘못됐고 어떻게 고치는지까지 적는다."""

import sys
import warnings
from contextlib import contextmanager
from difflib import get_close_matches

import pyarrow as pa


class GPUPrepError(Exception):
    """이 패키지가 내는 모든 오류의 부모."""


class UnknownColumnError(GPUPrepError):
    """없는 열을 가리켰다."""

    # 다른 프로세스로 넘어간 예외는 메시지만으로 다시 만들어진다. 그래서 만드는 법을 따로 둔다.
    @classmethod
    def among(cls, name, available):
        # "\0"으로 시작하는 것은 이 패키지가 잠시 넣어 둔 열이다.
        available = [other for other in available if not other.startswith("\0")]
        close = get_close_matches(name, available, n=1)
        if close:
            hint = f"{close[0]!r}을(를) 찾으셨나요?"
        else:
            hint = f"사용할 수 있는 열: {', '.join(available)}"
        return cls(f"{name!r} 열이 없습니다. {hint}")


class OptionError(GPUPrepError, ValueError):
    """설정을 잘못 적었다."""


class ExpressionError(GPUPrepError):
    """계산식을 잘못 썼거나, 자료형이 맞지 않아 계산할 수 없다."""


class MissingFileError(GPUPrepError, FileNotFoundError):
    """읽을 파일이 없다."""


class FileFormatError(GPUPrepError):
    """지원하지 않는 형식이거나 파일이 손상됐다."""


class GpuError(GPUPrepError):
    """GPU를 쓸 수 없거나 GPU 메모리가 부족하다."""


class TruncatedFileWarning(UserWarning):
    """파일이 레코드 중간에서 끝났다. 온전한 레코드까지는 모두 읽었다."""


def warn(message, category=UserWarning):
    """이 패키지를 부른 사용자의 줄을 가리키는 경고.

    몇 겹 안쪽인지 숫자로 적어 두면 안쪽 구조를 바꿀 때마다 엉뚱한 줄을 가리킨다.
    """
    package = __name__.partition(".")[0]
    frame, level, outermost = sys._getframe(1), 2, 2
    while frame is not None:
        if frame.f_globals.get("__name__", "").partition(".")[0] == package:
            outermost = level + 1
        frame, level = frame.f_back, level + 1
    warnings.warn(message, category, stacklevel=outermost)


@contextmanager
def explain_arrow(action):
    """라이브러리 오류에도 사용자가 무엇을 살펴야 하는지 함께 알린다."""
    try:
        yield
    except pa.ArrowException as error:
        raise GPUPrepError(
            f"{action}에 실패했습니다. 입력 파일과 열의 자료형을 확인하고, "
            f"필요하면 chunk_size를 줄여 주세요. 원래 오류: {error}"
        ) from error
