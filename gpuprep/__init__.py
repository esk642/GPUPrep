"""대용량 데이터를 몇 줄의 파이썬으로 전처리한다."""

from gpuprep import guide
from gpuprep.dataset import Dataset, read
from gpuprep.errors import (
    ExpressionError,
    FileFormatError,
    GpuError,
    GPUPrepError,
    MissingFileError,
    OptionError,
    TruncatedFileWarning,
    UnknownColumnError,
)
from gpuprep.expr import (  # noqa: F401
    array,
    col,
    count,
    object,
    random,
    row_number,
    when,
)

__all__ = [
    "Dataset",
    "ExpressionError",
    "FileFormatError",
    "GPUPrepError",
    "GpuError",
    "MissingFileError",
    "OptionError",
    "TruncatedFileWarning",
    "UnknownColumnError",
    "array",
    "col",
    "count",
    "read",
    "row_number",
    "when",
]


# object, random과 함께 __all__에는 넣지 않는다. `from gpuprep import *`가 파이썬의 것을 가리면 안
# 된다.
def help():
    """파일을 여는 법과 전체 흐름을 보여준다. 연 다음에는 `data.help()`를 쓴다."""
    print(guide.START)
