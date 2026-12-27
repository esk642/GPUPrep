"""두 가지 일이나 식이 같은지 견줄 수 있게, 그 안에 든 것을 끝까지 풀어 적는다.

이어 할 때 전과 같은 일인지, 여러 식에 든 같은 계산을 한 번만 해도 되는지를 이것으로 안다.
"""

import hashlib

import numpy as np
import pyarrow as pa

from gpuprep.patterns import Pattern


def digest(value, known=None):
    """내용이 같으면 같은 글자. 프로그램을 다시 켜도 같다. 적을 줄 모르는 것이 있으면 TypeError."""
    text = repr(describe(value, {} if known is None else known)).encode("utf-8", "surrogatepass")
    return hashlib.blake2b(text, digest_size=16).hexdigest()


def describe(value, known):
    """단계나 식에 항목이 늘어도 저절로 들어간다.

    known에는 이미 적은 것을 둔다. 같은 표를 여러 단계가 붙이면 그 표도, 그 안에 붙인 표도 여러 번
    나온다. 그때마다 끝까지 적으면 한 겹마다 두 배로 길어진다.
    """
    if value is None or isinstance(value, bool | int | float | str | bytes):
        return type(value).__name__, repr(value)
    if hasattr(value, "_described"):
        if id(value) not in known:
            known[id(value)] = digest(value._described(), known)
        return type(value).__qualname__, known[id(value)]
    if isinstance(value, Pattern):
        return "pattern", value.source
    if isinstance(value, pa.Scalar):
        return "scalar", str(value.type), shown(value)
    if isinstance(value, pa.Array):
        return "values", str(value.type), list(map(shown, value))
    if isinstance(value, pa.DataType | pa.Schema):
        return "type", str(value)
    if isinstance(value, np.ndarray):
        return "array", str(value.dtype), value.shape, value.tobytes()
    if isinstance(value, np.generic):
        return "number", str(value.dtype), repr(value.item())
    if isinstance(value, slice):
        return "slice", repr(value)
    if isinstance(value, dict):
        return "dict", [(describe(k, known), describe(v, known)) for k, v in value.items()]
    if isinstance(value, list | tuple):
        return "list", [describe(item, known) for item in value]
    if isinstance(value, set | frozenset):
        return "set", sorted(repr(describe(item, known)) for item in value)
    if type(value).__module__.startswith("gpuprep.") and hasattr(value, "__dict__"):
        return type(value).__qualname__, describe(vars(value), known)
    raise TypeError(f"{type(value)}을(를) 견줄 수 있게 적는 방법을 모릅니다")


def shown(scalar):
    """상수를 파이썬에서 쓰는 모양으로. 파이썬의 datetime은 나노초를 담지 못한다."""
    try:
        return repr(scalar.as_py())
    except ValueError:
        return f"{scalar.value}ns"
