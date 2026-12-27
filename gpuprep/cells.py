"""값이 여럿 든 칸(목록과 배열)을 열고 닫기.

목록과 배열은 저장하는 모양만 다르다. 열면 둘 다 모든 값을 한 줄로 이은 열과 칸의 경계다. 그래서 값
하나를 다루는 계산은 목록용이나 배열용을 따로 만들지 않고, 열어서 그대로 하고 다시 닫는다.
GPU용은 gpu/cells.py에 있고 규칙이 같으니 함께 고친다.
"""

import math
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from gpuprep.arrays import ArrayType, from_present, is_array, numpy_type

MOST_ITEMS = 2**31 - 1

# float32에 그대로 담기는 자료형. 이런 값만으로 계산한 소수는 float32로 닫는다.
NARROW = {pa.bool_(), pa.int8(), pa.uint8(), pa.int16(), pa.uint16(), pa.float32()}


@dataclass
class Layout:
    """칸의 경계."""

    sizes: np.ndarray  # 칸마다 값의 수. 빈 칸은 0이다.
    valid: np.ndarray
    shape: tuple | None = None  # 모든 칸이 같은 크기의 배열이면 그 크기


@dataclass
class Many:
    """연 열. 이어지는 계산이 또 값마다 하는 것이면 닫지 않고 넘긴다."""

    items: object  # 모든 값을 이은 열. 목록의 목록이면 이것도 Many일 수 있다.
    layout: Layout
    narrow: bool  # 소수면 float32로 닫을지

    @property
    def type(self):
        """닫았을 때의 자료형."""
        return closed_type(self.items.type, self.layout.shape, self.narrow)


def closed_type(kind, shape, narrow):
    if narrow and kind == pa.float64():
        kind = pa.float32()
    return pa.list_(kind) if shape is None else ArrayType(shape, numpy_type(kind))


def opened(values):
    if is_array(values.type):
        kept, valid = values.present()
        shape = values.type.shape
        items = pa.array(kept.ravel())
        return Many(items, Layout(valid * math.prod(shape), valid, shape), items.type in NARROW)
    items, begins, sizes, valid = boundaries(values)
    first = int(begins[0]) if len(begins) else 0
    total = int(sizes.sum())
    ends = np.cumsum(sizes) + first
    if (begins == ends - sizes)[sizes > 0].all():
        items = items.slice(first, total)
    else:
        # 빈 칸의 자리에 값이 남아 있다. 계산하면 없는 값 때문에 멈출 수 있다.
        items = items.take(pa.array(places(begins, sizes)))
    return Many(items, Layout(sizes, valid), items.type in NARROW)


def closed(values):
    """Many면 닫는다. 아니면 그대로다."""
    if not isinstance(values, Many):
        return values
    items, layout = closed(values.items), values.layout
    if values.narrow and items.type == pa.float64():
        items = items.cast(pa.float32(), safe=False)
    if layout.shape is None:
        return built(items, layout.sizes, layout.valid)
    valid = layout.valid
    if items.null_count:
        size = math.prod(layout.shape)
        missing = items.is_null().to_numpy(zero_copy_only=False).reshape(-1, size)
        whole = missing.all(axis=1)
        if missing[~whole].any():
            raise TypeError(
                "배열의 일부만 빈 값이 됩니다. 배열은 칸째로만 비울 수 있으니, 0으로 나눈 나머지나 "
                "when()의 빠진 값에 다른 숫자를 넣어 주세요"
            )
        items = items.filter(pa.array(np.repeat(~whole, size)))
        valid = valid.copy()
        valid[valid] = ~whole
    return from_present(items.to_numpy(zero_copy_only=False), layout.shape, valid)


def count_values(values):
    """열에 든 값의 수. 칸마다 하나면 행의 수다."""
    if is_array(values.type):
        return len(values) * math.prod(values.type.shape)
    if not pa.types.is_list(values.type):
        return len(values)
    return count_values(values.flatten()) if len(values) else 0


def lined_up(values):
    """함께 계산할 값들을 연 것마다 자리가 맞게 늘어놓는다. (값들, Layout, narrow)를 준다.

    칸마다 하나인 열은 그 칸의 값의 수만큼 되풀이하고, 상수는 그대로 둔다. 상수 목록은 배열의 마지막
    축을 따라 되풀이한다. 그림에서 색마다 다른 수를 빼는 식이 그렇다.
    """
    values = [
        opened(value) if isinstance(value, pa.Array) and _holds_many(value) else value
        for value in values
    ]
    many = [value for value in values if isinstance(value, Many)]
    if not many:
        # 상수 목록과, 칸마다 하나인 열뿐이다. 행마다 그 목록이 있는 것과 같다.
        rows = next(len(value) for value in values if not isinstance(value, pa.Scalar))
        return lined_up([repeated(v, rows) if _holds_many(v) else v for v in values])
    layout, kept = _common([value.layout for value in many])
    result = []
    for value in values:
        if isinstance(value, Many):
            items = value.items
            if kept is not None and not np.array_equal(value.layout.valid, kept):
                items = closed(items).filter(pa.array(np.repeat(kept, value.layout.sizes)))
        elif not isinstance(value, pa.Scalar):
            items = _repeated(value, layout.sizes)
        elif _holds_many(value):
            items = _tiled(value, layout)
        else:
            items = value
        result.append(items)
    return result, layout, all(value.narrow for value in many)


def _holds_many(value):
    return is_array(value.type) or pa.types.is_list(value.type)


def _common(layouts):
    """모두에 맞는 Layout과, 칸이 비어 있는 자리가 서로 다르면 모두에 값이 있는 행."""
    first, *others = layouts
    if all(other is first for other in others):
        return first, None
    valid = np.logical_and.reduce([layout.valid for layout in layouts])
    for other in others:
        different = np.flatnonzero(valid & (first.sizes != other.sizes))
        if len(different):
            at = different[0]
            raise TypeError(
                "값끼리 계산하려면 칸마다 든 값의 수가 같아야 합니다. "
                f"{first.sizes[at]:,}개와 {other.sizes[at]:,}개인 행이 있습니다"
            )
    shapes = {layout.shape for layout in layouts}
    if len(shapes - {None}) > 1:
        sizes = "와 ".join("x".join(map(str, shape)) for shape in shapes if shape)
        raise TypeError(f"크기가 다른 배열끼리는 계산할 수 없습니다: {sizes}")
    shape = shapes.pop() if len(shapes) == 1 else None
    return Layout(np.where(valid, first.sizes, 0), valid, shape), valid


def _repeated(values, sizes):
    if values.null_count or not _is_plain(values.type):
        return values.take(pa.array(np.repeat(np.arange(len(sizes)), sizes)))
    return pa.array(np.repeat(values.to_numpy(), sizes))


def _is_plain(kind):
    return pa.types.is_integer(kind) or pa.types.is_floating(kind)


def _tiled(constant, layout):
    count, total = len(constant), int(layout.sizes.sum())
    sizes = layout.sizes[layout.valid] if layout.shape is None else np.array(layout.shape[-1:])
    different = sizes[sizes != count]
    if len(different):
        place = "칸에 든 값은" if layout.shape is None else "배열의 마지막 축은"
        raise TypeError(f"상수 목록에는 {count:,}개가 있는데 {place} {different[0]:,}개입니다")
    items = constant.values
    if items.null_count or not _is_plain(items.type):
        return items.take(pa.array(np.arange(total) % count)) if count else items
    return pa.array(np.tile(items.to_numpy(), total // count)) if count else items


def as_lists(values):
    """배열 열을 내용이 같은 목록 열로."""
    kept, valid = values.present()
    items = pa.array(kept.ravel())
    for count in reversed(values.type.shape[1:]):
        rows = len(items) // count
        items = built(items, np.full(rows, count), np.ones(rows, bool))
    return built(items, valid * np.int64(values.type.shape[0]), valid)


def repeated(scalar, rows):
    # Arrow는 목록을 0번 되풀이하라고 하면 멈춘다.
    return pa.repeat(scalar, rows) if rows else pa.array([], scalar.type)


def boundaries(values):
    """목록 열의 (모든 항목, 행마다 첫 항목의 자리, 항목의 수, 빈 값이 아닌지).

    배열은 첫 축을 따라 나눈 것이 항목이다. 빈 칸의 항목 수는 0이다.
    """
    rows = len(values)
    if is_array(values.type):
        kept, valid = values.present()
        count, *inside = values.type.shape
        items = kept.reshape(-1, *inside)
        whole = np.ones(len(items), bool)
        items = from_present(items, inside, whole) if inside else pa.array(items)
        sizes = valid * np.int64(count)
        return items, np.cumsum(sizes) - sizes, sizes, valid
    if not rows:
        none = np.zeros(0, np.int64)
        return values.values, none, none, np.zeros(0, bool)
    ends = np.frombuffer(values.buffers()[1], np.int32, rows + 1, 4 * values.offset)
    ends = ends.astype(np.int64)
    valid = values.is_valid().to_numpy(zero_copy_only=False)
    return values.values, ends[:-1], np.where(valid, np.diff(ends), 0), valid


def places(begins, sizes):
    """begins에서 시작하는 sizes개씩의 번호를 한 줄로 이은 것."""
    ends = np.cumsum(sizes)
    total = int(ends[-1]) if len(ends) else 0
    return np.repeat(begins - ends + sizes, sizes) + np.arange(total)


def built(items, sizes, valid):
    """항목을 이은 열과 칸마다의 수로 목록 열을 만든다."""
    ends = np.concatenate([[0], np.cumsum(sizes)])
    if ends[-1] > MOST_ITEMS:
        raise pa.ArrowInvalid(
            "목록의 항목이 21억 개를 넘어 한 번에 담을 수 없습니다. read(..., chunk_size=...)를 "
            "줄여 주세요"
        )
    mask = None if valid.all() else pa.py_buffer(np.packbits(valid, bitorder="little").tobytes())
    buffers = [mask, pa.py_buffer(ends.astype(np.int32))]
    return pa.Array.from_buffers(pa.list_(items.type), len(sizes), buffers, children=[items])
