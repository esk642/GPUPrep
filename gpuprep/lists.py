"""목록과 배열의 칸 하나를 통째로 보는 계산. 배열은 첫 축을 따라 나눈 것이 항목이다.

값마다 하는 계산은 evaluate.py가 칸을 열어서 한다. GPU용은 gpu/lists.py에 있고 규칙이 같으니 함께
고친다.
"""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numba import njit

from gpuprep import arrays
from gpuprep.arrays import is_array
from gpuprep.cells import boundaries, built, opened, places


def length(values):
    _, _, sizes, valid = boundaries(values)
    return pa.array(sizes, mask=~valid)


def item(values, at):
    """at번째 항목. 음수는 뒤에서부터 센다. 그만큼 길지 않으면 빈 값이다."""
    items, begins, sizes, valid = boundaries(values)
    found = valid & (at < sizes if at >= 0 else -at <= sizes)
    chosen = begins + (at if at >= 0 else sizes + at)
    return items.take(pa.array(chosen, mask=~found))


def part(values, start, stop):
    """파이썬의 values[start:stop]."""
    items, begins, sizes, valid = boundaries(values)
    if is_array(values.type):
        kept, _ = values.present()
        kept = kept[:, start:stop]
        return arrays.from_present(kept, kept.shape[1:], valid)
    first = _edge(0 if start is None else start, sizes)
    kept = np.maximum((sizes if stop is None else _edge(stop, sizes)) - first, 0)
    return built(items.take(pa.array(places(begins + first, kept))), kept, valid)


def _edge(at, sizes):
    return np.minimum(at, sizes) if at >= 0 else np.maximum(sizes + at, 0)


def padded(values, count, fill):
    """칸마다 항목이 count개인 배열로. 모자란 자리는 fill로 채우고 넘치는 뒤쪽은 버린다."""
    items, begins, sizes, valid = boundaries(values)
    begins, sizes = begins[valid], np.minimum(sizes[valid], count)
    chosen = places(begins, sizes)
    if is_array(items.type):
        inside, dtype = items.type.shape, items.type.dtype
    else:
        inside, dtype = (), arrays.numpy_type(items.type)
    if items.null_count:
        missing = items.is_null().to_numpy(zero_copy_only=False)[chosen].any()
        if missing and (inside or dtype not in (np.float32, np.float64)):
            raise TypeError(MISSING_ITEMS)
    # 정수에 빈 값이 있으면 Arrow가 소수로 바꿔 준다. 쓰지 않는 자리에만 있으니 되돌려도 된다.
    if not inside and items.null_count and dtype not in (np.float32, np.float64):
        items = pc.fill_null(items, 0)
    found = np.full((len(sizes) * count, *inside), fill, dtype)
    found[places(np.arange(len(sizes)) * count, sizes)] = items.to_numpy(zero_copy_only=False)[
        chosen
    ]
    return arrays.from_present(found, (count, *inside), valid)


def quantile(values, at):
    """칸마다, 크기 순서로 at(0~1) 자리의 값. 빈 값은 빼고 NaN은 가장 큰 값으로 본다."""
    items, begins, sizes, _ = boundaries(values)
    valid = items.is_valid().to_numpy(zero_copy_only=False)
    items = pc.fill_null(items.cast(pa.float64(), safe=False), 0.0)
    found, some = _quantile(items.to_numpy(zero_copy_only=False), valid, begins, sizes, at)
    return pa.array(found, mask=~some)


@njit(cache=True, nogil=True)
def _quantile(items, valid, begins, sizes, at):
    found, some = np.zeros(len(sizes)), np.zeros(len(sizes), np.bool_)
    for row in range(len(sizes)):
        inside = slice(begins[row], begins[row] + sizes[row])
        ordered = np.sort(items[inside][valid[inside]])
        if not len(ordered):
            continue
        some[row] = True
        place = (len(ordered) - 1) * at
        low = int(place)
        share = place - low
        a, b = ordered[low], ordered[min(low + 1, len(ordered) - 1)]
        if share == 0 or a == b:
            found[row] = a
        elif not np.isfinite(b - a):
            found[row] = a * (1 - share) + b * share
        elif share < 0.5:
            found[row] = a + (b - a) * share
        else:
            found[row] = b - (b - a) * (1 - share)
    return found, some


MISSING_ITEMS = (
    "목록 안에 빈 값이 있어 숫자 배열로 만들 수 없습니다. 소수의 배열은 NaN으로 담을 수 있으니 "
    ".to_float().pad(...)처럼 먼저 바꾸거나, 그런 행을 빼 주세요"
)


def has_any(values, test):
    """test(모든 항목)이 참인 항목이 하나라도 있는지."""
    many = opened(values)
    found = pc.fill_null(test(many.items), False).to_numpy(zero_copy_only=False)
    before = np.concatenate([[0], np.cumsum(found)])
    ends = np.cumsum(many.layout.sizes)
    return pa.array(before[ends] > before[ends - many.layout.sizes], mask=~many.layout.valid)


def split(values, separator):
    parts = pc.split_pattern(values, separator)
    return parts.cast(pa.list_(pa.string()))


def join(values, separator):
    """글자들을 이어 붙인다. 빈 값인 항목은 건너뛴다."""
    items, begins, sizes, valid = boundaries(values)
    if items.null_count:
        present = items.is_valid().to_numpy(zero_copy_only=False)
        before = np.concatenate([[0], np.cumsum(present)])
        rows = places(begins, sizes)
        sizes = before[begins + sizes] - before[begins]
        values = built(items.take(pa.array(rows[present[rows]])), sizes, valid)
    return pc.binary_join(values, separator)


def bundle(columns):
    """같은 자료형의 열들을 행마다 하나의 목록으로 묶는다."""
    rows, count = len(columns[0]), len(columns)
    order = np.arange(rows * count).reshape(count, rows).T.ravel()
    items = pa.concat_arrays(columns).take(pa.array(order))
    return built(items, np.full(rows, count), np.ones(rows, bool))


def pack(columns, kind):
    """열들을 행마다 객체 하나로 묶는다."""
    return pa.StructArray.from_arrays(columns, fields=list(kind))


def field(values, name):
    """객체 열의 한 키."""
    inside = pc.struct_field(values, name)
    # 빈 객체의 자리에 항목이 남아 있을 수 있다. libcudf는 빈 목록에 항목이 있으면 잘못 계산한다.
    if values.null_count and pa.types.is_nested(inside.type):
        inside = inside.take(pa.array(np.arange(len(inside))))
    return inside


def exploded(values):
    """항목마다 한 행으로 펼칠 때 (행마다 원래 행의 번호, 항목의 자리, 모든 항목).

    비었거나 빈 값인 목록도 한 행을 남기고, 그 자리는 빈 값이다.
    """
    items, begins, sizes, _ = boundaries(values)
    rows = np.repeat(np.arange(len(sizes)), np.maximum(sizes, 1))
    chosen = places(begins, np.maximum(sizes, 1))
    return rows, pa.array(chosen, mask=sizes[rows] == 0), items
