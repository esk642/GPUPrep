"""값이 여럿 든 칸(목록과 배열)을 열고 닫기. gpuprep/cells.py와 규칙이 같으니 함께 고친다.

값마다 하는 계산이 이어지면 그것들을 식 하나로 떼어 내, 칸의 값을 모두 이은 표에서 한 번에 한다.
"""

from dataclasses import dataclass

import cupy as cp
import numpy as np
import pyarrow as pa

from gpuprep.arrays import holds_many, is_array
from gpuprep.evaluate import constant as value_of
from gpuprep.expr import Cast, Column
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.lists import DONT_CHECK, masked, taken
from gpuprep.gpu.table import GpuColumn, GpuTable, UnsureValues

KERNELS = Kernels(r"""
extern "C" __global__ void compare_cells(
    const int *a, const int *b, const u8 *valid_a, const u8 *valid_b, i64 rows, int *different)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    if (a[row + 1] - a[row] != b[row + 1] - b[row] || valid_a[row] != valid_b[row]) *different = 1;
}
extern "C" __global__ void check_sizes(const int *ends, i64 rows, i64 count, int *different) {
    const i64 row = THREAD;
    if (row >= rows) return;
    const i64 size = ends[row + 1] - ends[row];
    if (size && size != count) *different = 1;
}
// 값마다 몇 번째 칸의 것인지.
extern "C" __global__ void list_owners(const int *ends, i64 rows, int *out) {
    if (THREAD >= rows) return;
    for (i64 i = ends[THREAD]; i < ends[THREAD + 1]; ++i) out[i] = (int)THREAD;
}
// 배열의 칸마다 모두 빈 값인지. 일부만 비었으면 partly가 1이 된다.
extern "C" __global__ void empty_cells(
    const u8 *valid, i64 cells, i64 size, u8 *whole, int *partly)
{
    if (THREAD >= cells) return;
    i64 count = 0;
    for (i64 i = 0; i < size; ++i) count += valid[THREAD * size + i];
    whole[THREAD] = !count;
    if (count && count < size) *partly = 1;
}
extern "C" __global__ void repeat_places(i64 total, i64 count, int *out) {
    if (THREAD < total) out[THREAD] = (int)(THREAD % count);
}
""")


@dataclass
class Inside:
    """칸 안의 값에 할 계산. 재료는 "0", "1", ...이라는 열로 적혀 있다."""

    expr: object
    columns: list  # 그 열에 넣을 식들


def gathered(root, spreads):
    """root와, 그 재료 가운데 이어서 칸을 여는 식들을 하나로 떼어 낸다."""
    opening, waiting = set(), [root]
    while waiting:
        expr = waiting.pop()
        if expr._expression_key not in opening:
            opening.add(expr._expression_key)
            waiting += filter(spreads, expr._children)
    columns, changed = {}, {}
    for part in root._parts():
        if part._expression_key not in opening:
            continue
        inputs = []
        for child in part._children:
            if child._expression_key in opening:
                inputs.append(changed[child._expression_key])
            elif child._is_constant() and not holds_many(value_of(child).type):
                inputs.append(child)
            else:
                columns.setdefault(child._expression_key, child)
                inputs.append(Column(str(list(columns).index(child._expression_key))))
        changed[part._expression_key] = part._with_children(inputs)
    return Inside(changed[root._expression_key], list(columns.values()))


def over_cells(inside, values, kind, evaluate):
    """values는 inside.columns의 값. 결과의 자료형은 kind다."""
    rows = next(value.data.size() for value in values if isinstance(value, GpuColumn))
    if not any(isinstance(value, GpuColumn) and holds_many(value.type) for value in values):
        # 상수 목록과, 칸마다 하나인 열뿐이다. 행마다 그 목록이 있는 것과 같다.
        values = [GpuColumn.repeat(v, rows) if isinstance(v, pa.Scalar) else v for v in values]
    opened = [
        value.items() if isinstance(value, GpuColumn) and holds_many(value.type) else None
        for value in values
    ]
    many = [(value, one[1]) for value, one in zip(values, opened, strict=True) if one]
    first, ends = many[0]
    _check_same(many, rows)
    total = int(ends[-1])
    owners = None
    columns = []
    for value, one in zip(values, opened, strict=True):
        if one:
            columns.append(one[0])
        elif isinstance(value, pa.Scalar):
            columns.append(_tiled(value, first, ends, rows, total))
        else:
            if owners is None:
                owners = cp.empty(total, cp.int32)
                launch(KERNELS["list_owners"], rows, ends, cp.int64(rows), owners)
            columns.append(taken(value, owners, DONT_CHECK))
    expr = inside.expr
    if (pa.from_numpy_dtype(kind.dtype) if is_array(kind) else kind.value_type) == pa.float32():
        # 계산은 float64로 하고 닫을 때만 줄인다.
        expr = Cast(expr, "float", 32)
    [items] = evaluate([expr], GpuTable({str(i): column for i, column in enumerate(columns)}))
    if not is_array(kind):
        return masked(items, ends, first)
    valid, content = first.valid().get(), items.values().view(cp.uint8)
    if items.data.null_count():
        cells = total * kind.dtype.itemsize // kind.nbytes
        whole, partly = cp.empty(cells, cp.bool_), cp.zeros(1, cp.int32)
        shape = items.valid(), cp.int64(cells), cp.int64(total // cells)
        launch(KERNELS["empty_cells"], cells, *shape, whole, partly)
        if int(partly[0]):
            raise UnsureValues  # 일부만 비면 오류다.
        kept = np.flatnonzero(~whole.get())
        content = content.reshape(cells, kind.nbytes)[cp.asarray(kept)].ravel()
        rows = np.flatnonzero(valid)
        valid[:] = False
        valid[rows[kept]] = True
    return GpuColumn.from_present(content, valid, kind)


def _check_same(many, rows):
    """칸마다 든 값의 수와 빈 칸의 자리가 모두 같은지. 다르면 CPU가 맞춰 보거나 오류를 낸다."""
    (first, ends), *others = many
    different = cp.zeros(1, cp.int32)
    for value, other_ends in others:
        if other_ends is not ends:
            shape = ends, other_ends, first.valid(), value.valid(), cp.int64(rows)
            launch(KERNELS["compare_cells"], rows, *shape, different)
    if others and int(different[0]):
        raise UnsureValues


def _tiled(constant, first, ends, rows, total):
    """상수 목록을 칸마다 되풀이한다. 배열에서는 마지막 축을 따라서다."""
    count = len(constant)
    if not is_array(first.type):
        different = cp.zeros(1, cp.int32)
        launch(KERNELS["check_sizes"], rows, ends, cp.int64(rows), cp.int64(count), different)
        if int(different[0]):
            raise UnsureValues
    items = GpuColumn.from_arrow(constant.values)
    if not count or not total:
        return GpuColumn.from_arrow(pa.array([], items.type))
    places = cp.empty(total, cp.int32)
    launch(KERNELS["repeat_places"], total, cp.int64(total), cp.int64(count), places)
    return taken(items, places, DONT_CHECK)
