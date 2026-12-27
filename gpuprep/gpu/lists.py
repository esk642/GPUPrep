"""gpuprep/lists.py와 같은 계산. 규칙을 바꿀 때는 함께 고친다."""

import cupy as cp
import numpy as np
import pyarrow as pa
import pylibcudf as plc

from gpuprep.arrays import ArrayType, is_array, item_type, numpy_type
from gpuprep.gpu.columns import running_total
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.table import (
    GpuColumn,
    NotOnGpu,
    UnsureValues,
    data_type,
    from_plain,
    with_valid,
)

KERNELS = Kernels(r"""
typedef unsigned char u8;
typedef long long i64;
#define THREAD ((i64)blockIdx.x * blockDim.x + threadIdx.x)

__device__ i64 edge(i64 at, i64 size) {
    if (at >= 0) return at < size ? at : size;
    return size + at > 0 ? size + at : 0;
}
// 파이썬의 [start:stop]이 남기는 첫 항목의 자리와 항목의 수.
extern "C" __global__ void cut(
    const int *ends, i64 rows, i64 start, i64 stop, i64 *begins, i64 *sizes)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    const i64 size = ends[row + 1] - ends[row];
    const i64 first = edge(start, size), last = edge(stop, size);
    begins[row] = ends[row] + first;
    sizes[row] = last > first ? last - first : 0;
}
extern "C" __global__ void list_places(
    const i64 *begins, const i64 *totals, i64 rows, int *ends, int *places)
{
    const i64 row = THREAD;
    if (row > rows) return;
    const i64 first = row ? totals[row - 1] : 0;
    ends[row] = (int)first;
    if (row == rows) return;
    for (i64 i = first; i < totals[row]; ++i) places[i] = (int)(begins[row] + i - first);
}
extern "C" __global__ void has_any(
    const int *ends, const u8 *found, const u8 *known, i64 rows, u8 *out)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    out[row] = 0;
    for (i64 i = ends[row]; i < ends[row + 1] && !out[row]; ++i) out[row] = found[i] && known[i];
}
extern "C" __global__ void steps(i64 rows, int count, int *ends) {
    if (THREAD <= rows) ends[THREAD] = (int)(THREAD * count);
}
__device__ i64 read_item(const void *items, int bytes, i64 at) {
    if (bytes == 1) return ((const u8 *)items)[at];
    if (bytes == 2) return ((const unsigned short *)items)[at];
    if (bytes == 4) return ((const unsigned int *)items)[at];
    return ((const i64 *)items)[at];
}
// 값이 있는 칸마다 count개. 모자란 자리는 fill이다. known은 빈 값인 항목이 있을 때만 준다.
extern "C" __global__ void pad(
    const void *items, int bytes, const u8 *known, const int *ends, const i64 *rows, i64 cells,
    i64 count, i64 fill, i64 missing, void *out)
{
    const i64 me = THREAD;
    if (me >= cells * count) return;
    const i64 row = rows[me / count], at = ends[row] + me % count;
    i64 value = fill;
    if (at < ends[row + 1]) value = known && !known[at] ? missing : read_item(items, bytes, at);
    if (bytes == 1) ((u8 *)out)[me] = (u8)value;
    else if (bytes == 2) ((unsigned short *)out)[me] = (unsigned short)value;
    else if (bytes == 4) ((unsigned int *)out)[me] = (unsigned int)value;
    else ((i64 *)out)[me] = value;
}
extern "C" __global__ void rows_or_none(const u8 *valid, i64 rows, int *out) {
    if (THREAD < rows) out[THREAD] = valid[THREAD] ? (int)THREAD : 2147483647;
}
""")

DONT_CHECK = plc.copying.OutOfBoundsPolicy.DONT_CHECK
NULLIFY = plc.copying.OutOfBoundsPolicy.NULLIFY
END = 2**62


def length(column):
    if is_array(column.type):
        rows = column.data.size()
        counts = GpuColumn.repeat(pa.scalar(column.type.shape[0]), rows).data
        if rows and column.data.null_count():
            counts = with_valid(counts, column.valid())
        return GpuColumn(counts, pa.int64())
    count = plc.lists.count_elements(column.data)
    return GpuColumn(plc.unary.cast(count, plc.DataType(plc.TypeId.INT64)), pa.int64())


def item(column, at):
    if is_array(column.type):
        raise NotOnGpu(column.type)
    whole = column.standing_alone()
    return GpuColumn(plc.lists.extract_list_element(whole.data, at), column.type.value_type)


def part(column, start, stop):
    if is_array(column.type):
        raise NotOnGpu(column.type)
    items, ends = column.items()
    rows = cp.int64(column.data.size())
    if not rows:
        return column
    begins, sizes = cp.empty((2, int(rows)), cp.int64)
    edges = cp.int64(start or 0), cp.int64(END if stop is None else stop)
    launch(KERNELS["cut"], int(rows), ends, rows, *edges, begins, sizes)
    totals = running_total(sizes)
    places, new_ends = cp.empty(int(totals[-1]), cp.int32), cp.empty(int(rows) + 1, cp.int32)
    launch(KERNELS["list_places"], int(rows) + 1, begins, totals, rows, new_ends, places)
    return masked(taken(items, places, DONT_CHECK), new_ends, column)


def padded(column, count, fill):
    inside = item_type(column.type)
    if is_array(column.type) or is_array(inside):
        raise NotOnGpu(column.type)
    dtype = np.dtype(numpy_type(inside))
    kind = ArrayType((count,), dtype)
    items, ends = column.items()
    if items.data.null_count() and dtype.kind != "f":
        raise UnsureValues  # 쓰는 자리에 있으면 오류다. CPU가 어느 쪽인지 가린다.
    valid = column.valid().get()
    rows = np.flatnonzero(valid)
    out = cp.empty(len(rows) * count, dtype)
    numbers = np.array([fill, np.nan if dtype.kind == "f" else 0]).astype(dtype)
    fill, missing = map(cp.int64, numbers.view(f"i{dtype.itemsize}"))
    known = items.valid() if items.data.null_count() else np.uint64(0)
    launch(
        KERNELS["pad"],
        len(out),
        *(items.values(), cp.int32(dtype.itemsize), known, ends),
        *(cp.asarray(rows, cp.int64), cp.int64(len(rows)), cp.int64(count), fill, missing, out),
    )
    return GpuColumn.from_present(out.view(cp.uint8), valid, kind)


def has_any(column, test):
    items, ends = column.items()
    rows = column.data.size()
    if not rows:
        return GpuColumn.from_arrow(pa.array([], pa.bool_()))
    found = test(items)
    result = cp.empty(rows, cp.bool_)
    launch(KERNELS["has_any"], rows, ends, found.values(), found.valid(), cp.int64(rows), result)
    valid = column.valid() if column.data.null_count() else None
    return GpuColumn.from_values(result, pa.bool_(), valid)


def split(column, separator):
    column = column.standing_alone()
    parts = plc.strings.split.split.split_record(column.data, _text(separator), -1)
    return GpuColumn(parts, pa.list_(pa.string()))


def join(column, separator):
    if not column.data.size():
        return GpuColumn.from_arrow(pa.array([], pa.string()))
    items, ends = column.items()
    if items.data.null_count():
        present = GpuColumn.from_values(items.valid(), pa.bool_())
        keep = GpuColumn.from_items(present, ends).data
        lists = masked(items, ends, column).data
        column = GpuColumn(plc.lists.apply_retention_mask(lists, keep), column.type)
    combine = plc.strings.combine
    joined = combine.join_list_elements(
        column.data,
        _text(separator),
        _text(""),
        _text(""),
        combine.SeparatorOnNulls.YES,
        combine.OutputIfEmptyList.EMPTY_STRING,
    )
    return GpuColumn(joined, pa.string())


def bundle(columns):
    rows, count = columns[0].data.size(), len(columns)
    if not rows:
        return GpuColumn.from_arrow(pa.array([], pa.list_(columns[0].type)))
    items = plc.reshape.interleave_columns(plc.Table([column.data for column in columns]))
    ends = cp.empty(rows + 1, cp.int32)
    launch(KERNELS["steps"], rows + 1, cp.int64(rows), cp.int32(count), ends)
    return GpuColumn.from_items(GpuColumn(items, columns[0].type), ends)


def pack(columns, kind):
    rows = columns[0].data.size()
    # 객체의 안쪽 열이 다른 열의 중간부터 보고 있으면 libcudf가 그 자리를 잊을 수 있다.
    inside = [column.standing_alone().data for column in columns]
    return GpuColumn(plc.Column(data_type(kind), rows, None, None, 0, 0, inside), kind)


def field(column, name):
    inside = column.fields()[column.type.get_field_index(name)]
    rows = column.data.size()
    if not column.data.null_count():
        return inside
    places = cp.empty(rows, cp.int32)
    launch(KERNELS["rows_or_none"], rows, column.valid(), cp.int64(rows), places)
    return taken(inside, places, NULLIFY)


def taken(column, places, policy):
    places = from_plain(places, plc.TypeId.INT32)
    [made] = plc.copying.gather(plc.Table([column.data]), places, policy).columns()
    return GpuColumn(made, column.type)


def masked(items, ends, like):
    """like와 같은 행이 빈 값인 목록 열."""
    if not like.data.null_count():
        return GpuColumn.from_items(items, ends)
    mask, nulls = plc.transform.bools_to_mask(GpuColumn.from_values(like.valid(), pa.bool_()).data)
    return GpuColumn.from_items(items, ends, mask, nulls)


def _text(word):
    return plc.Scalar.from_arrow(pa.scalar(word))
