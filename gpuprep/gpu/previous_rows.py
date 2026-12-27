"""gpuprep/previous_rows.py와 같은 계산. 규칙을 바꿀 때는 함께 고친다."""

import cupy as cp
import pyarrow as pa
import pylibcudf as plc

from gpuprep.gpu.columns import running_max
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.table import GpuColumn

KERNELS = Kernels(r"""
typedef unsigned char u8;
typedef long long i64;
#define THREAD ((i64)blockIdx.x * blockDim.x + threadIdx.x)

extern "C" __global__ void previous(const i64 *order, const u8 *first, i64 rows, i64 *out) {
    const i64 place = THREAD;
    if (place < rows) out[order[place]] = first[place] ? -1 : order[place - 1];
}
// 자리마다 2 × 자리 + (값이 있으면 1). 값도 없고 새 키의 시작도 아니면 0. 여기까지의 최댓값은
// 가장 가까운 "값이 있는 자리"나 "키의 시작" 중 뒤쪽이고, 홀수면 값이 있는 자리다.
extern "C" __global__ void mark_values(
    const i64 *order, const u8 *first, const u8 *valid, i64 rows, i64 *out)
{
    const i64 place = THREAD;
    if (place >= rows) return;
    const bool has_value = valid[order[place]];
    out[place] = has_value || first[place] ? 2 * place + has_value : 0;
}
extern "C" __global__ void latest(const i64 *order, const i64 *nearest, i64 rows, i64 *out) {
    const i64 place = THREAD;
    if (place < rows) out[order[place]] = nearest[place] & 1 ? order[nearest[place] >> 1] : -1;
}
extern "C" __global__ void mark_last(const u8 *first, i64 rows, u8 *out) {
    const i64 place = THREAD;
    if (place < rows) out[place] = place + 1 == rows || first[place + 1];
}
extern "C" __global__ void pick(const i64 *from, const i64 *rows, i64 count, i64 *out) {
    const i64 row = THREAD;
    if (row < count) out[row] = from[rows[row]];
}
extern "C" __global__ void replace_missing(const i64 *rows, i64 count, i64 instead, i64 *out) {
    const i64 row = THREAD;
    if (row < count) out[row] = rows[row] < 0 ? instead : rows[row];
}
""")


def previous(order, first):
    result = cp.empty_like(order)
    launch(KERNELS["previous"], len(order), order, first, cp.int64(len(order)), result)
    return result


def latest(order, first, valid):
    rows = len(order)
    marks, result = cp.empty_like(order), cp.empty_like(order)
    if rows:
        launch(KERNELS["mark_values"], rows, order, first, valid, cp.int64(rows), marks)
        launch(KERNELS["latest"], rows, order, running_max(marks), cp.int64(rows), result)
    return result


def last_rows(order, first):
    if not len(order):
        return order
    is_last = cp.empty(len(order), cp.bool_)
    launch(KERNELS["mark_last"], len(order), first, cp.int64(len(order)), is_last)
    kept = plc.stream_compaction.apply_retention_mask(
        plc.Table([GpuColumn.from_values(order, pa.int64()).data]),
        GpuColumn.from_values(is_last, pa.bool_()).data,
    )
    return GpuColumn(kept.columns()[0], pa.int64()).values()


def pick(values, rows):
    result = cp.empty_like(rows)
    launch(KERNELS["pick"], len(rows), values, rows, cp.int64(len(rows)), result)
    return result


def replace_missing(rows, instead):
    """-1을 다른 번호로 바꾼다."""
    result = cp.empty_like(rows)
    count = cp.int64(len(rows))
    launch(KERNELS["replace_missing"], len(rows), rows, count, cp.int64(instead), result)
    return result
