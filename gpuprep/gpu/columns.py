"""여러 열을 GPU 호출 몇 번으로 한꺼번에 만든다.

GPU는 부를 때마다 드는 시간이 있어서, 열마다 따로 만들면 열이 많을수록 느려진다. CuPy의 연산
(+, where, all)도 하나하나가 따로 부르는 것이고, 처음 쓸 때 연산마다 컴파일까지 한다. 그래서
청크마다 하는 일은 CuPy 연산을 이어 쓰지 않고 이런 커널로 만든다.
"""

from dataclasses import dataclass

import cupy as cp
import numpy as np
import pyarrow as pa
import pylibcudf as plc

from gpuprep.arrays import numpy_type
from gpuprep.gpu.kernels import FLOAT32, Kernels, launch
from gpuprep.gpu.table import GpuColumn, data_type

KERNELS = Kernels(
    FLOAT32
    + r"""
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define THREAD ((i64)blockIdx.x * blockDim.x + threadIdx.x)

// 행마다 1바이트인 표시를 libcudf가 쓰는 1비트로 줄이고, 빈 값의 수를 센다.
extern "C" __global__ void pack_bits(
    const u8 *valids, i64 rows, i64 words, i64 stride, i64 columns, u32 *masks, int *nulls)
{
    const i64 me = THREAD;
    if (me >= words * columns) return;
    const i64 column = me / words, word = me % words;
    u32 bits = 0;
    int missing = 0;
    for (i64 i = 0; i < 32 && word * 32 + i < rows; ++i) {
        const bool valid = valids[column * rows + word * 32 + i];
        bits |= (u32)valid << i;
        missing += !valid;
    }
    masks[column * stride + word] = bits;
    if (missing) atomicAdd(nulls + column, missing);
}

extern "C" __global__ void count_up(i64 first, i64 rows, i64 *out) {
    if (THREAD < rows) out[THREAD] = first + THREAD;
}
// 소수를 같은 순서의 정수로 바꾼다. 규칙은 steps/group_by.py의 to_order와 같다.
#define LARGEST 0x7FFFFFFFFFFFFFFFLL
extern "C" __global__ void to_order(const void *data, int single, i64 last, i64 rows, i64 *out) {
    const i64 row = THREAD;
    if (row >= rows) return;
    const double value = single ? widen(((const u32 *)data)[row]) : ((const double *)data)[row];
    const i64 bits = *(const i64 *)&value;
    out[row] = isnan(value) ? last : bits ^ (bits >> 63 & LARGEST);
}
extern "C" __global__ void from_order(const i64 *data, int single, i64 last, i64 rows, void *out) {
    const i64 row = THREAD;
    if (row >= rows) return;
    i64 bits = data[row] ^ (data[row] >> 63 & LARGEST);
    if (data[row] == last) bits = 0x7FF8LL << 48;
    if (single) ((u32 *)out)[row] = narrow(*(const double *)&bits);
    else ((i64 *)out)[row] = bits;
}
extern "C" __global__ void both(const u8 *a, const u8 *b, i64 rows, u8 *out) {
    if (THREAD < rows) out[THREAD] = a[THREAD] && b[THREAD];
}

// 모든 글자 열의 크기를 한 줄로 늘어놓는다. 열마다 앞에 0이 하나 있어서, 처음부터 더하면
// 그대로 행의 경계가 된다.
struct Slices { const u8 *data; const void *start, *size; i64 wide; };

__device__ i64 number(const void *from, i64 wide, i64 row) {
    return wide ? ((const i64 *)from)[row] : (i64)((const u32 *)from)[row];
}
extern "C" __global__ void list_sizes(const Slices *texts, i64 count, i64 rows, i64 *out) {
    const i64 me = THREAD;
    if (me >= count * (rows + 1)) return;
    const Slices &text = texts[me / (rows + 1)];
    const i64 row = me % (rows + 1) - 1;
    out[me] = row < 0 ? 0 : number(text.size, text.wide, row);
}
extern "C" __global__ void read_totals(const i64 *sums, i64 count, i64 rows, i64 *out) {
    const i64 me = THREAD;
    if (me < count) out[me] = sums[me * (rows + 1) + rows];
}
extern "C" __global__ void copy_text(
    const Slices *texts, i64 column, i64 rows, const i64 *sums, int wide_ends, void *ends, u8 *out)
{
    const i64 row = THREAD;
    if (row > rows) return;
    sums += column * (rows + 1);
    const i64 begin = sums[row] - sums[0];
    if (wide_ends) ((i64 *)ends)[row] = begin; else ((int *)ends)[row] = (int)begin;
    if (row == rows) return;

    const Slices &text = texts[column];
    const u8 *from = text.data + number(text.start, text.wide, row);
    u8 *to = out + begin;
    const i64 size = sums[row + 1] - sums[row];
    i64 i = 0;
    // 1바이트씩 복사하면 GPU 메모리를 8배 자주 오간다. 쓰는 쪽을 8의 배수 위치에 맞추고,
    // 읽는 쪽은 어긋나 있어도 되게 이웃한 두 덩어리에서 필요한 부분을 이어 붙인다.
    while (i < size && ((u64)(to + i) & 7)) { to[i] = from[i]; ++i; }
    if (i + 16 <= size) {
        const int shift = ((u64)(from + i) & 7) * 8;
        const u64 *words = (const u64 *)((u64)(from + i) & ~7ULL);
        u64 word = *words;
        for (; i + 16 <= size; i += 8) {
            const u64 next = *++words;
            *(u64 *)(to + i) = shift ? (word >> shift) | (next << (64 - shift)) : word;
            word = next;
        }
    }
    for (; i < size; ++i) to[i] = from[i];
}
"""
)


def running_total(values):
    """처음부터 그 자리까지의 합. 정수(int64) 배열만 받는다."""
    return _running(values, plc.aggregation.sum())


def running_max(values):
    return _running(values, plc.aggregation.max())


def _running(values, aggregation):
    column = GpuColumn.from_values(values, pa.int64()).data
    total = plc.reduce.scan(column, aggregation, plc.reduce.ScanType.INCLUSIVE)
    return GpuColumn(total, pa.int64()).values()


def count_up(first, rows):
    numbers = cp.empty(rows, cp.int64)
    launch(KERNELS["count_up"], rows, cp.int64(first), cp.int64(rows), numbers)
    return GpuColumn.from_values(numbers, pa.int64())


def to_order(column, last):
    """소수 열을 순서가 같은 정수 열로. NaN은 last가 된다."""
    rows = column.data.size()
    result = cp.empty(rows, cp.int64)
    single = cp.int32(column.type == pa.float32())
    launch(KERNELS["to_order"], rows, column.values(), single, *map(cp.int64, (last, rows)), result)
    valid = column.valid() if column.data.null_count() else None
    return GpuColumn.from_values(result, pa.int64(), valid)


def from_order(column, last, arrow_type):
    rows = column.data.size()
    result = cp.empty(rows, numpy_type(arrow_type))
    single = cp.int32(arrow_type == pa.float32())
    launch(
        KERNELS["from_order"], rows, column.values(), single, *map(cp.int64, (last, rows)), result
    )
    valid = column.valid() if column.data.null_count() else None
    return GpuColumn.from_values(result, arrow_type, valid)


def true_rows(condition):
    """조건이 참인 행만 참. 빈 값은 참이 아니다."""
    result = cp.empty(condition.data.size(), cp.bool_)
    rows = len(result)
    launch(KERNELS["both"], rows, condition.values(), condition.valid(), cp.int64(rows), result)
    return GpuColumn.from_values(result, pa.bool_())


def pack_masks(valids, notes=None):
    """(열마다의 빈 값 표시, 열마다의 빈 값 수, notes의 나머지).

    valids는 (열, 행) 모양의 1바이트 배열이고 0이 아니면 값이 있다는 뜻이다. GPU에서 숫자를
    가져올 때마다 기다려야 하므로, 앞의 커널이 notes 뒤쪽에 남긴 것도 함께 가져온다.
    """
    count, rows = valids.shape
    if notes is None:
        notes = cp.zeros(count, cp.int32)
    words = (rows + 31) // 32
    stride = (words + 15) // 16 * 16  # libcudf는 64바이트 단위의 표시를 기대한다.
    masks = cp.empty((count, stride), cp.uint32)
    launch(
        KERNELS["pack_bits"],
        words * count,
        *(valids, cp.int64(rows), cp.int64(words), cp.int64(stride), cp.int64(count)),
        *(masks, notes),
    )
    found = notes.tolist()
    nulls, rest = found[:count], found[count:]
    return [masks[i] if nulls[i] else None for i in range(count)], nulls, rest


def number_column(values, arrow_type, mask=None, nulls=0):
    """CuPy 배열과 pack_masks의 결과를 복사하지 않고 열로 쓴다."""
    return GpuColumn(
        plc.Column(
            data_type(arrow_type),
            len(values),
            plc.gpumemoryview(values),
            None if mask is None else plc.gpumemoryview(mask),
            *(nulls, 0, []),
        ),
        arrow_type,
    )


@dataclass
class Text:
    """data 여기저기에 흩어져 있는 글자들. 행마다 start에서 size바이트."""

    data: cp.ndarray
    start: cp.ndarray
    size: cp.ndarray
    type: pa.DataType
    mask: cp.ndarray | None = None
    nulls: int = 0


SLICES = np.dtype([("data", np.uint64), ("start", np.uint64), ("size", np.uint64), ("wide", "i8")])


def text_columns(texts):
    """흩어진 조각을 빈틈없이 이어 글자나 바이너리 열로 만든다. 행의 수는 모두 같아야 한다."""
    if not texts:
        return []
    count, rows = len(texts), len(texts[0].start)
    slices = np.array(
        [
            (t.data.data.ptr, t.start.data.ptr, t.size.data.ptr, t.start.dtype == cp.int64)
            for t in texts
        ],
        SLICES,
    )
    slices = cp.asarray(slices.view(np.uint8))
    shape = cp.int64(count), cp.int64(rows)
    sizes = cp.empty(count * (rows + 1), cp.int64)
    launch(KERNELS["list_sizes"], len(sizes), slices, *shape, sizes)
    sums = running_total(sizes)
    del sizes
    totals = cp.empty(count, cp.int64)
    launch(KERNELS["read_totals"], count, sums, *shape, totals)

    columns = []
    before = 0
    for i, (text, total) in enumerate(zip(texts, totals.tolist(), strict=True)):
        size, before = total - before, total
        # 2GB가 넘는 글자만 64비트 경계를 쓴다.
        wide = size >= 2**31
        ends = cp.empty(rows + 1, cp.int64 if wide else cp.int32)
        content = cp.empty(max(size, 1), cp.uint8)
        launch(
            KERNELS["copy_text"],
            rows + 1,
            *(slices, cp.int64(i), cp.int64(rows), sums, cp.int32(wide), ends, content),
        )
        columns.append(GpuColumn.from_bytes(content, ends, text.type, text.mask, text.nulls))
    return columns
