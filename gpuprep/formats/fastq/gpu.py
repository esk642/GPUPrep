"""cpu.py와 같은 계산. 규칙을 바꿀 때는 함께 고친다."""

import cupy as cp
import pyarrow as pa

from gpuprep.formats.fastq.cpu import TEXTS
from gpuprep.gpu.columns import Text, number_column, pack_masks, text_columns
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.table import GpuTable

KERNELS = Kernels(
    r"""
__device__ i64 trimmed(const u8 *data, i64 begin, i64 end) {
    return end > begin && data[end - 1] == 13 ? end - 1 : end;
}
extern "C" __global__ void decode(
    const u8 *data, const i64 *places, i64 rows, int wants_mean,
    i64 *start, i64 *size, u8 *valid, double *mean)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    const i64 *place = places + 5 * row;
    i64 begin = place[0] + 1;
    const i64 end = trimmed(data, begin, place[1]);
    i64 gap = begin;
    while (gap < end && data[gap] != 32 && data[gap] != 9) ++gap;
    start[row] = begin;
    size[row] = gap - begin;
    const bool described = gap < end;
    start[rows + row] = described ? gap + 1 : 0;
    size[rows + row] = described ? end - gap - 1 : 0;
    for (int i = 2; i < 4; ++i) {
        const int line = 2 * i - 3;
        begin = place[line] + 1;
        start[i * rows + row] = begin;
        size[i * rows + row] = trimmed(data, begin, place[line + 1]) - begin;
    }
    const i64 length = size[3 * rows + row];
    valid[row] = described;
    valid[rows + row] = length > 0;
    if (!wants_mean) return;
    i64 total = 0;
    for (i64 at = begin; at < begin + length; ++at) total += data[at];
    mean[row] = length ? (double)(total - 33 * length) / (double)length : 0;
}
"""
)


class Decoder:
    def __init__(self, schema):
        self._schema = schema

    def decode(self, data, places):
        rows, names = len(places), self._schema.names
        if not rows:
            return GpuTable.from_arrow(pa.RecordBatch.from_pylist([], schema=self._schema))
        data = cp.asarray(data)
        start, size = cp.empty((2, len(TEXTS), rows), cp.int64)
        valids = cp.empty((2, rows), cp.uint8)
        wants_mean = "mean_quality" in names
        mean = cp.empty(rows if wants_mean else 1, cp.float64)
        launch(
            KERNELS["decode"],
            rows,
            *(data, cp.asarray(places), cp.int64(rows), cp.int32(wants_mean)),
            *(start, size, valids, mean),
        )
        masks, nulls, _ = pack_masks(valids)
        wanted = [name for name in names if name in TEXTS]
        texts = []
        for name in wanted:
            i = TEXTS.index(name)
            missing = (masks[0], nulls[0]) if name == "description" else ()
            texts.append(Text(data, start[i], size[i], pa.string(), *missing))
        columns = dict(zip(wanted, text_columns(texts), strict=True))
        if wants_mean:
            columns["mean_quality"] = number_column(mean, pa.float64(), masks[1], nulls[1])
        return GpuTable({name: columns[name] for name in names})
