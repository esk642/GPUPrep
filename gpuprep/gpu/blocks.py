"""목록과 배열의 값을 GPU에서 이어 고정 길이 배열로 만든다."""

from itertools import chain

import cupy as cp
import numpy as np

from gpuprep.arrays import ArrayType, item_type, numpy_type
from gpuprep.errors import GpuError
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.memory import FULL
from gpuprep.gpu.table import GpuColumn, GpuTable, in_ram, uploaded
from gpuprep.steps.holder import emptied
from gpuprep.steps.step import Stateful
from gpuprep.unfinished import Mark

KERNELS = Kernels(r"""
extern "C" __global__ void copy_block_items(
    const u8 *items, const int *ends, i64 rows, i64 total, int width, int seen, u8 *out)
{
    const i64 i = THREAD;
    if (i >= total) return;
    i64 lo = 0, hi = rows;
    while (lo < hi) {
        const i64 mid = lo + (hi - lo) / 2;
        if (ends[mid + 1] <= i) lo = mid + 1;
        else hi = mid;
    }
    const i64 target = i + lo + seen;
    for (int b = 0; b < width; ++b) out[target * width + b] = items[i * width + b];
}
extern "C" __global__ void copy_block_separators(
    const int *ends, i64 rows, const u8 *separator, int width, int seen, u8 *out)
{
    const i64 row = THREAD;
    if (row >= rows || (!row && !seen)) return;
    const i64 target = (i64)ends[row] + row + seen - 1;
    for (int b = 0; b < width; ++b) out[target * width + b] = separator[b];
}
""")


class Blocks(Stateful):
    def __init__(self, step, memory):
        self._on_cpu = step
        self._memory = memory
        self._job = memory.job()

    def run(self, tables):
        tables = iter(tables)
        with self.place.scratch(self._on_cpu.ram) as scratch:
            tail, self._seen = self._on_cpu.remembered(scratch)
            try:
                with self._memory.reserve():
                    self._keep(None if tail is None else cp.asarray(tail))
            except MemoryError:
                yield from self._continue_on_cpu(tables, scratch, tail)
                return
            try:
                yield from self._run(tables, scratch)
            finally:
                self._keep(None)

    def _run(self, tables, scratch):
        for table in tables:
            if isinstance(table, Mark):
                yield from self._on_cpu.remember(table, scratch, self._tail_in_ram(), self._seen)
                continue

            def work(first, last, table=table):
                return *self._make(table.rows(first, last)), last

            finished = 0
            rest = None
            try:
                for made in self._job.fit(table.num_rows, work, table.nbytes):
                    # 여러 조각으로 나뉘었으면 다음 조각이 이 조각의 꼬리를 이어받는다.
                    result, tail, finished = made
                    self._keep(tail)
                    self._seen = self._seen or finished > 0
                    del made, tail
                    yield result
                    del result
            except GpuError as error:
                if str(error) != FULL:
                    raise
                rest = table.rows(finished, table.num_rows).to_batches()
            del table, work
            if rest is not None:
                # 결과를 다시 올릴 자리가 생기도록 GPU에 있는 꼬리부터 비운다.
                tail = self._tail_in_ram()
                self._keep(None)
                left = chain(emptied(rest), in_ram(tables))
                yield from self._continue_on_cpu(left, scratch, tail)
                return

    def _keep(self, tail):
        self._tail = tail
        self._memory.kept[self] = 0 if tail is None else tail.nbytes

    def _tail_in_ram(self):
        return None if self._tail is None else self._tail.get()

    def _continue_on_cpu(self, tables, scratch, tail):
        self._memory.used_cpu = True
        yield from uploaded(self._on_cpu.cut(tables, scratch, tail, self._seen))

    def _make(self, table):
        """(완성한 블록들, 남은 꼬리)"""
        column = table.column(self._on_cpu.name)
        items, ends = column.items()
        if column.data.null_count() or items.data.null_count():
            raise self._on_cpu.missing()
        dtype = np.dtype(numpy_type(item_type(column.type)))
        self._on_cpu.check_room(dtype, table.num_rows)
        data = items.values()
        if self._on_cpu.between is not None and table.num_rows:
            data = self._joined(data, ends, table.num_rows, dtype)
        if self._tail is not None and len(self._tail):
            data = cp.concatenate((self._tail, data))
        size = self._on_cpu.length
        count = len(data) // size
        end = count * size
        kind = ArrayType((size,), dtype)
        blocks = GpuColumn.from_present(data[:end].view(cp.uint8), np.ones(count, bool), kind)
        return GpuTable({self._on_cpu.name: blocks}), data[end:].copy()

    def _joined(self, data, ends, rows, dtype):
        """행 사이마다 between을 넣어 이은 값."""
        joined = cp.empty(len(data) + rows - (not self._seen), dtype)
        separator = cp.asarray(np.array([self._on_cpu.between], dtype).view(np.uint8))
        width, seen, out = cp.int32(dtype.itemsize), cp.int32(self._seen), joined.view(cp.uint8)
        source = data.view(cp.uint8), ends, cp.int64(rows), cp.int64(len(data))
        launch(KERNELS["copy_block_items"], len(data), *source, width, seen, out)
        between = ends, cp.int64(rows), separator
        launch(KERNELS["copy_block_separators"], rows, *between, width, seen, out)
        return joined
