"""gpuprep.steps.Sort를 GPU에서 실행한다. 순서는 CPU(Arrow)와 완전히 같아야 한다."""

import cupy as cp
import pyarrow as pa
import pylibcudf as plc

from gpuprep import steps
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.table import GpuColumn, GpuTable
from gpuprep.sorted_runs import SortedRuns
from gpuprep.steps.holder import ALL
from gpuprep.unfinished import Mark

KERNELS = Kernels(r"""
typedef long long i64;
// 정렬한 순서에서 low번 행과 high번 행이 몇 번째에 있는지.
extern "C" __global__ void find_two(const int *order, i64 rows, i64 low, i64 high, i64 *out) {
    const i64 place = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (place >= rows) return;
    if (order[place] == low) out[0] = place;
    if (order[place] == high) out[1] = place;
}
""")


class Sort(steps.Sort):
    """GPU에 다 들어가면 한 번에 정렬하고, 아니면 정렬한 묶음을 RAM으로 내려 CPU와 같은 방법으로
    구간마다 합친다."""

    # GPU에 모아 둘 양은 상한의 몇 분의 1까지인지. 정렬하는 동안 원본, 순서, 결과가 함께 있어야
    # 하고, 앞 단계와 저장도 VRAM을 쓴다.
    SHARE = 5
    # RAM으로 내릴 묶음 하나의 최대 크기.
    RUN_BYTES = 1024 * 1024 * 1024
    PART_BYTES = 256 * 1024 * 1024

    def __init__(self, step, memory):
        super().__init__(step.keys, [key for key, way in step.sort_keys if way == "descending"])
        self.ram = step.ram
        self._on_cpu = step
        self._memory = memory
        self._job = memory.job()
        self._waiting = []

    def run(self, tables):
        self.done = 0
        state = self.place.state
        limit = self._memory.budget // self.SHARE
        run_bytes = self._share(4, self.RUN_BYTES)
        self._memory.relief.append(self._move_to_ram)
        size = 0
        with self.place.scratch(self.ram) as scratch:
            runs = SortedRuns(scratch, self.ram.room // 2)
            runs.restore(state.get("runs", []))
            empty = scratch.load(state["empty"]) if "empty" in state else None
            # 전에 다 받았으면 앞 단계는 끝난 것이라 더 받지 않는다.
            for table in () if "before" in state else tables:
                if isinstance(table, Mark):
                    # 내려보낸 묶음은 RAM에 남아서, 여기부터는 GPU에서 한 번에 정렬하지 않는다.
                    self._flush(runs)
                    size = self._memory.kept[self] = 0
                    yield from self._keep(table, scratch, runs, empty)
                    continue
                if empty is None:
                    empty = _download(table.rows(0, 0))
                    # 견줄 수 없는 자료형이면 여기서 CPU와 같은 오류가 난다.
                    self._on_cpu._check(empty)
                    self._sorted(table.rows(0, 0))
                if not table.num_rows:
                    continue
                size += table.nbytes
                self._waiting.append(table)
                del table
                if size > limit or (runs.num_rows and size >= run_bytes):
                    self._flush(runs)
                    size = 0
                self._memory.kept[self] = size
            if not runs.num_rows and self._waiting:
                yield from self._all_at_once(runs, scratch)
            self._flush(runs)
            self._memory.kept[self] = 0
            if runs.num_rows:
                part_bytes = min(self.PART_BYTES, self._memory.budget // 16)
                parts = runs.parts(self._share(8, part_bytes), self.sort_keys)
                merged = ((part, self._merged(part)) for part in parts)
                before = state.get("before", 0)
                yield from self._give(self.place, runs, self.sort_keys, merged, before)
            elif not self.done and "before" not in state:
                self.done = 1
                yield _upload(empty)

    def _all_at_once(self, runs, scratch):
        """모두 GPU에 있을 때. 자리가 모자라 나눠서 정렬하게 되면 묶음으로 남긴다."""
        for joined in self._joined():
            rows = joined.num_rows
            for result in self._pieces(joined):
                if result.num_rows == rows and not self._waiting and not runs.num_rows:
                    del joined
                    self._memory.kept[self] = result.nbytes
                    yield from self._give_whole(result, scratch)
                    return
                runs.add(_download(result))
                del result
            joined = None

    def _give_whole(self, result, scratch):
        """정렬이 끝난 표를 나눠 내보낸다."""
        rows = result.num_rows
        step = -(-rows // max(result.nbytes // self.PART_BYTES, 1))
        left = None
        for first in range(0, rows, step):
            last = min(first + step, rows)
            self.done = last / rows
            yield result.rows(first, last)
            if last == rows:
                self._memory.kept[self] = 0
            if self.place.is_due():
                if left is None:
                    # 남은 행을 한 번만 내려 두고, 다음부터는 얼마나 내보냈는지만 고친다.
                    left, begin = SortedRuns(scratch, self.ram.room // 2), last
                    if last < rows:
                        left.add(_download(result.rows(last, rows)))
                passed = [last - begin] * len(left.tables)
                yield from self.place.mark(before=last, parts=ALL, runs=left.keep(passed))

    def _flush(self, runs):
        for joined in self._joined():
            for result in self._pieces(joined):
                runs.add(_download(result))
                del result
            del joined

    def _pieces(self, table):
        def work(first, last):
            return self._sorted(table.rows(first, last))

        return self._job.fit(table.num_rows, work, table.nbytes)

    def _joined(self):
        """모아 둔 표를 이어 붙여 내보내고 비운다. 자리가 없으면 하나씩 그대로 내보낸다."""
        while self._waiting:
            group, size = [], 0
            for table in self._waiting:
                if group and size + table.nbytes > self._memory.budget // self.SHARE * 2:
                    break
                group.append(table)
                size += table.nbytes
            count = len(group)
            joined = None
            if count > 1:
                try:
                    with self._memory.reserve(2 * size):
                        joined = GpuTable.concat([_upload(table) for table in group])
                except MemoryError:
                    count = 1
            if joined is None:
                joined = _upload(group[0])
            del group, table
            self._waiting = self._waiting[count:]
            yield joined
            del joined

    def _move_to_ram(self):
        moved = [isinstance(table, GpuTable) for table in self._waiting]
        self._waiting = [
            piece
            for table in self._waiting
            for piece in (table.to_batches() if isinstance(table, GpuTable) else [table])
        ]
        return any(moved)

    def _order(self, table):
        columns, ways, nulls = [], [], []
        for key, way in self.sort_keys:
            column = table.column(key)
            if pa.types.is_floating(column.type):
                # Arrow는 큰 것부터 세울 때도 NaN을 뒤에, 빈 값을 그보다 더 뒤에 둔다.
                columns += [plc.unary.is_null(column.data), plc.unary.is_nan(column.data)]
                ways += [plc.types.Order.ASCENDING] * 2
                nulls += [plc.types.NullOrder.AFTER] * 2
            columns.append(column.data)
            down = way == "descending"
            ways.append(plc.types.Order.DESCENDING if down else plc.types.Order.ASCENDING)
            # libcudf는 큰 것부터 세울 때 빈 값의 자리도 뒤집는다.
            nulls.append(plc.types.NullOrder.BEFORE if down else plc.types.NullOrder.AFTER)
        return plc.sorting.stable_sorted_order(plc.Table(columns), ways, nulls)

    def _sorted(self, table):
        return _take(table, self._order(table))

    def _merged(self, part):
        size = part.table.nbytes

        def work():
            table = _upload(part.table)
            order = self._order(table)
            rows = table.num_rows
            first, last = 0, rows
            if part.low is not None or part.high is not None:
                low = -1 if part.low is None else part.low
                high = -1 if part.high is None else part.high
                places = cp.empty(2, cp.int64)
                numbers = GpuColumn(order, pa.int32()).values()
                bounds = cp.int64(rows), cp.int64(low), cp.int64(high)
                launch(KERNELS["find_two"], rows, numbers, *bounds, places)
                places = places.tolist()
                first = 0 if part.low is None else places[0] + 1
                last = rows if part.high is None else places[1] + 1
            [order] = plc.copying.slice(plc.Table([order]), [first, last])
            return _take(table, order.columns()[0])

        for need in (5 * size, None):
            try:
                with self._memory.reserve(need):
                    return work()
            except MemoryError:
                continue
        return _upload(self._on_cpu._merged(part))


def _take(table, order):
    taken = plc.copying.gather(table.plc(), order, plc.copying.OutOfBoundsPolicy.DONT_CHECK)
    return GpuTable.from_plc(taken, table.schema)


def _download(table):
    return pa.Table.from_batches(table.to_batches())


def _upload(table):
    if isinstance(table, GpuTable):
        return table
    if isinstance(table, pa.RecordBatch):
        return GpuTable.from_arrow(table)
    batches = [batch for batch in table.to_batches() if batch.num_rows]
    if not batches:
        return GpuTable.from_arrow(pa.RecordBatch.from_pylist([], schema=table.schema))
    tables = [GpuTable.from_arrow(batch) for batch in batches]
    return GpuTable.concat(tables) if len(tables) > 1 else tables[0]
