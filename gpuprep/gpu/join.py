"""gpuprep.steps.Join을 GPU에서 실행한다. 행의 순서까지 CPU와 같아야 한다."""

from functools import partial
from itertools import chain

import cupy as cp
import pyarrow as pa
import pylibcudf as plc

from gpuprep import steps
from gpuprep.gpu.columns import count_up, running_total
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.previous_rows import replace_missing
from gpuprep.gpu.table import GpuColumn, GpuTable, data_type
from gpuprep.steps.holder import emptied
from gpuprep.steps.join import key_types
from gpuprep.unfinished import Mark

KERNELS = Kernels(r"""
typedef long long i64;
#define THREAD ((i64)blockIdx.x * blockDim.x + threadIdx.x)

extern "C" __global__ void place_ids(const int *rows, const int *ids, i64 count, i64 *out) {
    if (THREAD < count) out[rows[THREAD]] = ids[THREAD];
}
// 이쪽 행마다 짝이 몇 개인지. begins에는 키마다 시작하는 자리가 있고 맨 뒤는 전체 행 수다.
extern "C" __global__ void count_pairs(
    const i64 *ids, const i64 *begins, i64 rows, int keep_all, i64 *out)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    const i64 id = ids[row];
    out[row] = id < 0 ? keep_all : begins[id + 1] - begins[id];
}
extern "C" __global__ void write_pairs(
    const i64 *ids, const i64 *begins, const i64 *order, const i64 *ends, i64 rows,
    i64 *mine, i64 *others)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    i64 at = row ? ends[row - 1] : 0;
    for (i64 nth = 0; at < ends[row]; ++at, ++nth) {
        mine[at] = row;
        others[at] = ids[row] < 0 ? -1 : order[begins[ids[row]] + nth];
    }
}
extern "C" __global__ void close_begins(const i64 *begins, i64 count, i64 rows, i64 *out) {
    if (THREAD <= count) out[THREAD] = THREAD < count ? begins[THREAD] : rows;
}
""")

# 결과가 이보다 길어지면 나눠서 만든다. libcudf의 표 하나에는 21억 행까지만 들어간다.
MOST_ROWS = 200_000_000


class Join(steps.Join):
    # 붙일 표가 상한의 이만큼보다 크면 RAM에 두고 CPU로 찾는다.
    SHARE = 4

    def __init__(self, step, memory):
        super().__init__(step.other, step.on, step.how, step.once)
        self.load = step.load
        self.ram = step.ram
        self._on_cpu = step
        self._memory = memory
        self._job = memory.job()

    def run(self, tables):
        if self._on_cpu.was_on_disk:
            yield from self._run_on_cpu(tables)
            return
        right = None
        for table in tables:
            if isinstance(table, Mark):
                yield table
                continue
            if not table.num_rows:
                # GPU에 담을 수 없는 열이 붙으면 여기서 드러난다.
                yield GpuTable.from_arrow(self._empty(table.schema))
                continue
            if right is None:
                right = self._load_right()
                if not isinstance(right, GpuTable):
                    self._on_cpu.load = lambda _, right=right: right
                    first, table = table.to_batches(), None
                    yield from self._run_on_cpu(tables, first)
                    return
                index = Index(right, self.on, table.schema)
                added = [name for name in right.schema.names if name not in self.on]
                right = GpuTable({name: right.column(name) for name in added}) if added else None
                kept = right.nbytes if right else 0
                self._memory.kept[self] = kept + index.nbytes
                right = right or ()

            def work(first, last, table=table, right=right, index=index):
                return self._join(table.rows(first, last), right, index)

            rows, size = table.num_rows, table.nbytes
            del table
            yield from self._job.fit(rows, work, size)
        self._memory.kept[self] = 0

    def _load_right(self):
        """붙일 표. GPU에 두기에 너무 크면 RAM으로 내린 조각들을 차례로 준다."""
        from gpuprep.gpu.engine import GpuEngine

        limit = self._memory.budget // self.SHARE
        pieces, size = [], 0
        in_ram = False

        def leave():
            nonlocal pieces, in_ram
            moved = any(isinstance(piece, GpuTable) for piece in pieces)
            pieces = [batch for piece in pieces for batch in _to_ram(piece)]
            in_ram = True
            return moved

        self._memory.relief.append(leave)
        try:
            coming = iter(self.load(partial(GpuEngine, memory=self._memory)))
            for piece in coming:
                size += piece.nbytes
                pieces.append(piece)
                del piece
                if in_ram or size > limit:
                    leave()
                    break
                self._memory.kept[self] = size
            if not in_ram:
                pieces = [
                    piece if isinstance(piece, GpuTable) else GpuTable.from_arrow(piece)
                    for piece in pieces
                ]
                try:
                    with self._memory.reserve():
                        return GpuTable.concat(pieces) if len(pieces) > 1 else pieces[0]
                except MemoryError:
                    leave()
        finally:
            self._memory.relief.remove(leave)
        self._memory.kept[self] = 0
        return chain(emptied(pieces), (batch for piece in coming for batch in _to_ram(piece)))

    def _run_on_cpu(self, tables, first=()):
        def batches():
            yield from emptied(first)
            for table in tables:
                yield from [table] if isinstance(table, Mark) else table.to_batches()

        for batch in self._on_cpu.run(batches()):
            yield batch if isinstance(batch, Mark) else GpuTable.from_arrow(batch)

    @property
    def done(self):
        return self._on_cpu.done

    def _join(self, left, right, index):
        rows = left.num_rows
        ids = index.find(left)
        counts = cp.empty(rows, cp.int64)
        keep_all = cp.int32(self.how == "left")
        launch(KERNELS["count_pairs"], rows, ids, index.begins, cp.int64(rows), keep_all, counts)
        ends = running_total(counts)
        total = int(ends[-1])
        if total > MOST_ROWS and rows > 1:
            raise MemoryError("짝이 너무 많다")  # Job이 이쪽 행을 나눠서 다시 부른다.
        if not total:
            return GpuTable.from_arrow(self._empty(left.schema))
        mine, others = cp.empty(total, cp.int64), cp.empty(total, cp.int64)
        launch(
            KERNELS["write_pairs"],
            rows,
            *(ids, index.begins, index.order, ends, cp.int64(rows), mine, others),
        )
        del ids, counts, ends
        joined = _take(left, mine, plc.copying.OutOfBoundsPolicy.DONT_CHECK).columns
        if right:
            others = replace_missing(others, max(right.num_rows, 1))
            joined |= _take(right, others, plc.copying.OutOfBoundsPolicy.NULLIFY).columns
        return GpuTable(joined)


class Index:
    """붙일 표에서 키마다 어느 행들이 있는지."""

    def __init__(self, table, on, left_schema):
        from gpuprep.gpu.steps import line_up

        self._on = on
        self._types = key_types(left_schema, table.schema, on)
        keys = self._keys(table)
        self.order, first = line_up(keys)
        rows = len(self.order)
        heads = plc.stream_compaction.apply_retention_mask(
            plc.Table([GpuColumn.from_values(self.order, pa.int64()).data, count_up(0, rows).data]),
            GpuColumn.from_values(first, pa.bool_()).data,
        )
        firsts, begins = heads.columns()
        self._unique = plc.copying.gather(
            plc.Table([key.data for key in keys]),
            firsts,
            plc.copying.OutOfBoundsPolicy.DONT_CHECK,
        )
        count = begins.size()
        self.begins = cp.empty(count + 1, cp.int64)
        begins = GpuColumn(begins, pa.int64()).values()
        shape = cp.int64(count), cp.int64(rows)
        launch(KERNELS["close_begins"], count + 1, begins, *shape, self.begins)
        self.nbytes = self.order.nbytes + self.begins.nbytes
        self.nbytes += sum(column.device_buffer_size() for column in self._unique.columns())

    def _keys(self, table):
        keys = []
        for name, kind in zip(self._on, self._types, strict=True):
            column = table.column(name)
            if column.type != kind:
                column = GpuColumn(plc.unary.cast(column.data, data_type(kind)), kind)
            keys.append(column)
        return keys

    def find(self, table):
        """행마다 키의 번호. 없으면 -1."""
        rows, ids = plc.join.inner_join(
            plc.Table([key.data for key in self._keys(table)]),
            self._unique,
            plc.types.NullEquality.UNEQUAL,
        )
        found = cp.empty(table.num_rows, cp.int64)
        found.data.memset(0xFF, found.nbytes)
        count = rows.size()
        rows, ids = (GpuColumn(column, pa.int32()).values() for column in (rows, ids))
        launch(KERNELS["place_ids"], count, rows, ids, cp.int64(count), found)
        return found


def _take(table, rows, policy):
    rows = GpuColumn.from_values(rows, pa.int64()).data
    return GpuTable.from_plc(plc.copying.gather(table.plc(), rows, policy), table.schema)


def _to_ram(piece):
    return piece.to_batches() if isinstance(piece, GpuTable) else [piece]
