"""gpuprep.steps의 단계를 GPU에서 실행한다."""

import functools
from itertools import chain

import cupy as cp
import pyarrow as pa
import pylibcudf as plc

from gpuprep import steps
from gpuprep.arrays import is_array
from gpuprep.errors import GpuError
from gpuprep.expr import Column
from gpuprep.gpu import blocks, exact_sum, previous_rows
from gpuprep.gpu.columns import count_up, from_order, to_order
from gpuprep.gpu.expr import Evaluator
from gpuprep.gpu.fused import line_up as line_up_by_hash
from gpuprep.gpu.join import Join
from gpuprep.gpu.memory import FULL
from gpuprep.gpu.sort import Sort
from gpuprep.gpu.table import GpuColumn, GpuTable, NotOnGpu, data_type, in_ram, uploaded
from gpuprep.steps.group_by import KEPT, LAST, SPREADS, merge_function
from gpuprep.steps.holder import emptied, one_batch
from gpuprep.steps.row_by_row import rows_at_once
from gpuprep.steps.step import Stateful, Step
from gpuprep.unfinished import Mark

AGGREGATIONS = {
    "count": plc.aggregation.count,
    "sum": plc.aggregation.sum,
    "min": plc.aggregation.min,
    "max": plc.aggregation.max,
}

# 그림을 풀 때 한 번에 만들 결과의 바이트. 그림이 수천 장은 되어야 GPU가 쉬지 않는다.
MOST_ADDED = 512 * 1024 * 1024


class RowStep(Step):
    """행을 섞지 않아서 어디서 나눠 처리해도 되는 단계."""

    def __init__(self, step, memory):
        self._step = step
        self._memory = memory
        self._job = memory.job()
        self._evaluator = Evaluator()

    def run(self, tables):
        for table in tables:
            rows, added = table.num_rows, self._step.added_bytes()
            size = table.nbytes // max(rows, 1) + added
            at_once = rows_at_once(added, rows, min(self._memory.budget // 16, MOST_ADDED))
            parts = [table.rows(i, min(i + at_once, rows)) for i in range(0, max(rows, 1), at_once)]
            # 결과를 저장하는 동안 원래 표까지 붙들고 있으면 VRAM을 두 배로 쓴다.
            del table
            for part in emptied(parts):

                def work(first, last, table=part):
                    return self._apply(table.rows(first, last))

                rows = part.num_rows
                del part
                yield from self._job.fit(rows, work, size * rows)
                self._memory.used_cpu |= self._evaluator.used_cpu


class Filter(RowStep):
    def _apply(self, table):
        [keep] = self._evaluator.evaluate([self._step.condition], table)
        kept = plc.stream_compaction.apply_retention_mask(table.plc(), keep.data)
        return GpuTable.from_plc(kept, table.schema)


class Select(RowStep):
    def _apply(self, table):
        exprs = self._step.exprs
        columns = self._evaluator.evaluate(exprs.values(), table)
        return GpuTable(dict(zip(exprs, columns, strict=True)))


class WithColumns(RowStep):
    def _apply(self, table):
        exprs = self._step.exprs
        columns = self._evaluator.evaluate(exprs.values(), table)
        return GpuTable(table.columns | dict(zip(exprs, columns, strict=True)))


class Explode(RowStep):
    # libcudf의 표에 담을 수 있는 행의 수.
    MOST_ROWS = 2**31 - 1

    def _apply(self, table):
        name = self._step.name
        if is_array(table.schema.field(name).type):
            raise NotOnGpu(table.schema.field(name).type)
        if not table.num_rows:
            # 잘못된 열은 이미 걸러졌다. 빈 표에서는 자료형만 바뀐다.
            kind = table.schema.field(name).type.value_type
            return GpuTable(table.columns | {name: GpuColumn.from_arrow(pa.array([], kind))})
        items, _ = table.column(name).items()
        if items.data.size() + table.num_rows > self.MOST_ROWS:
            raise MemoryError  # 행을 나눠 다시 한다.
        place = table.schema.names.index(name)
        kinds = {field.name: field.type for field in table.schema} | {name: items.type}
        rows = plc.lists.explode_outer(table.plc(), place)
        return GpuTable.from_plc(rows, pa.schema(kinds.items()))


class NumberRows(Stateful):
    def __init__(self, step, memory):
        self._name = step.name

    def run(self, tables):
        rows = self.place.state.get("rows", 0)
        for table in tables:
            if isinstance(table, Mark):
                yield from self.place.add(table, rows=rows)
                continue
            numbers = count_up(rows, table.num_rows)
            rows += table.num_rows
            yield GpuTable(table.columns | {self._name: numbers})
            del table


class Head(Stateful):
    def __init__(self, step, memory):
        self._rows = step.rows

    def run(self, tables):
        left = self.place.state.get("left", self._rows)
        for table in tables:
            if isinstance(table, Mark):
                yield from self.place.add(table, left=left)
                continue
            rows = min(left, table.num_rows)
            left -= rows
            yield table.rows(0, rows)
            del table
            if not left:
                return


class Append(steps.Append):
    def __init__(self, step, memory):
        super().__init__(step.other)
        self.load = step.load
        self._memory = memory

    def run(self, tables):
        from gpuprep.gpu.engine import GpuEngine

        names = self.other.columns
        for table in tables:
            is_mark = isinstance(table, Mark)
            yield table if is_mark else GpuTable({name: table.column(name) for name in names})
            del table
        pieces = self.load(functools.partial(GpuEngine, memory=self._memory)) if self.load else ()
        for piece in pieces:
            for table in [piece] if isinstance(piece, GpuTable) else uploaded([piece]):
                yield GpuTable({name: table.column(name) for name in names})
                del table
            del piece


class Remember(steps.Remember):
    """같은 키를 찾아 모으는 일과 값을 옮기는 일만 다르다."""

    rows = previous_rows

    # 기억할 값이 상한의 이만큼보다 커지면 CPU가 이어받는다. 새 표와 함께 정렬하는 데 몇 배가 든다.
    SHARE = 8

    def __init__(self, step, memory):
        super().__init__(step.windows)
        self._on_cpu = step
        self._memory = memory
        self._job = memory.job()
        self._evaluator = Evaluator()

    def run(self, tables):
        self._remembered = {}
        tables = iter(tables)
        if self._on_cpu.was_on_disk:
            yield from uploaded(self._on_cpu._on_disk(in_ram(tables), {}, 0))
            return
        rows_before = self.place.state.get("rows", 0)
        with self.place.scratch(self._on_cpu.ram) as scratch:
            past = self._past(scratch)
            size = sum(batch.nbytes for batches in past.values() for batch in batches)
            # 더 큰 GPU에서 하던 일이면 기억하던 값이 여기에는 안 들어갈 수 있다.
            if size > self._memory.budget // self.SHARE:
                yield from uploaded(self._on_cpu._on_disk(in_ram(tables), past, rows_before))
                return
            for keys, [batch] in past.items():
                self._remembered[keys] = GpuTable.from_arrow(batch)
            yield from self._run(tables, rows_before, scratch)

    def _run(self, tables, rows_before, scratch):
        for table in tables:
            if isinstance(table, Mark):
                kept = [
                    pa.Table.from_batches(self._remembered[keys].to_batches())
                    for keys in self._remembered
                ]
                yield from self.place.add(table, rows=rows_before, memory=scratch.keep(kept))
                continue

            def work(first, last, table=table):
                return self._add(table.rows(first, last), self._remembered)

            rows, size = table.num_rows, table.nbytes
            finished = 0
            full = False
            try:
                for added in self._job.fit(rows, work, size):
                    # 여러 조각으로 나뉘었으면 다음 조각이 이 조각의 끝을 이어받는다.
                    result, self._remembered = added
                    self._memory.kept[self] = sum(t.nbytes for t in self._remembered.values())
                    finished += result.num_rows
                    del added
                    yield result
                    del result
            except GpuError as error:
                if str(error) != FULL:
                    raise
                full = True
            left = table.rows(finished, rows).to_batches() if finished < rows else []
            del table, work
            rows_before += finished
            if full or self._memory.kept.get(self, 0) > self._memory.budget // self.SHARE:
                past = {keys: table.to_batches() for keys, table in self._remembered.items()}
                self._remembered = {}
                self._memory.kept[self] = 0
                rest = chain(emptied(left), in_ram(tables))
                yield from uploaded(self._on_cpu._on_disk(rest, past, rows_before))
                return
        self._remembered = {}
        self._memory.kept[self] = 0

    @property
    def done(self):
        return self._on_cpu.done

    def _evaluate(self, exprs, table):
        return self._evaluator.evaluate(exprs, table)

    def _table(self, columns):
        return GpuTable(columns)

    def _stack(self, before, now):
        return {
            name: GpuColumn(
                plc.concatenate.concatenate([before.column(name).data, column.data]), column.type
            )
            for name, column in now.items()
        }

    def _valid(self, values):
        return values.valid()

    def _take(self, columns, rows):
        # libcudf에서 -1은 마지막 행이라는 뜻이다. 범위를 벗어난 번호만 빈 값이 된다.
        columns = list(columns)
        rows = previous_rows.replace_missing(rows, columns[0].data.size())
        taken = plc.copying.gather(
            plc.Table([column.data for column in columns]),
            GpuColumn.from_values(rows, pa.int64()).data,
            plc.copying.OutOfBoundsPolicy.NULLIFY,
        )
        return [
            GpuColumn(data, column.type)
            for data, column in zip(taken.columns(), columns, strict=True)
        ]

    def _line_up(self, keys):
        return line_up(keys)


def line_up(keys):
    """키가 같은 행끼리 모은 순서와, 새 키가 시작되는 자리."""
    if any(pa.types.is_floating(key.type) for key in keys):
        # Arrow는 0.0과 -0.0, NaN끼리를 다르게 묶는다.
        raise NotOnGpu(pa.float64())
    rows = keys[0].data.size()
    first = cp.zeros(rows, cp.bool_)
    if not rows:
        return cp.empty(0, cp.int64), first
    lined_up = line_up_by_hash(keys)
    if lined_up is not None:
        return lined_up
    numbers = GpuColumn.from_values(cp.arange(rows, dtype=cp.int64), pa.int64())
    grouped = plc.groupby.GroupBy(
        plc.Table([key.data for key in keys]), null_handling=plc.types.NullPolicy.INCLUDE
    )
    begins, _, lined = grouped.get_groups(plc.Table([numbers.data]))
    first[cp.asarray(begins[:-1])] = True
    # 묶음 안의 순서는 약속된 것이 아니므로 원래 순서로 다시 세운다.
    order = GpuColumn(lined.columns()[0], pa.int64()).values()
    order = cp.sort(cp.cumsum(first) * rows + order) % rows
    return order, first


class GroupBy(steps.GroupBy):
    """중간 결과의 모양이 CPU와 같아서, VRAM이 모자라면 RAM으로 내려 CPU에서 합칠 수 있다."""

    def __init__(self, step, memory):
        super().__init__(step.keys, step.exprs, step.whole)
        if any(not kinds.isdisjoint(KEPT) for _, _, kinds in self.sources.values()):
            raise NotOnGpu("값을 골라 두거나 모아 두는 집계")
        self._on_cpu = step
        self._evaluator = Evaluator()
        self._memory = memory
        self._job = memory.job()
        self._partials = []

    def run(self, tables):
        self._on_cpu.done = 0
        self._partials = []
        self._bounds = dict(self.place.state.get("bounds", {}))
        summaries = self._partials_of(tables)
        if self._on_cpu.was_on_disk:
            yield from uploaded(self._on_cpu.combine(_one_by_one(summaries)))
            return
        with self.place.scratch(self._on_cpu.ram) as scratch:
            # 여기서 꺼내지 않으면 CPU가 이어받을 때 한 번 더 읽는다.
            for kept in self.place.state.pop("waiting", []):
                self._partials.append(self._to_gpu(scratch.load(kept)))
            yield from self._run(summaries, scratch)

    def _run(self, summaries, scratch):
        self._memory.relief.append(self._move_to_ram)
        merged_rows = sum(partial.num_rows for partial in self._partials)
        for partials in summaries:
            if isinstance(partials, Mark):
                if self._partials:
                    self._merge_partials()
                kept = scratch.keep(list(map(_to_ram, self._partials)))
                yield from self.place.add(partials, waiting=kept)
                continue
            self._partials += partials
            del partials
            self._memory.kept[self] = sum(
                partial.nbytes for partial in self._partials if isinstance(partial, GpuTable)
            )
            rows = sum(partial.num_rows for partial in self._partials)
            if rows > max(2 * merged_rows, self.MIN_ROWS_TO_MERGE):
                if not self._merge_partials():
                    break
                merged_rows = self._partials[0].num_rows
        else:
            if self._merge_partials() and not self._ends_on_cpu():
                try:
                    with self._memory.reserve():
                        result = self._finish(self._partials[0])
                except (MemoryError, NotOnGpu):
                    pass
                else:
                    self._partials = []
                    self._memory.kept[self] = 0
                    self._on_cpu.done = 1
                    yield result
                    return
        # VRAM에 다 들어가지 않거나, 정수 합계가 64비트를 넘을 수 있거나, 마무리하는 식을 GPU가
        # 계산하지 못한다. 여기서부터 합치는 일은 CPU가 이어받고, GPU는 요약만 한다.
        self._move_to_ram()
        waiting, self._partials = self._partials, []
        self._memory.kept[self] = 0
        rest = _one_by_one(summaries)
        yield from uploaded(self._on_cpu.combine(chain(emptied(waiting), rest)))

    def _to_gpu(self, partial):
        """이어 할 때 남겨 둔 중간 결과를 올린다. 자리가 없으면 RAM에 둔 채로 CPU가 합친다."""
        try:
            with self._memory.reserve(partial.nbytes):
                return GpuTable.from_arrow(one_batch(partial))
        except MemoryError:
            return partial

    @property
    def done(self):
        return self._on_cpu.done

    def _partials_of(self, tables):
        """표마다 중간 결과의 목록."""
        rows_read = self.place.state.get("rows_read", 0)
        for table in tables:
            if isinstance(table, Mark):
                yield from self.place.add(table, rows_read=rows_read, bounds=dict(self._bounds))
                continue

            def summarize(first, last, table=table, before=rows_read):
                return self._summarize(table.rows(first, last), before + first)

            rows, size = table.num_rows, table.nbytes
            partials = list(self._job.fit(rows, summarize, size))
            rows_read += rows
            del table, summarize
            yield partials
            del partials

    def _ends_on_cpu(self):
        """마무리하는 코드가 CPU에만 있는지. 표준편차, 행이 없는 표 전체, 나눠 더한 정수 합계다."""
        if any(agg.kind in SPREADS for agg in self.aggregates.values()):
            return True
        if self.whole and not self._partials[0].num_rows:
            return True
        return any(name.endswith(f":{exact_sum.LOW}") for name in self._partials[0].columns)

    def _move_to_ram(self):
        moved = [isinstance(partial, GpuTable) for partial in self._partials]
        for i, partial in enumerate(self._partials):
            self._partials[i] = _to_ram(partial)
        return any(moved)

    def _merge_partials(self):
        """GPU에서 하나로 합쳤으면 True."""
        if not all(isinstance(partial, GpuTable) for partial in self._partials):
            return False
        try:
            with self._memory.reserve():
                self._partials = [self._merge(self._partials)]
        except MemoryError:
            return False
        return isinstance(self._partials[0], GpuTable)

    # 아래는 CPU용 _summarize()가 부르는 것이다. 무엇을 구할지는 장치와 상관이 없다.

    def _count_up(self, first, rows):
        return count_up(first, rows)

    def _evaluate(self, exprs, table):
        return self._evaluator.evaluate(exprs, table)

    def _as_key(self, column):
        if pa.types.is_floating(column.type):
            # 0.0과 -0.0, 부호가 다른 NaN을 같은 키로 맞추는 일은 CPU에 맡긴다.
            raise NotOnGpu(column.type)
        return column

    def _to_order(self, values, kind):
        return to_order(values, LAST[kind])

    def _extremes(self, values):
        smallest, largest = (s.to_arrow().as_py() for s in plc.reduce.minmax(values.data))
        return smallest or 0, largest or 0

    def _split_integers(self, values):
        return exact_sum.split_integers(values)

    def _split_large(self, values):
        return exact_sum.split_large(values)

    def _merge(self, partials):
        if len(partials) == 1:
            return partials[0]
        names = list(dict.fromkeys(name for p in partials for name in p.columns))
        types = {name: column.type for p in partials for name, column in p.columns.items()}
        filled = []
        for partial in partials:
            zeros = cp.zeros(partial.num_rows, cp.int64)
            filled.append(
                GpuTable(
                    {
                        # 0은 부호가 있든 없든 비트가 같다.
                        name: partial.columns.get(name) or GpuColumn.from_values(zeros, types[name])
                        for name in names
                    }
                )
            )
        joined = plc.concatenate.concatenate([table.plc() for table in filled])
        table = GpuTable.from_plc(joined, pa.schema([(name, types[name]) for name in names]))
        parts = {
            name: (table.column(name), merge_function(name)) for name in names[len(self.keys) :]
        }
        return self._aggregate({key: table.column(key) for key in self.keys}, parts)

    def _aggregate(self, keys, parts, exact=None):
        for name, (values, squares) in (exact or {}).items():
            if not pa.types.is_floating(values.type):
                [values] = self._evaluate([Column("0").to_float()], GpuTable({"0": values}))
            for limb, amounts in exact_sum.split(values, squares).items():
                parts[f"{name}:{limb}"] = amounts, "sum"
        requests, results = [], []
        for name, (values, function) in parts.items():
            data, kind = values.data, values.type
            if function == "count":
                kind = pa.int64()
            elif function == "sum":
                if pa.types.is_signed_integer(kind):
                    kind = pa.int64()
                elif pa.types.is_unsigned_integer(kind) or kind == pa.bool_():
                    kind = pa.uint64()
                else:
                    raise NotOnGpu(kind)
                if kind != values.type:
                    data = plc.unary.cast(data, data_type(kind))
            requests.append(plc.groupby.GroupByRequest(data, [AGGREGATIONS[function]()]))
            results.append((name, kind))

        grouped = plc.groupby.GroupBy(
            plc.Table([key.data for key in keys.values()]),
            null_handling=plc.types.NullPolicy.INCLUDE,
        )
        unique, totals = grouped.aggregate(requests)
        columns = {
            name: GpuColumn(column, key.type)
            for (name, key), column in zip(keys.items(), unique.columns(), strict=True)
        }
        for (name, kind), total in zip(results, totals, strict=True):
            column = total.columns()[0]
            if column.type() != data_type(kind):
                column = plc.unary.cast(column, data_type(kind))
            columns[name] = GpuColumn(column, kind)
        return GpuTable(columns)

    def _finish(self, table):
        order = plc.sorting.sort_by_key(
            table.plc(),
            plc.Table([table.column(f"{self.FIRST_ROW}:min").data]),
            [plc.types.Order.ASCENDING],
            [plc.types.NullOrder.AFTER],
        )
        table = GpuTable.from_plc(order, table.schema)
        columns = {key: table.column(key) for key in self.keys}
        for name, agg in self.aggregates.items():
            parts = {
                part: table.column(column)
                for column, part in self._parts_of(agg, table.schema.names)
            }
            columns[name] = self._final(agg, parts)

        groups = GpuTable(columns)
        outputs = self._evaluator.evaluate(self.exprs.values(), groups)
        return GpuTable(
            {key: groups.column(key) for key in self.keys}
            | dict(zip(self.exprs, outputs, strict=True))
        )

    def _final(self, agg, parts):
        if agg.kind in ("count", "min", "max"):
            [(part, values)] = parts.items()
            _, _, kind = part.partition(" ")
            if not kind:
                return values
            kind = pa.float32() if kind == "float" else pa.float64()
            return from_order(values, LAST[agg.kind], kind)
        count = parts.pop("count")
        total = parts["sum"] if "sum" in parts else exact_sum.join(parts, count)
        if agg.kind == "sum":
            return total
        if total.type == pa.uint64():
            total = GpuColumn(plc.unary.cast(total.data, data_type(pa.float64())), pa.float64())
        [mean] = self._evaluate([Column("0") / Column("1")], GpuTable({"0": total, "1": count}))
        return mean


def _one_by_one(summaries):
    for partials in summaries:
        yield from [partials] if isinstance(partials, Mark) else map(_to_ram, partials)


def _to_ram(partial):
    if isinstance(partial, GpuTable):
        return pa.Table.from_batches(partial.to_batches())
    return partial


ON_GPU = {
    steps.Blocks: blocks.Blocks,
    steps.Explode: Explode,
    steps.Filter: Filter,
    steps.Head: Head,
    steps.Append: Append,
    steps.NumberRows: NumberRows,
    steps.Select: Select,
    steps.WithColumns: WithColumns,
    steps.Remember: Remember,
    steps.GroupBy: GroupBy,
    steps.Sort: Sort,
    steps.Join: Join,
}
