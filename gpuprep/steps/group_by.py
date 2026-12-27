"""같은 키를 가진 행끼리 묶어 계산하기."""

from itertools import chain

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from gpuprep import exact_sum, lists
from gpuprep.arrays import holds_many
from gpuprep.cells import boundaries, built, places
from gpuprep.errors import ExpressionError, UnknownColumnError
from gpuprep.evaluate import evaluate_all
from gpuprep.expr import Aggregate, is_number, outside_aggregates
from gpuprep.previous_rows import line_up, number_keys, same_bits
from gpuprep.ram import Held
from gpuprep.steps.holder import (
    ROW,
    Holder,
    check_key,
    emptied,
    gathered,
    one_chunk,
    to_batches,
)
from gpuprep.unfinished import Mark


class GroupBy(Holder):
    """같은 키를 가진 행을 묶는다.

    한 그룹의 행은 여러 청크에 흩어져 있을 수 있다. 청크마다 중간 결과를 구하고, 그
    중간 결과를 합친다. 평균은 청크별 평균을 다시 평균 내면 틀리므로 합계와 개수로
    나눠 들고 있다가 마지막에 나눈다. 중앙값처럼 나눠 구할 수 없는 것은 값을 모두 모아 둔다.

    결과는 그룹이 처음 나타난 순서로 나온다. Arrow의 순서는 청크를 어떻게 나눴는지에 따라
    달라지므로, 그룹마다 첫 행의 번호(FIRST_ROW)를 함께 들고 있다가 마지막에 정렬한다.

    메모리는 원본 크기가 아니라 그룹 수에 비례해서 쓴다. 그룹이 너무 많으면 중간 결과를 키의
    조각마다 나눠 디스크에 두고 조각마다 마무리한다.
    """

    # 중간 결과가 이만큼 쌓이기 전에는 합치지 않는다. 청크마다 합치면 그룹이 많을 때 느리다.
    MIN_ROWS_TO_MERGE = 1_000_000
    MOST_PARTIALS = 1000
    ROWS_AT_ONCE = 1 << 16
    # 그룹이 이보다 많으면 자리가 넉넉해도 조각으로 나눈다. 커다란 해시표 하나보다 CPU 캐시에
    # 들어가는 작은 것 여럿이 두 배 가까이 빠르다.
    MOST_ROWS_TOGETHER = 4_000_000

    # 자리별 합계에 한 번에 쓸 바이트. 넘으면 행을 나눠서 한다.
    MOST_FOR_SUMS = 256 * 1024 * 1024

    FIRST_ROW, ROWS = "\0first row", "\0rows"

    def __init__(self, keys, exprs, whole=False):
        """whole이면 표 전체가 한 그룹이다. 행이 없어도 결과는 한 행이다."""
        self.whole = whole
        self.keys = keys
        self.exprs = exprs
        # 같은 집계를 여러 식에서 써도 한 번만 계산한다.
        self.aggregates: dict[str, Aggregate] = {
            agg._place: agg for expr in exprs.values() for agg in expr._aggregates()
        }
        # 같은 값의 합계, 평균, 표준편차는 재료가 겹친다. 그래서 중간 결과는 집계가 아니라 집계할
        # 값마다 둔다. 값의 key마다 (중간 결과에서 쓸 이름, 식, 집계의 종류들).
        self.sources = {}
        for agg in self.aggregates.values():
            if agg._children:
                [operand] = agg._children
                new = f"\0{len(self.sources)}", operand, set()
                self.sources.setdefault(operand._expression_key, new)[2].add(agg.kind)
        for expr in exprs.values():
            loose = outside_aggregates(expr) - set(keys)
            if loose:
                raise ExpressionError(
                    f"그룹마다 {', '.join(sorted(loose))} 값이 여러 개라 하나를 고를 수 없습니다. "
                    f"mean(), max() 같은 집계를 붙여 주세요: {expr!r}"
                )

    def only(self, wanted):
        kept = {name: expr for name, expr in self.exprs.items() if name in wanted}
        return self if len(kept) == len(self.exprs) else GroupBy(self.keys, kept, self.whole)

    def needs(self, wanted):
        used = {name for expr in self.exprs.values() for name in expr._columns()}
        return set(self.keys) | used

    def as_json(self, known):
        made = {name: expr._as_json(known) for name, expr in self.exprs.items()}
        return {key: known.get(key) for key in self.keys} | made

    def run(self, batches):
        self._bounds = dict(self.place.state.get("bounds", {}))

        def partials():
            rows_read = self.place.state.get("rows_read", 0)
            # 청크마다 중간 결과 하나를 만든다. 작은 파일이 많을 때는 모아서 한 번에 한다.
            for table in gathered(batches, lambda size, rows: rows >= self.ROWS_AT_ONCE):
                if isinstance(table, Mark):
                    yield from self.place.add(table, rows_read=rows_read, bounds=dict(self._bounds))
                    continue
                for batch in to_batches(table):
                    yield from self._summaries(batch, rows_read)
                    rows_read += batch.num_rows
                    del batch
                del table

        yield from self.combine(partials())

    @property
    def was_on_disk(self):
        """이어 하는 일이 중간 결과를 디스크에 나눠 두던 중이었는지."""
        return not {"stores", "runs"}.isdisjoint(self.place.state)

    def combine(self, partials):
        """중간 결과들을 받아 최종 결과를 내보낸다."""
        self.done = 0
        if self.was_on_disk:
            yield from self._on_disk(partials)
            return
        with self.place.scratch(self.ram) as scratch:
            waiting = [scratch.load(kept) for kept in self.place.state.pop("waiting", [])]
            held = Held(self.ram.room, waiting)
            merged_rows = held.rows
            for item in partials:
                if isinstance(item, Mark):
                    if len(waiting) > 1:
                        waiting = [self._merge(waiting)]
                        held = Held(self.ram.room, waiting)
                        merged_rows = held.rows
                    yield from self.place.add(item, waiting=scratch.keep(waiting))
                    continue
                waiting.append(item)
                held.add(item)
                del item
                is_many = held.rows > max(2 * merged_rows, self.MIN_ROWS_TO_MERGE)
                if not (is_many or held.is_too_big() or held.count > self.MOST_PARTIALS):
                    continue
                # 합치는 것도 자리를 쓴다. 이미 합쳤던 것만으로 몫의 절반이면 더 합쳐 보지 않는다.
                if not Held(self.ram.room, waiting[:1]).is_too_big(share=2):
                    waiting = [self._merge(waiting)]
                    held = Held(self.ram.room, waiting)
                    merged_rows = held.rows
                if merged_rows > self.MOST_ROWS_TOGETHER or held.is_too_big(share=2):
                    yield from self._on_disk(chain(emptied(waiting), partials))
                    return
            self.done = 1
            yield self._finish(self._merge(waiting))

    def _on_disk(self, partials):
        with self.place.scratch(self.ram) as scratch:
            scattered = self._scattered(
                scratch, lambda table: [table[key] for key in self.keys], join=self._line_up_columns
            )
            [kept] = self.place.state.get("stores", [[]])
            scattered.restore(kept)
            # 전에 다 받았으면 앞 단계는 끝난 것이라 더 받지 않는다.
            for partial in () if "runs" in self.place.state else partials:
                if isinstance(partial, Mark):
                    yield from self.place.add(partial, stores=[scattered.keep()])
                    continue
                scattered.add(partial)
                del partial

            def work(tables):
                return [self._finish(self._merge(tables), numbered=True)] if tables else []

            yield from self._give_back(self.place, scratch, [scattered], work)

    def _summaries(self, batch, rows_before):
        """청크 하나의 중간 결과들. 소수의 크기가 제각각이면 자리가 많아져 행을 나눠서 한다."""
        try:
            yield self._summarize(batch, rows_before)
        except TooWide:
            half = batch.num_rows // 2
            yield from self._summaries(batch.slice(0, half), rows_before)
            yield from self._summaries(batch.slice(half), rows_before + half)

    def _summarize(self, batch, rows_before):
        """표 하나의 중간 결과. 묶는 기준 다음에 "값의 이름:부분"의 열이 온다."""
        for key in self.keys:
            if key not in batch.schema.names:
                raise UnknownColumnError.among(key, batch.schema.names)
            check_key(key, batch.schema.field(key).type)

        rows = self._count_up(rows_before, batch.num_rows)
        parts = {f"{self.FIRST_ROW}:min": (rows, "min")}
        if any(agg.kind == "count" for agg in self.aggregates.values()):
            parts[f"{self.ROWS}:count"] = rows, "count"
        # 자리별로 나눠 더할 소수들: 이름마다 (값, 제곱까지 구할지).
        exact = {}
        kept = {}  # 골라 두거나 모아 둘 값들
        operands = [operand for _, operand, _ in self.sources.values()]
        columns = self._evaluate(operands, batch)
        for (name, operand, kinds), values in zip(self.sources.values(), columns, strict=True):
            self._check_operand(operand, values.type, kinds)
            for kind in sorted(kinds & {"min", "max"}):
                if values.type in (pa.float32(), pa.float64()):
                    ordered = self._to_order(values, kind), kind
                    parts[f"{name}:{kind} {values.type}"] = ordered
                else:
                    parts[f"{name}:{kind}"] = values, kind
            kept |= {
                f"{name}:{part}": values for part in sorted({KEPT.get(k) for k in kinds} - {None})
            }
            if kinds <= {"min", "max", *KEPT}:
                continue
            parts[f"{name}:count"] = values, "count"
            is_float = pa.types.is_floating(values.type)
            if not is_float and not kinds.isdisjoint({"sum", "mean"}):
                if self._fits(name, values, batch.num_rows):
                    parts[f"{name}:sum"] = values, "sum"
                else:
                    for part, pieces in self._split_integers(values).items():
                        parts[f"{name}:{part}"] = pieces, "sum"
            squares = not kinds.isdisjoint(SPREADS)
            if squares and values.type in (pa.int64(), pa.uint64()):
                if max(map(abs, self._extremes(values))) > exact_sum.LARGEST_EXACT:
                    for limb, amounts in self._split_large(values).items():
                        parts[f"{name}:{limb}"] = amounts, "sum"
                    continue
            if is_float or squares:
                exact[name] = values, squares
        keys = {key: self._as_key(batch.column(key)) for key in self.keys}
        result = self._aggregate(keys, parts, exact)
        return self._with_kept(result, list(keys.values()), kept) if kept else result

    def _check_operand(self, operand, kind, kinds):
        shown = f"{operand!r}.{min(kinds)}()"
        if "n_unique" in kinds:
            check_key(repr(operand), kind)
        kinds = kinds - {"first", "last", "list", "n_unique"}
        if kinds and holds_many(kind):
            raise ExpressionError(
                f"칸에 값이 여럿이라 집계할 수 없습니다: {shown}. explode()로 항목마다 "
                "한 행으로 펼치거나, [0]처럼 하나를 골라 집계해 주세요."
            )
        adding = sorted(kinds - {"min", "max"})
        if adding and (pa.types.is_string(kind) or pa.types.is_binary(kind)):
            raise ExpressionError(
                f"글자로는 합계, 평균, 중앙값 등을 구할 수 없습니다: {operand!r}.{adding[0]}(). "
                "숫자가 적힌 글자면 .to_int()나 .to_float()로 먼저 바꿔 주세요."
            )
        for name in sorted(kinds & {*SPREADS, "quantile"}):
            if not is_number(kind):
                raise ExpressionError(
                    f"{kind}은(는) 숫자가 아니라 구할 수 없습니다: {operand!r}.{name}()"
                )

    def _count_up(self, first, rows):
        return pa.array(np.arange(first, first + rows, dtype=np.int64))

    def _evaluate(self, exprs, batch):
        return evaluate_all(exprs, batch)

    def _as_key(self, column):
        return same_bits(column)

    def _to_order(self, values, kind):
        return to_order(values, kind)

    def _extremes(self, values):
        found = pc.min_max(values).as_py()
        return found["min"] or 0, found["max"] or 0

    def _split_integers(self, values):
        return exact_sum.split_integers(values)

    def _split_large(self, values):
        found = exact_sum.split_large(values)
        return {limb: pa.array(amounts) for limb, amounts in found.items()}

    def _fits(self, name, values, rows):
        """이 표까지 그냥 더해도 합계가 64비트를 넘을 수 없는지. 넘을 수 있으면 나눠 더한다."""
        kind = values.type
        if pa.types.is_integer(kind) and kind.bit_width == 64:
            largest = max(map(abs, self._extremes(values)))
        elif pa.types.is_integer(kind) or pa.types.is_boolean(kind):
            largest = 2**kind.bit_width
        else:
            return True
        bound = self._bounds.get(name, 0) + rows * largest
        if bound >= 2**63:
            return False
        self._bounds[name] = bound
        return True

    def _merge(self, partials):
        """중간 결과 여러 개를 같은 모양의 하나로 합친다."""
        table = self._line_up_columns(partials)
        names = table.column_names[len(self.keys) :]
        kept = [name for name in names if part_of(name) in KEPT.values()]
        if kept:
            # 같은 그룹의 중간 결과는 첫 행의 순서가 곧 원래의 순서다.
            table = table.sort_by(f"{self.FIRST_ROW}:min")
        parts = {name: (table[name], merge_function(name)) for name in names if name not in kept}
        result = self._aggregate({key: table[key] for key in self.keys}, parts)
        if kept:
            keys = [one_chunk(table[key]) for key in self.keys]
            result = self._with_kept(result, keys, {n: one_chunk(table[n]) for n in kept}, True)
        return result

    def _line_up_columns(self, partials):
        """같은 열을 갖추게 해서 이어 붙이기만 한다."""
        types = {field.name: field.type for partial in partials for field in partial.schema}
        filled = []
        for partial in partials:
            # 합계를 나눈 자리는 청크에 있던 값에 따라 다르다. 없던 자리의 합은 0이다.
            zeros = pa.array(np.zeros(partial.num_rows, np.int64))
            present = partial.schema.names
            filled.append(
                pa.table(
                    {
                        name: partial[name] if name in present else zeros.cast(kind)
                        for name, kind in types.items()
                    }
                )
            )
        return pa.concat_tables(filled)

    def _aggregate(self, keys, parts, exact=None):
        columns = keys | {name: values for name, (values, _) in parts.items()}
        calls = [(name, function) for name, (_, function) in parts.items()]
        try:
            result = pa.table(columns).group_by(self.keys).aggregate(calls)
        except pa.ArrowException as error:
            names = ", ".join(map(repr, self.aggregates.values()))
            raise ExpressionError(f"이 자료형은 집계할 수 없습니다 ({names}): {error}") from error
        result = pa.table(
            {key: result[key] for key in self.keys}
            | {name: result[f"{name}_{function}"] for name, function in calls}
        )
        if exact:
            result = self._with_exact(result, list(keys.values()), exact)
        return result

    def _with_exact(self, result, keys, exact):
        """소수를 자리별로 나눠 더한 열들을 붙인다."""
        ids, groups = number_keys(keys)
        # 번호는 처음 나온 순서대로라서, 첫 행의 순서로 세우면 그룹이 서로 맞는다.
        result = result.sort_by(f"{self.FIRST_ROW}:min")
        for name, (values, squares) in exact.items():
            valid = values.is_valid().to_numpy(zero_copy_only=False)
            values = values.cast(pa.float64(), safe=False)
            numbers = pc.fill_null(values, 0.0).to_numpy(zero_copy_only=False)
            if len(numbers) > 1:
                if exact_sum.room_for(numbers, valid, groups) > self.MOST_FOR_SUMS:
                    raise TooWide
            for limb, amounts in exact_sum.totals(numbers, valid, ids, groups, squares).items():
                result = result.append_column(f"{name}:{limb}", pa.array(amounts))
        return result

    def _with_kept(self, result, keys, kept, merging=False):
        """그룹마다 골라 두거나 모아 둔 값의 열들을 붙인다. 행은 원래의 순서로 와야 한다."""
        order, starts = line_up(keys)
        begins = np.flatnonzero(starts)
        ends = np.append(begins, len(order))[1:]
        # line_up()도 처음 나온 순서라서, 첫 행의 순서로 세우면 그룹이 서로 맞는다.
        result = result.sort_by(f"{self.FIRST_ROW}:min")
        for name, values in kept.items():
            part = part_of(name)
            try:
                if part == "first":
                    values = values.take(pa.array(order[begins]))
                elif part == "last":
                    values = values.take(pa.array(order[ends - 1]))
                else:
                    values = self._collected(values, part, order, begins, ends, merging)
            except pa.ArrowInvalid as error:
                raise ExpressionError(
                    "모은 값이 너무 많아 한 번에 담을 수 없습니다. 21억 개, 글자는 2GB까지입니다. "
                    "list(), n_unique(), median(), quantile()이 값을 모읍니다."
                ) from error
            result = result.append_column(name, values)
        return result

    def _collected(self, values, part, order, begins, ends, merging):
        """그룹마다 값을 이어 담은 목록. part가 "unique"면 서로 다른 값만 하나씩 담는다."""
        if merging:
            values, at, sizes, _ = boundaries(values)
            sizes = sizes[order]
            order = places(at[order], sizes)
            sizes = np.add.reduceat(sizes, begins) if len(begins) else sizes
        else:
            sizes = ends - begins
        values = values.take(pa.array(order))
        if part == "unique":
            owner = np.repeat(np.arange(len(sizes)), sizes)
            numbers, _ = number_keys([pa.array(owner), values])
            # 번호는 처음 나온 순서대로라서, 처음 나온 값에서만 전보다 커진다.
            fresh = np.diff(np.maximum.accumulate(numbers), prepend=-1) > 0
            fresh &= values.is_valid().to_numpy(zero_copy_only=False)
            values = values.filter(pa.array(fresh))
            sizes = np.bincount(owner[fresh], minlength=len(sizes))
        return built(values, sizes, np.ones(len(sizes), bool))

    def _finish(self, table, numbered=False):
        if self.whole and not table.num_rows:
            counts = [name for name in table.column_names if name.endswith(":count")]
            row = dict.fromkeys(self.keys, True) | dict.fromkeys(counts, 0)
            table = pa.Table.from_pylist([row], schema=table.schema)
        table = table.sort_by(f"{self.FIRST_ROW}:min")
        columns = {key: one_chunk(table[key]) for key in self.keys}
        for name, agg in self.aggregates.items():
            parts = {
                part: one_chunk(table[column])
                for column, part in self._parts_of(agg, table.column_names)
            }
            columns[name] = self._final(agg, parts)

        groups = pa.record_batch(list(columns.values()), names=list(columns))
        output = [groups.column(key) for key in self.keys]
        output += evaluate_all(self.exprs.values(), groups)
        names = [*self.keys, *self.exprs]
        if numbered:
            output.append(one_chunk(table[f"{self.FIRST_ROW}:min"]))
            names.append(ROW)
        return pa.record_batch(output, names=names)

    def _final(self, agg, parts):
        """중간 결과의 부분들로 집계 하나를 마무리한다."""
        if agg.kind in ("count", "min", "max"):
            [(part, values)] = parts.items()
            _, _, kind = part.partition(" ")
            return from_order(values, agg.kind, kind) if kind else values
        if agg.kind in KEPT:
            return self._from_kept(agg, *parts.values())
        counts = parts.pop("count").to_numpy()
        if exact_sum.LOW in parts:
            total = self._whole_total(agg, parts, counts)
        elif "sum" in parts:
            total = parts["sum"]
        else:
            limbs = {part: values.to_numpy() for part, values in parts.items()}
            if agg.kind in SPREADS:
                root = agg.kind == "std"
                return pa.array(exact_sum.spread(limbs, counts, root), mask=counts < 2)
            total = pa.array(exact_sum.join(limbs, len(counts)), mask=counts == 0)
        if agg.kind == "mean":
            total = pc.divide(total.cast(pa.float64(), safe=False), pa.array(counts.astype(float)))
        return total

    def _from_kept(self, agg, values):
        if agg.kind in ("first", "last"):
            return values
        if agg.kind == "quantile":
            return lists.quantile(values, agg.at)
        items, _, sizes, _ = boundaries(values)
        if agg.kind == "n_unique":
            return pa.array(sizes)
        # 행이 하나도 없는 표 전체의 목록은 빈 값이 아니라 빈 목록이다.
        return built(items, sizes, np.ones(len(sizes), bool)) if values.null_count else values

    def _whole_total(self, agg, parts, counts):
        whole, number, fits = exact_sum.join_integers(parts)
        if agg.kind == "mean":
            return pa.array(number, mask=counts == 0)
        if not fits.all():
            raise ExpressionError(
                f"{agg!r}이(가) 너무 커서 64비트 정수에 담을 수 없습니다. 끝자리가 조금 달라져도 "
                f"되면 소수로 더해 주세요: ({agg._children[0]!r} * 1.0).sum()"
            )
        return pa.array(whole, mask=counts == 0)

    def _parts_of(self, agg, columns):
        """집계 하나를 이루는 (열 이름, 부분). 소수 합계의 자리 번호는 정수로 돌려준다."""
        if not agg._children:
            yield f"{self.ROWS}:count", "count"
            return
        source = self.sources[agg._children[0]._expression_key][0]
        found = {}
        for column in columns:
            owner, _, part = column.rpartition(":")
            if owner == source:
                found[part] = column
        if agg.kind in KEPT:
            wanted = [KEPT[agg.kind]]
        elif agg.kind in ("min", "max"):
            wanted = [part for part in found if part.partition(" ")[0] == agg.kind]
        elif agg.kind not in SPREADS and not WHOLE_PARTS.isdisjoint(found):
            # 정수의 표준편차도 함께 구하면 소수로 바꿔 더한 자리들도 있다.
            wanted = [part for part in found if part in WHOLE_PARTS or part == "count"]
        else:
            others = {"min", "max", *KEPT.values()} | WHOLE_PARTS
            wanted = [part for part in found if part.partition(" ")[0] not in others]
            if agg.kind not in SPREADS:
                wanted = [part for part in wanted if not part.startswith(exact_sum.SQUARE)]
        for part in wanted:
            yield found[part], int(part) if part.isdigit() else part


# 값을 더하지 않고 두는 집계와, 중간 결과에서 그 부분의 이름. 목록 하나를 여럿이 나눠 쓴다.
KEPT = {
    "first": "first",
    "last": "last",
    "list": "list",
    "quantile": "list",
    "n_unique": "unique",
}

SPREADS = {"std", "var"}

# 정수를 정수로 더한 부분들의 이름.
WHOLE_PARTS = {"sum", exact_sum.LOW, exact_sum.MIDDLE, exact_sum.HIGH}


class TooWide(Exception):
    """한 번에 나눠 더하기에는 소수들의 크기가 너무 제각각이다."""


def part_of(column):
    """중간 결과의 열이 어떤 부분인지. "이름:부분 자료형"에서 부분이다."""
    return column.rpartition(":")[2].partition(" ")[0]


def merge_function(column):
    """중간 결과를 합칠 때 쓰는 함수. 개수도 합칠 때는 더한다."""
    part = part_of(column)
    return part if part in ("min", "max") else "sum"


# 0.0과 -0.0은 크기가 같아서, 소수로 견주면 먼저 만난 쪽이 남는다. 청크 크기와 장치에 따라 답이
# 달라지지 않게, 소수의 순서와 같은 순서를 갖는 정수로 바꿔 견준다. 그러면 -0.0이 0.0보다 작다.
# NaN은 견줄 때 지도록 맨 끝의 정수로 둔다. GPU용은 gpu/columns.py에 있고 함께 고친다.
LAST = {"min": 2**63 - 1, "max": -(2**63)}


def to_order(values, kind):
    valid = values.is_valid().to_numpy(zero_copy_only=False)
    numbers = pc.fill_null(values.cast(pa.float64()), 0.0).to_numpy(zero_copy_only=False)
    bits = numbers.view(np.int64)
    bits = np.where(np.isnan(numbers), LAST[kind], bits ^ (bits >> 63 & LAST["min"]))
    return pa.array(bits, mask=~valid)


def from_order(values, kind, name):
    bits = pc.fill_null(values, 0).to_numpy(zero_copy_only=False)
    numbers = (bits ^ (bits >> 63 & LAST["min"])).view(np.float64)
    numbers = np.where(bits == LAST[kind], np.nan, numbers)
    numbers = numbers.astype(np.float32 if name == "float" else np.float64)
    return pa.array(numbers, mask=~values.is_valid().to_numpy(zero_copy_only=False))
