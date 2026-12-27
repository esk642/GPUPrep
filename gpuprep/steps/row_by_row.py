"""청크 하나만 보고 끝낼 수 있는 단계."""

import numpy as np
import pyarrow as pa

from gpuprep import lists
from gpuprep.arrays import holds_many, item_type
from gpuprep.errors import ExpressionError, UnknownColumnError
from gpuprep.evaluate import evaluate, evaluate_all
from gpuprep.steps.step import Stateful, Step, in_parts
from gpuprep.unfinished import Mark

# 그림을 풀면 원래보다 수십 배 커질 수 있다. 결과가 이만큼씩 되게 행을 나눠 계산한다.
BYTES_AT_ONCE = 64 * 1024 * 1024


def rows_at_once(added, rows, most):
    """행마다 added바이트가 새로 생기는 계산을 한 번에 몇 행씩 할지."""
    return max(most // added, 1) if added else max(rows, 1)


class RowByRow(Step):
    """행마다 식을 계산하는 단계."""

    def _exprs(self):
        return []

    def added_bytes(self):
        return sum(expr._added_bytes() for expr in self._exprs())

    def is_faster_on_cpu(self):
        return any(expr._is_faster_on_cpu() for expr in self._exprs())

    def _pieces(self, batches):
        growing = [part for expr in self._exprs() for part in expr._parts() if part._new_bytes()]
        for batch in batches:
            if not growing:
                yield batch
                continue
            # 소리는 풀면 몇 배가 되는지가 파일마다 크게 달라서, 이번 행들의 크기로 나눈다.
            sizes = sum(part._new_bytes(evaluate(part._children[0], batch)) for part in growing)
            ends = np.cumsum(np.broadcast_to(np.int64(sizes), batch.num_rows))
            edges = np.flatnonzero(np.diff(ends // BYTES_AT_ONCE)) + 1
            edges = [0, *edges.tolist(), batch.num_rows]
            for first, last in zip(edges[:-1], edges[1:], strict=True):
                yield batch.slice(first, last - first)
            del batch


class Filter(RowByRow):
    def __init__(self, condition):
        self.condition = condition

    def _exprs(self):
        return [self.condition]

    def needs(self, wanted):
        return wanted | self.condition._columns()

    def run(self, batches):
        for batch in self._pieces(batches):
            keep = evaluate(self.condition, batch)
            if not pa.types.is_boolean(keep.type):
                hint = ""
                if holds_many(keep.type) and item_type(keep.type) == pa.bool_():
                    hint = (
                        ". 지금은 칸에 든 값마다 참/거짓이 나옵니다. 하나라도 참인지는 뒤에 "
                        ".contains(True)를 붙이면 됩니다"
                    )
                raise ExpressionError(
                    f"filter에는 참/거짓이 나오는 조건이 필요합니다: {self.condition!r}{hint}"
                )
            yield batch.filter(keep)


class NumberRows(Stateful):
    """0부터 차례대로 센 번호를 name 열에 붙인다."""

    def __init__(self, name):
        self.name = name

    def only(self, wanted):
        return self if self.name in wanted else None

    def needs(self, wanted):
        return wanted - {self.name}

    def run(self, batches):
        rows = self.place.state.get("rows", 0)
        for batch in batches:
            if isinstance(batch, Mark):
                yield from self.place.add(batch, rows=rows)
                continue
            numbers = pa.array(np.arange(rows, rows + batch.num_rows))
            rows += batch.num_rows
            yield batch.append_column(self.name, numbers)


class Computed(RowByRow):
    """식으로 열을 만드는 단계."""

    def __init__(self, exprs):
        self.exprs = exprs

    def _exprs(self):
        return self.exprs.values()

    def only(self, wanted):
        kept = {name: expr for name, expr in self.exprs.items() if name in wanted}
        return type(self)(kept) if kept else None

    def needs(self, wanted):
        return {name for expr in self.exprs.values() for name in expr._columns()}

    def as_json(self, known):
        return {name: expr._as_json(known) for name, expr in self.exprs.items()}


class Select(Computed):
    """이 열들만 남긴다."""

    def run(self, batches):
        for batch in self._pieces(batches):
            columns = evaluate_all(self.exprs.values(), batch)
            yield pa.record_batch(columns, names=list(self.exprs))


class WithColumns(Computed):
    """있던 열은 그대로 두고 더하거나 바꾼다."""

    def needs(self, wanted):
        return (wanted - set(self.exprs)) | super().needs(wanted)

    def as_json(self, known):
        return known | super().as_json(known)

    def run(self, batches):
        for batch in self._pieces(batches):
            columns = dict(zip(batch.schema.names, batch.columns, strict=True))
            made = evaluate_all(self.exprs.values(), batch)
            columns |= dict(zip(self.exprs, made, strict=True))
            yield pa.record_batch(list(columns.values()), names=list(columns))


class Head(Stateful):
    """앞의 rows행만. 다 받으면 더 받지 않아서, 읽는 일도 거기서 멈춘다."""

    def __init__(self, rows):
        self.rows = rows

    def run(self, batches):
        left = self.place.state.get("left", self.rows)
        for batch in batches:
            if isinstance(batch, Mark):
                yield from self.place.add(batch, left=left)
                continue
            yield batch.slice(0, left)
            left -= min(left, batch.num_rows)
            if not left:
                return


class Explode(Step):
    """목록의 항목마다 한 행을 만든다. 비었거나 빈 값인 목록도 한 행이고 그 자리는 빈 값이다."""

    # 나머지 열은 항목의 수만큼 되풀이된다. 긴 글 옆에 긴 목록이 있으면 원래의 몇백 배가 될 수 있다.
    BYTES_AT_ONCE = BYTES_AT_ONCE

    def __init__(self, name):
        self.name = name

    def needs(self, wanted):
        return wanted | {self.name}

    def run(self, batches):
        for batch in batches:
            if self.name not in batch.schema.names:
                raise UnknownColumnError.among(self.name, batch.schema.names)
            kind = batch.schema.field(self.name).type
            if not holds_many(kind):
                raise ExpressionError(
                    f"{self.name!r} 열은 목록이 아니라 {kind}이라서 펼칠 수 없습니다. "
                    f'글자를 나누려면 {self.name}=col("{self.name}").split(",")로 먼저 바꿔 주세요.'
                )
            rows, places, items = lists.exploded(batch.column(self.name))

            def work(first, last, batch=batch, rows=rows, places=places, items=items):
                taken = pa.array(rows[first:last])
                columns = [
                    items.take(places[first:last]) if name == self.name else column.take(taken)
                    for name, column in zip(batch.schema.names, batch.columns, strict=True)
                ]
                return pa.record_batch(columns, names=batch.schema.names)

            at_once = self.BYTES_AT_ONCE * batch.num_rows // max(batch.nbytes, 1) + 1
            yield from in_parts(len(rows), at_once, work)
