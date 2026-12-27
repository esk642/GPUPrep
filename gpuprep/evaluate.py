"""식들을 CPU에서 계산한다. GPU용은 gpu/expr.py에 있다.

식은 재료의 값으로 자기 값을 구하는 법만 안다(expr.py). 여기서는 재료부터 차례로 구한다. 여러 식에
든 같은 부분은 한 번만 구하고, 다 쓴 것은 바로 내려놓는다.

값마다 하는 계산이 목록이나 배열을 만나면 칸을 열어 안에 든 값에 그대로 한다(cells.py). 이런 계산은
이어지는 데까지 미뤄 두었다가(Later) 행을 조금씩 나눠 한꺼번에 한다. 하나씩 끝까지 하면 그림을
255로 나누는 동안에만 원래의 여덟 배가 되는 중간 결과가 생긴다.
"""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from gpuprep.cells import Many, closed, count_values, lined_up, repeated
from gpuprep.errors import ExpressionError
from gpuprep.expr import HIDDEN, Given

# 칸을 열어 계산할 때 한 번에 볼 값의 수. 많으면 중간 결과가 CPU 캐시에 들어가지 않는다.
VALUES_AT_ONCE = 1 << 20


def evaluate(expr, batch):
    """식을 계산해 batch와 길이가 같은 열로 돌려준다."""
    return evaluate_all([expr], batch)[0]


def evaluate_all(exprs, batch):
    """식마다 batch와 길이가 같은 열을 만들어 차례대로 돌려준다."""
    exprs = list(exprs)
    parts = {part._expression_key: part for expr in exprs for part in expr._parts()}
    uses = Counter(expr._expression_key for expr in exprs)
    uses.update(child._expression_key for part in parts.values() for child in _inputs(part))
    found = {}

    def take(key):
        uses[key] -= 1
        return found[key] if uses[key] else found.pop(key)

    results = []
    for expr in exprs:
        try:
            for part in expr._parts():
                if part._expression_key in parts:
                    del parts[part._expression_key]  # 이 뒤에 또 나와도 다시 구하지 않는다.
                    found[part._expression_key] = _value(
                        part, [take(c._expression_key) for c in _inputs(part)], batch
                    )
            result = _finished(take(expr._expression_key))
        except (pa.ArrowException, TypeError) as error:
            raise cannot_evaluate(expr, batch.schema, error) from error
        scalar = isinstance(result, pa.Scalar)
        results.append(repeated(result, batch.num_rows) if scalar else result)
    return results


def constant(expr):
    """표가 필요 없는 식의 값."""
    values = {}
    for part in expr._parts():
        values[part._expression_key] = _value(
            part, [values[child._expression_key] for child in part._children], None
        )
    return values[expr._expression_key]


def types_of(exprs, schema):
    """식과 그 안에 든 것마다의 자료형. 행이 없는 표로 계산해 본다."""
    empty = pa.RecordBatch.from_pylist([], schema=schema)
    values = {}
    for expr in exprs:
        for part in expr._parts():
            if part._expression_key not in values:
                inputs = [values[child._expression_key] for child in _inputs(part)]
                values[part._expression_key] = _value(part, inputs, empty)
    return {key: value.type for key, value in values.items()}


def cannot_evaluate(expr, schema, error):
    used = {}
    for part in expr._parts():
        if isinstance(part, Given) and part._place in schema.names:
            name = repr(part) if part._place.startswith(HIDDEN) else part._place
            used[name] = schema.field(part._place).type
    types = ", ".join(f"{name}={kind}" for name, kind in sorted(used.items()))
    return ExpressionError(f"{expr!r}을(를) 계산할 수 없습니다 ({types}): {error}")


def _inputs(part):
    """먼저 구해야 하는 식들. 열에서 바로 읽는 것은 없다."""
    return () if isinstance(part, Given) else part._children


def _value(part, values, batch):
    if isinstance(part, Given):
        return part._read(batch)
    if values and all(isinstance(value, pa.Scalar) for value in values):
        # 상수끼리의 계산. 열을 다루는 법만 있으면 되도록 한 행짜리 열로 바꾼다.
        return closed(_over_cells(part, [repeated(value, 1) for value in values]))[0]
    if part._spreads(values):
        none = [value.none if isinstance(value, Later) else _no_rows(value) for value in values]
        return Later(part, values, _over_cells(part, none))
    return part._calculate(*map(_finished, values))


@dataclass
class Later:
    """칸을 열어서 할 계산. 재료도 Later일 수 있다."""

    part: object
    values: list
    none: Many  # 행이 없을 때의 결과. 자료형을 미리 안다.

    @property
    def type(self):
        return self.none.type


def _finished(value):
    """미뤄 둔 계산이면 한다. 재료의 행을 나눠, 나눈 것마다 끝까지 계산한다."""
    if not isinstance(value, Later):
        return value
    columns, waiting = [], [value]
    while waiting:
        for one in waiting.pop().values:
            if isinstance(one, Later):
                waiting.append(one)
            elif not isinstance(one, pa.Scalar):
                columns.append(one)
    rows = len(columns[0])
    count = max(min(max(map(count_values, columns)) // VALUES_AT_ONCE, rows), 1)
    edges = np.linspace(0, rows, count + 1, dtype=np.int64).tolist()
    pieces = [_over_rows(value, a, b) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    return pieces[0] if count == 1 else pa.concat_arrays(pieces)


def _over_rows(value, begin, end):
    made = {}

    def run(one):
        if isinstance(one, pa.Scalar):
            return one
        if id(one) not in made:
            if isinstance(one, Later):
                made[id(one)] = _over_cells(one.part, list(map(run, one.values)))
            else:
                made[id(one)] = one.slice(begin, end - begin)
        return made[id(one)]

    return closed(run(value))


def _over_cells(part, values):
    """값마다 하는 계산이면 칸을 열고, 아니면 연 것을 닫고 계산한다."""
    if not part._spreads(values):
        return part._calculate(*map(closed, values))
    items, layout, narrow = lined_up(values)
    return Many(_over_cells(part, items), layout, narrow)


def _no_rows(value):
    return value if isinstance(value, pa.Scalar) else value.slice(0, 0)
