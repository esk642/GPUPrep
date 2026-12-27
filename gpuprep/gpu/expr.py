"""식들을 GPU에서 계산한다. 답은 gpuprep.evaluate와 같다.

숫자, 참/거짓, 시각을 다루는 식은 모두 fused.py가 커널 하나로 계산한다. 여기서는 그 밖의 것(글자,
목록, 그림 등)을 계산하고, 무엇을 어떤 순서로 할지 정한다. 자료형이 맞는지는 행이 없는 표로 CPU의
식을 돌려 확인하므로, 오류의 문구도 CPU와 같다.
"""

from types import SimpleNamespace

import pyarrow as pa
import pylibcudf as plc

from gpuprep import tokenization
from gpuprep.evaluate import cannot_evaluate, constant, evaluate_all, types_of
from gpuprep.expr import (
    Binary,
    Bundle,
    Cast,
    Column,
    Date,
    DatePart,
    Given,
    IsIn,
    IsNull,
    Literal,
    OnValues,
    Pack,
    When,
    bundle_type,
    cast_value,
    common_type,
    searchable,
)
from gpuprep.gpu import audio, cells, dates, images, json_text, lists, spectrum, text
from gpuprep.gpu.columns import true_rows
from gpuprep.gpu.fused import Program, can_fuse
from gpuprep.gpu.table import GpuColumn, GpuTable, NotOnGpu, UnsureValues, data_type

OPERATOR = plc.binaryop.BinaryOperator
COMPARISONS = {
    "==": OPERATOR.EQUAL,
    "!=": OPERATOR.NOT_EQUAL,
    "<": OPERATOR.LESS,
    "<=": OPERATOR.LESS_EQUAL,
    ">": OPERATOR.GREATER,
    ">=": OPERATOR.GREATER_EQUAL,
}


class Evaluator:
    """한 단계의 식들을 계산한다. 어떤 순서로 할지는 표의 모양마다 한 번만 정한다."""

    def __init__(self):
        self._plans = {}
        # CPU가 대신 계산한 것이 있는지. 진행 화면에 보여준다.
        self.used_cpu = False
        self._tools = SimpleNamespace(
            text=text,
            tokenize=self._tokenize,
            to_type=self._to_type,
            dates=dates,
            lists=lists,
            json_text=json_text,
            images=SimpleNamespace(resized=self._helped(images.resized)),
            audio=SimpleNamespace(resampled=self._helped(audio.resampled)),
            spectrum=spectrum,
            equal=lambda items, wanted: self._on_items(Column("0") == Literal(wanted), items),
        )

    def evaluate(self, exprs, table):
        """식마다 table과 길이가 같은 열을 만들어 차례대로 돌려준다."""
        exprs = list(exprs)
        try:
            return self._evaluate(exprs, table)
        except (UnsureValues, pa.ArrowException):
            # 넘침처럼 오류가 될 수 있는 값이 있다. CPU가 이 행들을 다시 계산해 정확한 오류를 낸다.
            self.used_cpu = True
        names = {part._place for expr in exprs for part in expr._parts() if isinstance(part, Given)}
        names = [name for name in table.columns if name in names] or list(table.columns)[:1]
        made = [
            evaluate_all(exprs, batch)
            for batch in GpuTable({name: table.column(name) for name in names}).to_batches()
        ]
        columns = [
            [GpuColumn.from_arrow(piece) for piece in pieces] for pieces in zip(*made, strict=True)
        ]
        return [
            pieces[0]
            if len(pieces) == 1
            else GpuColumn(plc.concatenate.concatenate([p.data for p in pieces]), pieces[0].type)
            for pieces in columns
        ]

    def _evaluate(self, exprs, table):
        types, programs = self._plan(exprs, table.schema)
        done = {}
        for keys, program in programs:
            leaves = [self._value(leaf, table, types, done) for leaf in program.leaves]
            columns = program.run(leaves, table.num_rows)
            if columns is None:
                raise UnsureValues
            done.update(zip(keys, columns, strict=True))
        results = [self._value(expr, table, types, done) for expr in exprs]
        return [_column(result, table.num_rows) for result in results]

    # ------------------------------------------------------------ 순서 정하기

    def _plan(self, exprs, schema):
        """(식마다의 자료형, 차례로 돌릴 [(식의 key들, 명령 목록)])."""
        shape = tuple((field.name, field.type) for field in schema)
        name = tuple(expr._expression_key for expr in exprs), shape
        if name not in self._plans:
            types = {}
            for expr in exprs:
                try:
                    types |= types_of([expr], schema)
                except (pa.ArrowException, TypeError) as error:
                    raise cannot_evaluate(expr, schema, error) from error
            self._plans[name] = types, self._ordered(exprs, schema, types)
        return self._plans[name]

    def _ordered(self, exprs, schema, types):
        """합칠 수 있는 가장 큰 식들을 찾아 묶고, 그것들이 재료로 받는 열도 같은 방법으로 찾는다."""
        programs = []
        while exprs:
            found, seen, waiting = {}, set(), list(exprs)[::-1]
            while waiting:
                expr = waiting.pop()
                if expr._expression_key in seen or isinstance(expr, Given) or expr._is_constant():
                    continue
                seen.add(expr._expression_key)
                if can_fuse(expr, schema, types):
                    found[expr._expression_key] = expr
                else:
                    waiting += expr._children[::-1]
            made = _together(found, schema, types)
            programs = made + programs  # 재료가 되는 것을 먼저 계산한다.
            exprs = [leaf for _, program in made for leaf in program.leaves]
        return programs

    # ------------------------------------------------------------ 하나씩 계산하기

    def _value(self, expr, table, types, done):
        """식 하나의 값. 아직 없는 재료부터 차례로 구해 done에 넣는다."""
        waiting = [expr]
        while waiting:
            part = waiting[-1]
            if part._expression_key in done:
                waiting.pop()
                continue
            if isinstance(part, Given):
                done[part._expression_key] = table.column(part._place)
                continue
            if part._is_constant():
                done[part._expression_key] = constant(part)
                continue
            inside = None
            inputs = part._children
            if _spreads(part, types):
                inside = cells.gathered(part, lambda one: _spreads(one, types))
                inputs = inside.columns
            missing = [one for one in inputs if one._expression_key not in done]
            if missing:
                waiting += missing
                continue
            waiting.pop()
            values = [done[one._expression_key] for one in inputs]
            if inside:
                made = cells.over_cells(inside, values, types[part._expression_key], self._evaluate)
            else:
                made = self._apply(part, values, table.num_rows)
            done[part._expression_key] = made
        return done[expr._expression_key]

    def _apply(self, expr, values, rows):
        if isinstance(expr, OnValues) and not (
            isinstance(expr, Cast) and values[0].type != pa.string()
        ):
            return expr._apply(values[0], self._tools)
        if isinstance(expr, IsNull):
            return GpuColumn(plc.unary.is_null(values[0].data), pa.bool_())
        if isinstance(expr, IsIn):
            return self._is_in(expr, values[0])
        if isinstance(expr, Bundle):
            kind = bundle_type([value.type for value in values])
            return lists.bundle([_column(self._as(value, kind), rows) for value in values])
        if isinstance(expr, Pack):
            kind = expr.type([value.type for value in values])
            return lists.pack([_column(value, rows) for value in values], kind)
        if isinstance(expr, Date | DatePart):
            return self._from_time(expr, values[0])
        if isinstance(expr, When) and _is_whole(common_type([v.type for v in values[1:]])):
            return self._when(values, rows)
        if isinstance(expr, Binary) and {pa.string(), pa.binary()} & {v.type for v in values}:
            return self._on_text(expr.symbol, *values)
        return self._alone(expr, values, rows)

    def _alone(self, expr, values, rows):
        """재료를 이미 구한 식 하나만 명령으로 바꿔 계산한다. 식이 길어 한 번에 안 들어갈 때다."""
        columns, children = {}, list(expr._children)
        for i, value in enumerate(values):
            # 적힌 상수는 그대로 둔다. 거듭제곱은 그것을 보고 자료형을 정한다.
            if isinstance(value, GpuColumn):
                children[i] = Column(str(i))
                columns[str(i)] = value
        schema = pa.schema({name: column.type for name, column in columns.items()})
        program = Program([expr._with_children(children)], schema)
        if not all(isinstance(leaf, Column) for leaf in program.leaves):
            raise NotOnGpu(schema)  # 부호 없는 64비트 정수처럼 명령으로 바꾸지 못한 것
        found = program.run([columns[leaf.name] for leaf in program.leaves], rows)
        if found is None:
            raise UnsureValues
        return found[0]

    def _on_items(self, expr, values):
        """Column("0")으로 적은 식을 values에 계산한다."""
        return self._evaluate([expr], GpuTable({"0": values}))[0]

    def _tokenize(self, values, content, special_tokens):
        """토크나이저는 CPU에서 실행하고 결과를 다시 올린다."""
        self.used_cpu = True
        result = tokenization.tokenize(values.to_arrow(), content, special_tokens)
        return GpuColumn.from_arrow(result)

    def _to_type(self, values, kind):
        if values.type == kind:
            return values
        name = "float" if pa.types.is_floating(kind) else "int"
        return self._on_items(Cast(Column("0"), name, kind.bit_width), values)

    def _as(self, value, kind):
        """다른 값과 함께 담을 자료형으로."""
        if value.type == kind:
            return value
        if isinstance(value, pa.Scalar):
            return cast_value(value, kind)
        if kind not in (pa.int64(), pa.float64()):
            raise NotOnGpu(value.type)
        return self._to_type(value, kind)

    def _helped(self, work):
        """일부를 CPU가 대신 했는지도 알려주는 함수를, 결과만 주는 함수로."""

        def run(values, target):
            made, helped = work(values, target)
            self.used_cpu |= helped
            return made

        return run

    def _from_time(self, expr, value):
        if value.type != pa.date32() and value.type.tz not in (None, "UTC"):
            # 다른 시간대의 시와 날짜는 그 지역의 서머타임까지 알아야 한다.
            raise NotOnGpu(value.type)
        if isinstance(expr, Date):
            days = plc.unary.cast(value.data, data_type(pa.date32()))
            return GpuColumn(days, pa.date32())
        part = getattr(plc.datetime.DatetimeComponent, expr.part.upper())
        numbers = GpuColumn(plc.datetime.extract_datetime_component(value.data, part), pa.int16())
        # libcudf는 월요일을 1로 센다.
        number = Column("0").to_int()
        return self._on_items(number - 1 if expr.part == "weekday" else number, numbers)

    def _is_in(self, expr, value):
        """찾을 값이 많을 때. 몇 개뿐이면 fused.py가 하나씩 견준다."""
        kind, wanted = searchable(value.type, expr.wanted)
        if not len(wanted) or value.type != kind and pa.types.is_timestamp(kind):
            raise NotOnGpu(kind)
        if pa.types.is_floating(kind):
            # 0.0과 -0.0은 같은 값이다.
            value = self._on_items(Column("0").to_float() + 0.0, value)
        elif pa.types.is_integer(kind):
            value = self._to_type(value, kind)
        found = plc.search.contains(GpuColumn.from_arrow(wanted).data, value.data)
        return GpuColumn(found, pa.bool_())

    def _when(self, values, rows):
        """글자, 목록, 배열, 객체 중에서 고르기."""
        condition, *values = values
        kind = common_type([value.type for value in values])
        if len(values) == 1:
            values.append(pa.scalar(None, pa.null()))
        then, otherwise = (_column(self._as(value, kind), rows).data for value in values)
        # 조건이 빈 값이면 참이 아니다.
        mask = true_rows(_column(condition, rows)).data
        return GpuColumn(plc.copying.copy_if_else(then, otherwise, mask), kind)

    def _on_text(self, symbol, left, right):
        """글자끼리 견주거나 잇기."""
        if symbol == "+":
            rows = next(v.data.size() for v in (left, right) if isinstance(v, GpuColumn))
            both = plc.Table([_column(value, rows).data for value in (left, right)])
            nothing = plc.Scalar.from_arrow(pa.scalar(None, pa.string()))
            joined = plc.strings.combine.concatenate(
                both, plc.Scalar.from_arrow(pa.scalar("")), nothing
            )
            return GpuColumn(joined, pa.string())
        left, right = (v.data if isinstance(v, GpuColumn) else to_scalar(v) for v in (left, right))
        found = plc.binaryop.binary_operation(
            left, right, COMPARISONS[symbol], data_type(pa.bool_())
        )
        return GpuColumn(found, pa.bool_())


def _together(exprs, schema, types):
    """[(식의 key들, 명령 목록)]. 한 번에 안 들어가면 절반씩 나눈다."""
    if not exprs:
        return []
    try:
        return [(list(exprs), Program(exprs.values(), schema, types))]
    except NotOnGpu:
        items, half = list(exprs.items()), len(exprs) // 2
    first, second = dict(items[:half]), dict(items[half:])
    return _together(first, schema, types) + _together(second, schema, types)


def _spreads(part, types):
    """값마다 하는 계산이 목록이나 배열을 만나, 칸을 열어서 해야 하는지."""
    return part._spreads(
        [SimpleNamespace(type=types[child._expression_key]) for child in part._children]
    )


def _is_whole(kind):
    """fused.py가 숫자 하나로 다루지 못하는 값인지."""
    return kind not in (pa.uint64(), pa.bool_(), pa.date32()) and not (
        pa.types.is_integer(kind) or pa.types.is_floating(kind) or pa.types.is_timestamp(kind)
    )


def _column(value, rows):
    return GpuColumn.repeat(value, rows) if isinstance(value, pa.Scalar) else value


def to_scalar(value):
    return GpuColumn.from_arrow(pa.array([value.as_py()], value.type)).data.to_scalar()
