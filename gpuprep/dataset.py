import copy
import itertools
import os
import tempfile
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cached_property, partial
from pathlib import Path

import pyarrow as pa

from gpuprep import guide, json_text, shuffling, training
from gpuprep.engine import CpuEngine, open_engine, parse_size
from gpuprep.errors import ExpressionError, GPUPrepError, OptionError, explain_arrow
from gpuprep.expr import (
    HIDDEN,
    ROW_NUMBER,
    Expr,
    Random,
    as_expr,
    check_whole,
    col,
    names_of,
    outside_aggregates,
    with_totals,
)
from gpuprep.formats import READERS, find_writer
from gpuprep.formats.files import holding_all, open_files, would_read
from gpuprep.progress import Progress
from gpuprep.ram import Ram
from gpuprep.run import (
    InMemory,
    Interrupts,
    Run,
    SideTables,
    check_target,
    load,
    open_writer,
)
from gpuprep.steps import (
    Append,
    Blocks,
    Explode,
    Filter,
    GroupBy,
    Head,
    Holder,
    Join,
    NumberRows,
    Remember,
    Select,
    Sort,
    WithColumns,
)
from gpuprep.unfinished import Unfinished, files_of, identity

# 청크 하나의 글자나 바이너리 열은 2GB를 넘을 수 없다 (Arrow의 한도).
LARGEST_CHUNK_SIZE = 1024 * 1024 * 1024

# 모든 행에 같은 값이 들어 있는 숨긴 열.
WHOLE = f"{HIDDEN}whole"


@dataclass
class Plan:
    """저장할 열을 만드는 데 정말 필요한 것만 남긴 할 일."""

    steps: list
    columns: set  # 파일에서 읽을 열


class Dataset:
    """무엇을 읽어 어떤 단계를 거칠지 기억한다. 실제 처리는 write()에서 시작한다.

    filter(), select() 등은 자신을 바꾸지 않고 새 Dataset을 돌려주므로, 하나의 Dataset에서
    여러 갈래로 나눠 써도 된다.
    """

    def __init__(self, reader, chunk_size=None, asked=(), steps=(), schema=None):
        """asked는 read()에 적은 경로. 그 폴더 안에 결과를 저장하는 실수를 막는 데 쓴다."""
        self._reader = reader
        self._chunk_size = chunk_size
        self._asked = asked
        self._steps = steps
        self._schema = schema or reader.schema
        self._narrowed = {}

    @property
    def columns(self):
        return self._schema.names

    def __repr__(self):
        return f"Dataset({self._reader.name!r}, columns={self.columns})"

    def _described(self):
        """이어 할 때 전과 같은 일인지 견줄 것(identity.py). 어떻게 나눠 읽을지는 상관없다."""
        return files_of(self._reader), self._steps

    def help(self, column=None):
        """이 표로 할 수 있는 일을 바로 실행할 수 있는 예로 보여준다.

        열 이름을 적으면 그 열의 자료형에 맞는 예를 보여준다. 예: `data.help("price")`
        """
        if column is None:
            guide.show_table(self._schema)
        else:
            [column] = names_of([column], self.columns)
            guide.show_column(self._schema, column)

    def show(self, rows=5):
        """처음 몇 행의 결과를 화면에 보여준다. 예: `data.show()`, `data.sort("price").show(20)`

        앞의 몇 행만 읽어도 되면 거기서 멈춘다. 정렬이나 묶기처럼 끝까지 봐야 아는 일은 다 읽는다.
        """
        guide.show_rows(self.head(rows).to_arrow(progress=False))

    def head(self, rows=5):
        """앞의 몇 행만 남긴다. 다 찾으면 더 읽지 않는다.

        예: `data.head(1000).write("small.parquet")`
        """
        check_whole("행의 수", rows, 0, 2**62)
        return self._then(Head(rows))

    def filter(self, condition):
        """조건이 참인 행만 남긴다. 결과가 빈 값인 행도 빠진다."""
        if not isinstance(condition, Expr):
            raise ExpressionError(f'조건은 col("...")로 만들어 주세요: {condition!r}')
        return self._add(lambda exprs: Filter(*exprs.values()), {"condition": condition})

    def drop_nulls(self, *columns):
        """이 열들 중 하나라도 빈 값인 행을 뺀다. 적지 않으면 모든 열을 본다."""
        names = names_of(columns, self.columns) or self.columns
        missing = col(names[0]).is_null()
        for name in names[1:]:
            missing = missing | col(name).is_null()
        return self.filter(~missing)

    def select(self, *names, **exprs):
        """이 열들만 남긴다. 예: `select("name", total=col("price") * col("count"))`"""
        exprs = _as_exprs(exprs)
        chosen = {name: col(name) for name in names_of(names, self.columns)} | exprs
        if not chosen:
            raise ExpressionError("남길 열을 하나 이상 적어 주세요.")
        return self._add(Select, chosen)

    def drop(self, *names):
        """이 열들을 뺀다. 예: `drop("memo", "address")`"""
        dropped = names_of(names, self.columns)
        if not dropped:
            raise ExpressionError("뺄 열을 하나 이상 적어 주세요.")
        kept = [name for name in self.columns if name not in dropped]
        if not kept:
            raise ExpressionError("모든 열을 뺄 수는 없습니다. 남길 열이 하나는 있어야 합니다.")
        return self._only(kept)

    def rename(self, names):
        """열의 이름을 바꾼다. 순서와 값은 그대로다. 예: `rename({"옛 이름": "새 이름"})`"""
        if not isinstance(names, dict) or not names:
            raise ExpressionError(
                f'바꿀 이름은 rename({{"옛 이름": "새 이름"}})처럼 적어 주세요: {names!r}'
            )
        names_of(names, self.columns)
        changed = [names.get(name, name) for name in self.columns]
        for name in changed:
            if not isinstance(name, str):
                raise ExpressionError(f"열 이름은 문자열이어야 합니다: {name!r}")
            if changed.count(name) > 1:
                raise ExpressionError(f"바꾸고 나면 {name!r} 열이 둘이 됩니다.")
        return self._then(Select(dict(zip(changed, map(col, self.columns), strict=True))))

    def with_columns(self, *unnamed, **exprs):
        """나머지 열은 그대로 두고 열을 추가하거나 바꾼다.

        mean() 같은 집계를 그대로 쓰면 표 전체의 값이다. 먼저 구해야 하므로 파일을 한 번 더 읽는다.
        예: `with_columns(x=(col("x") - col("x").mean()) / col("x").std())`
        """
        _check_named(unnamed, 'with_columns(double=col("price") * 2)')
        return self._add(WithColumns, _as_exprs(exprs)) if exprs else self

    def agg(self, *unnamed, **exprs):
        """표 전체를 한 행으로 줄인다. 예: `agg(rows=count(), price=col("price").mean())`"""
        _check_named(unnamed, 'agg(mean=col("price").mean())')
        exprs = _as_totals(exprs)
        if not exprs:
            raise ExpressionError("구할 값을 하나 이상 적어 주세요.")
        return self._totals(exprs)._visible()

    def group_by(self, *keys):
        """이 열들의 값이 같은 행끼리 묶는다. 이어서 agg()를 부른다."""
        keys = names_of(keys, self.columns)
        if not keys:
            raise ExpressionError(
                "묶을 기준이 되는 열을 하나 이상 적어 주세요. 표 전체의 값은 agg()로 바로 구합니다."
            )
        return Groups(self, keys)

    def sort(self, *keys, descending=False):
        """이 열들의 값이 작은 것부터 세운다. 앞의 열이 같으면 다음 열로 정한다.

        descending=True면 큰 것부터, `descending=["price"]`처럼 적으면 그 열만 큰 것부터 세운다.
        모두 같은 행은 원래 순서를 지키고, 빈 값은 항상 맨 뒤에 온다.
        """
        keys = names_of(keys, self.columns)
        if not keys:
            raise ExpressionError("정렬할 기준이 되는 열을 하나 이상 적어 주세요.")
        if isinstance(descending, bool):
            descending = keys if descending else ()
        elif isinstance(descending, str | Expr | list | tuple | set):
            descending = names_of([descending], self.columns)
        else:
            raise ExpressionError(
                f"descending은 True, False나 큰 것부터 세울 열의 이름입니다: {descending!r}"
            )
        extra = [name for name in descending if name not in keys]
        if extra:
            raise ExpressionError(
                f"descending에 정렬 기준이 아닌 열이 있습니다: {', '.join(extra)}"
            )
        return self._then(Sort(keys, descending))

    def shuffle(self, seed=0):
        """행의 순서를 섞는다. seed가 같으면 언제나 같은 순서다. 큰 파일도 전체를 고르게 섞는다.

        데이터가 메모리보다 크면 디스크를 빌려 쓰거나 입력을 여러 번 읽는다. 디스크와 입력의 속도를
        재어 빠른 쪽을 고르고, 디스크에 자리가 없으면 여러 번 읽는다.
        """
        order = f"{HIDDEN}order"
        made = {order: Random(_check_seed(seed))}
        return (
            self._seeing_rows(made)
            ._then(WithColumns(made))
            ._then(Sort([order], is_random=True))
            ._visible()
        )

    def sample(self, fraction, seed=0):
        """행을 fraction만큼 무작위로 고른다. 순서는 그대로다. 예: 10분의 1은 `sample(0.1)`

        행마다 따로 정하므로 수가 정확히 맞지는 않는다. seed가 같으면 언제나 같은 행이다.
        """
        if not _is_fraction(fraction) or fraction > 1:
            raise ExpressionError(f"고를 비율은 0보다 크고 1보다 크지 않은 수입니다: {fraction!r}")
        return self.filter(self._chance(seed, ()) < fraction)

    def split(self, *fractions, seed=0, by=None):
        """겹치지 않는 여러 표로 무작위로 나눈다. 적은 비율대로 나누고 나머지가 마지막 표다.

        예: `train, test = data.split(0.9)`, `train, valid, test = data.split(0.8, 0.1)`
        `by="user"`처럼 적으면 그 열의 값이 같은 행은 모두 같은 표에 들어간다. 같은 사람의 기록이
        학습과 평가에 함께 들어가지 않게 할 때 쓴다. seed가 같으면 언제나 같게 나뉜다.
        """
        whole = len(fractions) > 1 and abs(sum(fractions) - 1) < 1e-9
        fractions = fractions[:-1] if whole else fractions
        if not fractions or not all(map(_is_fraction, fractions)) or sum(fractions) >= 1:
            raise ExpressionError(
                "비율은 0보다 큰 수로, 합이 1보다 작게 적어 주세요. 나머지는 마지막 표가 됩니다. "
                f"예: train, test = data.split(0.9). 적은 것: {fractions}"
            )
        chance = self._chance(seed, () if by is None else names_of([by], self.columns))
        parts, low = [], None
        for number in range(len(fractions)):
            high = sum(fractions[: number + 1])
            parts.append(self.filter(_between(chance, low, high)))
            low = high
        return *parts, self.filter(_between(chance, low, None))

    def _chance(self, seed, keys):
        """행마다(keys가 같으면 같은) 0과 1 사이의 수.

        이미 이렇게 고른 표에서 또 고를 때는 다른 수여야 한다. 같은 수면 0.8보다 작은 것만 남긴 표를
        반으로 나눌 때 한쪽으로 몰린다.
        """
        earlier = sum(
            any(isinstance(part, Random) for part in step.condition._parts())
            for step in self._steps
            if isinstance(step, Filter)
        )
        return Random(_check_seed(seed), *map(col, keys), nth=earlier)

    def drop_duplicates(self, *columns):
        """이 열들의 값이 모두 같은 행이 여럿이면 첫 행만 남긴다. 적지 않으면 모든 열을 본다.

        예: `drop_duplicates("review")`. 빈 값끼리도 같은 값으로 본다.
        """
        seen = as_expr(True).previous(*names_of(columns, self.columns) or self.columns)
        return self.filter(seen.is_null())

    def explode(self, column):
        """목록 열의 항목마다 한 행으로 펼친다. 나머지 열의 값은 되풀이된다.

        비었거나 빈 값인 목록도 한 행이 남고 그 자리는 빈 값이다. 빼려면 filter()로 뺀다.
        예: `explode("tags").group_by("tags").agg(rows=count())`
        """
        [column] = names_of([column], self.columns)
        return self._then(Explode(column))

    def blocks(self, column, length, *, between=None):
        """목록의 값을 행을 넘어 이어 length개씩의 배열로 자른다.

        between이 있으면 입력 행 사이에 한 번씩 넣는다. 마지막에 남는 값은 버린다.
        """
        [column] = names_of([column], self.columns)
        check_whole("length", length, 1, 2**31 - 1)
        if between is not None and (isinstance(between, bool) or not isinstance(between, int)):
            raise ExpressionError("between에는 정수 토큰 번호를 적어 주세요.")
        return self._then(Blocks(column, length, between))

    def encode(self, *columns):
        """글자 열을 학습에 쓸 번호로 바꾼다. 번호는 값의 순서대로 0부터다. 빈 값은 그대로 둔다.

        어떤 값이 몇 번인지는 categories()가 알려준다. 값부터 모아야 해서 열마다 한 번 더 읽는다.
        예: `encode("city", "brand")`
        """
        columns = names_of(columns, self.columns)
        if not columns:
            raise ExpressionError("번호로 바꿀 열을 하나 이상 적어 주세요.")
        result, codes = self, {}
        for name in columns:
            codes[name] = f"{HIDDEN}code of {name}"
            table = self.categories(name)._then(
                Select({name: col(name), codes[name]: col(f"{name}_code")})
            )
            result = result._then(Join(table, [name], "left", once=True))
        return result._then(Select({name: col(codes.get(name, name)) for name in self.columns}))

    def categories(self, column):
        """이 열에 나오는 값마다 한 행. `열이름_code` 열에 encode()와 같은 번호가 있다.

        저장해 두면 다른 데이터에도 같은 번호를 붙일 수 있다. 처음 보는 값은 빈 값이 된다.
        예: `new.join(gpp.read("cities.parquet"), on="city", how="left")`
        """
        [column] = names_of([column], self.columns)
        found = self.filter(~col(column).is_null())._then(GroupBy([column], {}))
        return found.sort(column)._then(NumberRows(f"{column}_code"))

    def join(self, other, on, how="inner"):
        """on 열의 값이 같은 other의 행을 찾아 그 열들을 옆에 붙인다.

        how="inner"는 짝이 없는 행을 빼고, "left"는 남기고 붙인 열을 비워 둔다. 짝이 여럿이면
        행도 그만큼 늘어난다. other가 RAM에 들어가면 원래 표는 흘려보내기만 하면 되므로 작은 쪽을
        넣는 편이 빠르다. 안 들어가면 양쪽을 디스크에 나눠 두고 처리한다.
        예: `orders.join(gpp.read("customers.csv"), on="customer")`
        """
        if not isinstance(other, Dataset):
            raise ExpressionError(f"합칠 표는 read()로 연 것이어야 합니다: {other!r}")
        if how not in ("inner", "left"):
            raise ExpressionError(f'how는 "inner"나 "left"여야 합니다: {how!r}')
        on = names_of([] if on is None else [on], self.columns)
        if not on:
            raise ExpressionError("합치는 기준이 되는 열을 하나 이상 적어 주세요.")
        names_of(on, other.columns)
        return self._then(Join(other, on, how))

    def concat(self, *others):
        """다른 표의 행을 맨 뒤에 이어 붙인다. 열의 이름은 같아야 하고 순서는 달라도 된다.

        처리하는 방법이 서로 다른 표를 하나로 모을 때 쓴다. 나뉜 파일은 read()로 한 번에 읽는다.
        예: `good.with_columns(label=1).concat(bad.with_columns(label=0))`
        """
        result = self
        for other in others:
            if not isinstance(other, Dataset):
                raise ExpressionError(f"이어 붙일 표는 read()로 연 것이어야 합니다: {other!r}")
            if set(other.columns) != set(self.columns):
                here = [name for name in self.columns if name not in other.columns]
                there = [name for name in other.columns if name not in self.columns]
                raise ExpressionError(
                    "이어 붙일 표의 열 이름이 다릅니다. "
                    f"한쪽에만 있는 열: {', '.join(here + there)}. "
                    "select(), drop(), rename()으로 먼저 맞춰 주세요."
                )
            schemas = result._schema, other._schema
            kinds = {name: _shared_type(name, *schemas) for name in self.columns}
            result = result._as_types(kinds)._then(Append(other._as_types(kinds)))
        return result

    def _as_types(self, kinds):
        """열의 순서와 자료형을 kinds에 맞춘다."""
        exprs = {
            name: col(name)
            if self._schema.field(name).type == kind
            else getattr(col(name), "to_float" if pa.types.is_floating(kind) else "to_int")()
            for name, kind in kinds.items()
        }
        same = self.columns == list(kinds) and all(e._is_column() for e in exprs.values())
        return self if same else self._then(Select(exprs))

    def _add(self, make, exprs):
        """make(exprs)를 붙인다. 식에 든 표 전체의 집계는 먼저 구해 숨긴 열로 붙여 둔다."""
        source = self
        totals = {agg._place: agg for expr in exprs.values() for agg in expr._aggregates()}
        if totals:
            exprs = {name: with_totals(expr) for name, expr in exprs.items()}
            step = Join(self._totals(totals), [WHOLE], "inner", once=True)
            source = self._as_one_group()._then(step)
        return source._seeing_rows(exprs)._then(make(exprs))._visible()

    def _seeing_rows(self, exprs):
        """식에 든 행의 번호와 앞 행의 값을 숨긴 열로 넣는다."""
        result = self
        if any(expr._sees_row_numbers() for expr in exprs.values()):
            result = result._then(NumberRows(ROW_NUMBER))
        windows = {window._place: window for expr in exprs.values() for window in expr._windows()}
        return result._then(Remember(windows)) if windows else result

    def _visible(self):
        """숨긴 열을 뺀 표."""
        return self._only([name for name in self.columns if not name.startswith(HIDDEN)])

    def _only(self, names):
        """이 열들만 남긴 표. 같은 열을 또 물으면 같은 표를 준다.

        붙일 표는 같은 것이면 한 번만 읽는데(run.py의 SideTables), 그것을 여기서 알 수 있다.
        """
        names = tuple(name for name in self.columns if name in names)
        if names not in self._narrowed:
            whole = len(names) == len(self.columns)
            chosen = {name: col(name) for name in names}
            self._narrowed[names] = self if whole else self._then(Select(chosen))
        return self._narrowed[names]

    def _as_one_group(self):
        """모든 행을 한 그룹으로 묶고 붙일 수 있게, 값이 모두 같은 열을 넣는다."""
        return self._then(WithColumns({WHOLE: as_expr(True)}))

    def _totals(self, exprs):
        source = self._as_one_group()._seeing_rows(exprs)
        return source._then(GroupBy([WHOLE], exprs, whole=True))

    def _until(self, at):
        """앞의 단계 at개까지만 한 표."""
        whole = Dataset(self._reader, self._chunk_size, self._asked, (), None)
        for step in self._steps[:at]:
            whole = whole._then(step)
        return whole

    def _then(self, step):
        # 빈 데이터를 미리 흘려보면 결과의 열 구성을 알 수 있고, 잘못 쓴 열 이름이나
        # 자료형도 몇 시간 뒤가 아니라 그 줄에서 바로 드러난다.
        # 단계가 돌면서 기억하는 것은 사본에 남긴다. 남으면 같은 일인지 견줄 때 달라 보인다.
        empty = pa.RecordBatch.from_pylist([], schema=self._schema)
        with explain_arrow("단계 준비"):
            schema = next(copy.copy(step).run(iter([empty]))).schema
        steps = *self._steps, step
        return Dataset(self._reader, self._chunk_size, self._asked, steps, schema)

    def write(
        self,
        path,
        *,
        progress=True,
        overwrite=False,
        device="auto",
        ram=None,
        vram=None,
        resume=True,
    ):
        """전체를 처리해 저장한다. 형식은 확장자로 정한다 (.parquet, .csv, .jsonl).

        device는 "auto", "cpu", "gpu". 어디서 처리해도 결과는 같다. "auto"는 GPU가 있으면 GPU를
        쓰되, 켜는 시간이 아까울 만큼 작은 파일은 CPU로 처리한다.
        RAM은 비어 있는 것의 절반까지, VRAM은 비어 있는 만큼 알아서 쓴다. 덜 쓰게 하려면
        ram="4GB", vram="4GB"처럼 상한을 정한다. RAM에 다 못 두는 것은 path 옆에 잠시 저장한다.

        오래 걸리는 일이 중간에 끊기면 저장한 데까지 `이름.partial`에 남겨 두고, 같은 코드를 다시
        실행하면 이어서 한다. 입력이나 할 일이 바뀌었으면 처음부터 한다. resume=False면 남기지도
        잇지도 않는다. 정렬이나 묶기처럼 행을 모아 두는 일은 모아 둔 행도 `이름.partial.rows`에
        남긴다.
        """
        path = Path(path)

        def check():
            check_target(path, self._schema, overwrite)
            self._check_not_reading(path)

        def open_it(engine):
            schema = self._schema
            if getattr(find_writer(path), "KEEPS_OBJECTS", False):
                schema = json_text.marked(schema, self._as_json())
            return open_writer(path, schema, engine, unfinished)

        unfinished = Unfinished(path, identity(self, path) if resume else None)
        options = {"device": device, "ram": ram, "vram": vram, "progress": progress}
        self._run(path.name, path.parent, check, open_it, unfinished, "saved", **options)

    def to_arrow(self, *, progress=True, device="auto", ram=None, vram=None):
        """결과를 파일에 쓰지 않고 pyarrow.Table로 준다. 결과가 메모리에 다 들어갈 때만 쓴다.

        이어서 `.to_pandas()`나 `.to_pylist()`로 바꿀 수 있다. 설정의 뜻은 write()와 같다.
        예: `data.group_by("city").agg(rows=gpp.count()).to_arrow().to_pandas()`
        """
        result = InMemory()

        def open_it(engine):
            engine.give_arrow()
            return nullcontext(result)

        folder = Path(tempfile.gettempdir())
        nothing = Unfinished(folder / "gpuprep", None)
        options = {"device": device, "ram": ram, "vram": vram, "progress": progress}
        self._run("result", folder, lambda: None, open_it, nothing, "loaded", **options)
        with explain_arrow("결과를 표로 만들기"):
            return pa.Table.from_batches(result.batches, self._schema)

    def batches(self, size, *, drop_last=False, shuffle=None, epochs=1):
        """학습할 때 size행씩 꺼낸다. 열 이름마다 NumPy 배열이 든 dict가 차례로 나온다.

        처리까지 하면서 꺼낼 수도 있지만, 학습은 같은 데이터를 여러 번 보므로 write()로 저장해 둔
        파일을 읽는 편이 빠르다. GPU는 학습이 쓰도록 CPU로만 한다.
        예: `for batch in gpp.read("train.parquet").batches(256): images = batch["image"]`
        drop_last=True면 size보다 적게 남은 마지막 것은 버린다.
        shuffle에 seed를 주면 섞어서 준다. epochs는 처음부터 끝까지 몇 번 볼지이고, 볼 때마다 새로
        섞는다. 다음 순서는 지금 것을 꺼내 가는 동안 미리 준비한다. 배치는 에폭을 넘어 이어지지
        않는다.
        예: `for batch in data.batches(256, shuffle=0, epochs=10): ...`
        """
        check_whole("size", size, 1, 2**31 - 1)
        check_whole("epochs", epochs, 1, 2**31 - 1)
        works = itertools.repeat(self, epochs)
        if shuffle is not None:
            works = map(self.shuffle, shuffling.seeds(_check_seed(shuffle), epochs))
        # 다음 것을 준비하는 동안에는 둘이 RAM을 나눠 쓴다.
        together = 2 if epochs > 1 else 1

        def prepared_batches():
            with explain_arrow("학습용 배치를 읽기"):
                yield from training.epochs(
                    (partial(work._pieces, together) for work in works), size, drop_last
                )

        return prepared_batches()

    def _pieces(self, together):
        """결과의 RecordBatch들. together는 함께 RAM을 나눠 쓰는 것의 수다."""
        folder = Path(tempfile.gettempdir())
        ram = Ram(None, folder, self._holders * together, self._chunk_size)
        work = shuffling.in_passes(self, shuffling.passes_for(self, ram, folder))
        ram = Ram(None, folder, work._holders * together, self._chunk_size)
        engine = work._engine(CpuEngine, ram, SideTables(work._sides, ram, lambda size: None))
        return load(engine, lambda size: None)

    def _run(self, name, folder, check, open_it, unfinished, words, *, device, ram, vram, progress):
        """처음부터 끝까지 처리해 open_it(engine)이 준 곳에 담는다."""
        limit = None if ram is None else parse_size(ram, "ram")

        def passes():
            own = Ram(limit, folder, self._holders, self._chunk_size)
            return shuffling.passes_for(self, own, folder)

        with explain_arrow("데이터 처리"), Interrupts():
            check()
            work = shuffling.in_passes(self, unfinished.way(passes, shuffling.MOST_PASSES))
        options = {"device": device, "ram": limit, "vram": vram, "progress": progress}
        work._process(name, folder, open_it, unfinished, words, **options)

    def _process(self, name, folder, open_it, unfinished, words, *, device, ram, vram, progress):
        side = sum(other._reader.size for other in self._sides)
        bar = Progress(self._reader.size, side, enabled=progress)
        run = Run(bar)
        ram = Ram(ram, folder, self._holders, self._chunk_size, run.check_stopping)
        vram = None if vram is None else parse_size(vram)
        sides = SideTables(self._sides, ram, run.side_read)

        # 진행 화면이 바깥에 있어야 파일을 닫고 이름을 붙이는 데까지 성공해야 완료로 나온다.
        with explain_arrow("데이터 처리"), bar, Interrupts() as interrupts:
            make = partial(open_engine, device, vram=vram, size=self._reader.size + side)
            engine = self._engine(make, ram, sides)
            with engine, bar.telling_what_is_kept(name, unfinished), open_it(engine) as writer:
                rows = run.save(engine, writer, interrupts, unfinished, ram)
            excluded = bar.rows_read - rows if self._only_removes_rows() else None
            bar.finish(f"{name}: {rows:,} rows {words}", excluded, engine.device)

    def _engine(self, make, ram, sides):
        """이 표를 처리할 엔진. make(파일, 읽을 열, 단계들, ram)이 만든다."""
        steps = [step.prepared(ram, sides) for step in self._plan.steps]
        return make(self._reader, self._plan.columns, steps, ram)

    @cached_property
    def _plan(self):
        steps, wanted = [], set(self.columns)
        for step in reversed(self._steps):
            step = step.only(wanted)
            if step is not None:
                steps.append(step)
                wanted = step.needs(wanted)
        steps.reverse()
        if any(isinstance(step, WithColumns) for step in steps):
            # 새 값으로 덮어쓸 열은 파일에서 읽지 않아서, 그 열이 제자리가 아니라 맨 뒤에 생긴다.
            steps.append(Select({name: col(name) for name in self.columns}))
        # 행 수만 세는 경우에도 행이 몇 개인지 알려면 열이 하나는 있어야 한다.
        return Plan(steps, wanted or {_narrowest(self._reader.schema)})

    @cached_property
    def _sides(self):
        """처리하면서 따로 읽을 표마다 몇 단계가 쓰는지. 그 표를 만드는 데 읽을 표까지 모두 센다."""
        uses, waiting = Counter(), [self]
        while waiting:
            for step in waiting.pop()._plan.steps:
                for other in step.sides():
                    if not uses[other]:
                        waiting.append(other)
                    uses[other] += 1
        return uses

    @cached_property
    def _holders(self):
        """함께 행을 모아 둘 수 있는 단계의 수. RAM을 이만큼으로 나눈다."""
        steps = self._plan.steps
        count = others = 0
        for step in steps:
            # 따로 읽는 표들은 하나씩 차례로 읽고, 다 읽으면 그 안의 단계들은 비어 있다.
            inside = max((other._holders for other in step.sides()), default=0)
            if isinstance(step, Append):
                # 이어 붙일 표는 앞의 단계들이 다 내보내고 비운 뒤에 읽는다.
                count = max(count, inside)
            else:
                count += isinstance(step, Holder)
                others = max(others, inside)
        return count + others

    def _as_json(self):
        """글자로 두었지만 원래는 JSON 객체였던 열의 이름과 표시(json_text.py)."""
        known = getattr(self._reader, "as_json", {})
        for step in self._steps:
            known = step.as_json(known)
        return known

    def _check_not_reading(self, path):
        """읽는 파일들 사이에 결과를 저장하면 다음에 읽을 때 결과까지 읽게 된다."""
        for source in (self, *self._sides):
            files = map(Path.resolve, getattr(source._reader, "paths", ()))
            if would_read(source._asked, path, READERS) or path.resolve() in files:
                raise GPUPrepError(
                    f"{path}은(는) 지금 읽는 파일들 사이에 있습니다. 저장하고 나서 다시 실행하면 "
                    "결과까지 읽게 되니 다른 폴더에 저장해 주세요."
                )

    def _only_removes_rows(self):
        """줄어든 행의 수가 곧 걸러낸 수인지. 묶으면 행이 합쳐지고, 표를 합치면 늘기도 한다."""
        changes = [step for step in self._steps if not getattr(step, "once", False)]
        return any(isinstance(step, Filter) for step in changes) and not any(
            isinstance(step, GroupBy | Join | Append | Explode | Head) for step in changes
        )


class Groups:
    """group_by()의 결과. agg()를 불러야 다시 Dataset이 된다."""

    def __init__(self, dataset, keys):
        self._dataset = dataset
        self._keys = keys

    def agg(self, *unnamed, **exprs):
        """그룹마다 한 행을 만든다. 예: `agg(orders=count(), price=col("price").mean())`"""
        _check_named(unnamed, 'agg(mean=col("price").mean())')
        overlap = set(self._keys) & set(exprs)
        if overlap:
            raise ExpressionError(f"묶는 기준과 이름이 겹칩니다: {', '.join(sorted(overlap))}")
        exprs = _as_totals(exprs, self._keys)
        return self._dataset._seeing_rows(exprs)._then(GroupBy(self._keys, exprs))


def _as_exprs(exprs):
    return {name: as_expr(value) for name, value in exprs.items()}


def _as_totals(exprs, keys=()):
    """agg()에 적은 식들. 집계도 묶는 기준도 없으면 잘못 쓴 것이다."""
    exprs = _as_exprs(exprs)
    for name, expr in exprs.items():
        if not expr._aggregates() and not outside_aggregates(expr) & set(keys):
            raise ExpressionError(
                f"{name}에 집계가 없습니다: {expr!r}. 여러 행을 값 하나로 줄이는 식을 적어 주세요. "
                f'예: {name}=col("{name}").mean(), {name}=gpp.count()'
            )
    return exprs


def _narrowest(schema):
    """행의 수만 알면 될 때 읽을 열. 그림이 든 열을 골라 파일을 다 읽는 일이 없게 한다."""

    def width(field):
        try:
            return field.type.bit_width
        except ValueError:  # 길이가 제각각이다.
            return 2**20 if field.type == pa.string() else 2**30

    return min(schema, key=width).name


def _check_named(unnamed, example):
    if unnamed:
        raise ExpressionError(f"만들 열의 이름을 함께 적어 주세요. 예: {example}")


def _check_seed(seed):
    check_whole("seed", seed, 0, 2**63 - 1)
    return seed


def _is_fraction(number):
    return isinstance(number, int | float) and not isinstance(number, bool) and number > 0


def _between(chance, low, high):
    if low is None:
        return chance < high
    return chance >= low if high is None else (chance >= low) & (chance < high)


def _shared_type(name, *schemas):
    """이어 붙일 두 표에서 이 열을 함께 담을 자료형."""
    kinds = [schema.field(name).type for schema in schemas]
    shared = holding_all(kinds, guessed=False)
    if shared is None:
        raise ExpressionError(
            f"{name!r} 열의 자료형이 {kinds[0]}와(과) {kinds[1]}라서 이어 붙일 수 없습니다. "
            "to_int(), to_float(), to_text() 등으로 먼저 맞춰 주세요."
        )
    return shared


def read(path, *, chunk_size=None, **options):
    """파일을 연다. 형식은 확장자로 정한다 (.parquet, .csv, .tsv, .jsonl, .pcap, .pcapng, .las,
    .laz, .sgy, .segy, .fastq, .fq, .warc, .jpg, .jpeg, .png, .webp, .bmp, .gif, .wav, .flac, .mp3,
    .ogg, .opus). FASTQ와 WARC는 뒤에 .gz가 붙은 것도 푼다.
    JSONL은 .ndjson과 .json도 받는다.

    나뉘어 있는 파일은 목록, `"trips/*.csv"`, 폴더 이름으로 한 번에 읽는다. 목록은 적힌 순서대로,
    나머지는 이름 순서대로 이어 하나의 표로 본다. 열의 이름은 모두 같아야 한다.

    열 구성만 확인하므로 파일이 커도 바로 끝난다. chunk_size는 한 번에 읽을 바이트 수다.
    결과에는 영향이 없고 속도와 메모리 사용량만 달라진다. 적지 않으면 장치에 맞게 정한다.
    "16MB"처럼 적어도 된다.

    CSV에는 separator(칸을 나누는 글자)와 types(열의 자료형)를 쓸 수 있다.
    예: `read("data.csv", separator=";", types={"price": float})`
    JSONL에는 types만 쓴다.
    SEG-Y에는 headers(열마다 트레이스 헤더의 몇 번째 바이트인지)를 쓸 수 있다.
    예: `read("a.sgy", headers={"inline": 9, "crossline": 21})`

    그림은 파일 하나가 한 행이고, 열은 path, width, height, image다.
    예: `read("photos/**/*.jpg").select("path", x=col("image").resize(224, 224))`
    소리도 파일 하나가 한 행이고, 열은 path, sample_rate, channels, seconds, audio다.
    예: `read("speech/**/*.wav").select("path", x=col("audio").resample(16000, seconds=5))`
    """
    if chunk_size is not None:
        chunk_size = parse_size(chunk_size, "chunk_size")
        if chunk_size > LARGEST_CHUNK_SIZE:
            raise OptionError("chunk_size는 1GB를 넘을 수 없습니다.")
    if not isinstance(path, str | os.PathLike):
        try:
            path = list(path)
        except TypeError:
            raise OptionError(f"읽을 파일의 경로나 경로의 목록을 적어 주세요: {path!r}") from None

    with explain_arrow("입력 파일 열기"):
        return Dataset(open_files(path, **options), chunk_size, path)
