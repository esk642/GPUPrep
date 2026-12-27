"""다른 표의 열이나 행 붙이기."""

from functools import partial
from itertools import chain

import numpy as np
import pyarrow as pa

from gpuprep.engine import CpuEngine
from gpuprep.errors import ExpressionError, UnknownColumnError
from gpuprep.json_text import together_as_json
from gpuprep.previous_rows import line_up
from gpuprep.ram import Held
from gpuprep.steps.holder import Holder, check_key, emptied, gathered, one_chunk, to_batches
from gpuprep.steps.step import Stateful, in_parts
from gpuprep.unfinished import Mark


class Join(Holder):
    """기준 열의 값이 같은 다른 표의 행을 옆에 붙인다.

    붙일 표(other)는 메모리에 통째로 두고, 이쪽은 흘려보내며 붙인다. 붙일 표가 너무 크면 양쪽을
    키의 조각마다 나눠 디스크에 두고 조각끼리 붙인다. 결과의 순서는 이쪽 행의
    순서이고, 짝이 여럿이면 other에 있던 순서다. SQL처럼 빈 값끼리는 같은 값으로 보지 않는다.
    """

    # 한 번에 내보낼 행의 수. 짝이 많으면 결과가 원본보다 훨씬 커질 수 있다.
    ROWS_AT_ONCE = 1_000_000
    BYTES_AT_ONCE = 512 * 1024 * 1024

    def __init__(self, other, on, how, once=False):
        """once는 어느 행이든 짝이 하나뿐임을 이미 안다는 뜻이다. 그러면 붙여도 행은 그대로다."""
        self.other = other
        self.on = on
        self.how = how
        self.once = once
        self.load = None

    def only(self, wanted):
        kept = [name for name in self.other.columns if name in wanted and name not in self.on]
        if self.once and not kept:
            return None
        # 붙일 표에서도 필요한 열만 읽는다.
        return Join(self.other._only([*self.on, *kept]), self.on, self.how, self.once)

    def needs(self, wanted):
        # 붙일 표에서만 오는 열은 앞 단계에 없다. 양쪽에 다 있는 열은 기준 열뿐이다.
        return (wanted - set(self.other.columns)) | set(self.on)

    def sides(self):
        return (self.other,)

    def as_json(self, known):
        # 기준 열은 이쪽 표의 것이 남는다.
        added = {name: mark for name, mark in self.other._as_json().items() if name not in self.on}
        return added | known

    def prepared(self, ram, sides):
        step = super().prepared(ram, sides)
        step.load = partial(sides.read, self.other)
        return step

    def run(self, batches):
        batches = iter(batches)
        if self.was_on_disk:
            yield from self._on_disk(batches)
            return
        right = index = None

        def is_enough(size, rows):
            # 찾을 때마다 붙일 표의 키를 모두 훑어야 해서, 그 표가 크면 이쪽도 많이 모아서 찾는다.
            return index is None or size >= min(index.nbytes, self._share(8, self.BYTES_AT_ONCE))

        for table in gathered(batches, is_enough):
            if isinstance(table, Mark):
                yield table  # 붙일 표는 이어 할 때 다시 읽으면 되므로 남길 것이 없다.
                continue
            if not table.num_rows:
                yield self._empty(table.schema)
                continue
            if index is None:
                pieces, others, held = [], iter(self.load(CpuEngine)), Held(self.ram.room)
                for piece in others:
                    pieces.append(piece)
                    held.add(piece)
                    if held.is_too_big():
                        others = chain(emptied(pieces), others)
                        empty = table.slice(0, 0)
                        yield from self._on_disk(chain(to_batches(table), batches), others, empty)
                        return
                right = pa.Table.from_batches(pieces, self.other._schema).combine_chunks()
                del pieces, piece
                index = Index(right, self.on, table.schema)
            yield from self._join(table, right, index)
            del table

    @property
    def was_on_disk(self):
        """이어 하는 일이 두 표를 디스크에 나눠 두던 중이었는지."""
        return bool(self.place.state)

    def _on_disk(self, batches, others=(), empty=None):
        """empty는 이쪽의 빈 표. 이어 할 때는 others까지 모두 전에 남긴 것을 쓴다."""
        state = self.place.state
        with self.place.scratch(self.ram) as scratch:
            if state:
                empty = scratch.load(state["empty"])
            types = key_types(empty.schema, self.other._schema, self.on)

            def keys_of(table):
                return [table[key].cast(kind) for key, kind in zip(self.on, types, strict=True)]

            stores = [self._scattered(scratch, keys_of) for _ in range(2)]
            for store, kept in zip(stores, state.get("stores", []), strict=False):
                store.restore(kept)
            left, right = stores
            for batch in others:
                right.add(pa.Table.from_batches([batch]))
                del batch
            # 전에 다 받았으면 앞 단계는 끝난 것이라 더 받지 않는다.
            if "runs" not in state:
                for mark in self._take_in(self.place, batches, stores, left):
                    yield from self._with_empty(mark, scratch, empty)
            nothing = self.other._schema.empty_table()
            at_once = self._share(8, self.BYTES_AT_ONCE)

            def work(mine, theirs):
                if not mine:
                    return
                theirs = pa.concat_tables(theirs or [nothing]).combine_chunks()
                index = Index(theirs, self.on, mine[0].schema)
                for table in gathered(mine, lambda size, rows: size >= at_once):
                    yield from self._join(table, theirs, index)

            # 짝이 하나도 없어도 다음 단계는 표를 받아야 열의 구성을 안다.
            yield self._empty(empty.schema)
            for batch in self._give_back(self.place, scratch, stores, work):
                if isinstance(batch, Mark):
                    yield from self._with_empty(batch, scratch, empty)
                else:
                    yield batch
                del batch

    def _with_empty(self, mark, scratch, empty):
        for place in scratch.keep([empty]):
            yield from self.place.add(mark, empty=place)

    def _empty(self, schema):
        for key in self.on:
            if key not in schema.names:
                raise UnknownColumnError.among(key, schema.names)
        key_types(schema, self.other._schema, self.on)
        added = [field for field in self.other._schema if field.name not in self.on]
        overlap = {field.name for field in added} & set(schema.names)
        if overlap:
            name = min(overlap)
            raise ExpressionError(
                f"양쪽 표에 같은 이름의 열이 있습니다: {', '.join(sorted(overlap))}. 합치기 전에 "
                f'한쪽 이름을 바꾸거나 빼 주세요. 예: select(..., other_{name}=col("{name}"))'
            )
        return pa.RecordBatch.from_pylist([], schema=pa.schema([*schema, *added]))

    def _join(self, left, right, index):
        left = left.combine_chunks()
        ids = index.find(left)
        counts = index.counts[ids]
        if self.how == "left":
            counts = np.maximum(counts, 1)
        ends = np.cumsum(counts)
        total = int(ends[-1]) if len(ends) else 0
        added = right.drop_columns(self.on)
        # 결과의 몇 번째 행이 왼쪽의 몇 번째 행에서 왔는지는 내보낼 만큼씩만 구한다.
        size = left.nbytes // max(left.num_rows, 1) + added.nbytes // max(added.num_rows, 1)
        at_once = min(self.ROWS_AT_ONCE, self._share(8, self.BYTES_AT_ONCE) // max(size, 1) + 1)

        def work(first, last):
            begin, end = np.searchsorted(ends, [first, last - 1], "right") + (0, 1)
            begins = ends[begin:end] - counts[begin:end]
            here = np.minimum(ends[begin:end], last) - np.maximum(begins, first)
            rows = np.repeat(np.arange(begin, end), here)[: last - first]
            nth = np.arange(first, last) - np.repeat(begins, here)[: last - first]
            keys = ids[rows]
            found = keys >= 0
            others = np.where(found, index.begins[keys] + nth, 0)
            if len(index.order):
                others = index.order[others]
            others = pa.array(others, mask=None if found.all() else ~found)
            joined = left.take(pa.array(rows))
            for name, column in zip(added.column_names, added.take(others).columns, strict=True):
                joined = joined.append_column(name, column)
            return to_batches(joined)

        # 짝이 하나도 없어도 빈 표는 내보낸다. 다음 단계는 표를 받아야 열의 구성을 안다.
        for batches in in_parts(total, at_once, work):
            yield from batches


class Append(Stateful):
    """다른 표의 행을 맨 뒤에 잇는다. 열의 이름, 순서, 자료형은 미리 맞춰 둔다."""

    def __init__(self, other):
        self.other = other
        self.load = None

    def only(self, wanted):
        # 행의 수만 세더라도 행이 몇 개인지 알려면 열이 하나는 있어야 한다.
        names = [name for name in self.other.columns if name in wanted]
        return Append(self.other._only(names or self.other.columns[:1]))

    def needs(self, wanted):
        return set(self.other.columns)

    def sides(self):
        return (self.other,)

    def as_json(self, known):
        others = self.other._as_json()
        return {
            name: together_as_json([known.get(name), others.get(name)])
            for name in self.other.columns
        }

    def prepared(self, ram, sides):
        step = super().prepared(ram, sides)
        step.load = partial(sides.read, self.other)
        return step

    def run(self, batches):
        names = self.other.columns
        for batch in batches:
            if isinstance(batch, Mark):
                yield batch  # 이을 표는 이어 할 때 처음부터 다시 읽는다. 남길 것이 없다.
                continue
            # 파일마다 다를 수 있는 부가 정보는 떼어야 한 표로 이어진다.
            yield pa.record_batch([batch.column(name) for name in names], names=names)
            del batch
        for batch in self.load(CpuEngine) if self.load else ():
            yield pa.record_batch(batch.columns, names=names)
            del batch


class Index:
    """붙일 표에서 키마다 어느 행들이 있는지."""

    def __init__(self, table, on, left_schema):
        self._on = on
        self._types = key_types(left_schema, table.schema, on)
        keys = [
            column.cast(kind) for column, kind in zip(table.select(on), self._types, strict=True)
        ]
        self.order, first = line_up([one_chunk(key) for key in keys])
        self.begins = np.flatnonzero(first)
        self.counts = np.diff(self.begins, append=len(self.order))
        names = [f"key {i}" for i in range(len(on))]
        self._unique = pa.table(keys, names=names).take(pa.array(self.order[self.begins]))
        self._unique = self._unique.append_column("id", pa.array(np.arange(len(self.begins))))
        self.nbytes = self._unique.nbytes
        # 없는 키의 번호인 -1로 골라도 맨 뒤의 0이 나온다.
        self.begins = np.append(self.begins, 0)
        self.counts = np.append(self.counts, 0)

    def find(self, table):
        """행마다 키의 번호. 없으면 -1."""
        keys = [table[key].cast(kind) for key, kind in zip(self._on, self._types, strict=True)]
        names = self._unique.column_names[:-1]
        asked = pa.table(keys, names=names)
        asked = asked.append_column("row", pa.array(np.arange(table.num_rows)))
        found = asked.join(self._unique, names, join_type="inner")
        ids = np.full(table.num_rows, -1, np.int64)
        ids[found["row"].to_numpy()] = found["id"].to_numpy()
        return ids


def key_types(left, right, on):
    """기준 열마다 어떤 자료형으로 견줄지."""
    types = []
    for key in on:
        kinds = left.field(key).type, right.field(key).type
        for kind in kinds:
            check_key(key, kind)
            if pa.types.is_null(kind):
                raise ExpressionError(
                    f"{key!r} 열은 한쪽 표에서 모두 비어 있어 자료형을 알 수 없습니다. "
                    f'{key}=col("{key}").to_int()처럼 자료형을 정해 주세요.'
                )
        if any(pa.types.is_floating(kind) for kind in kinds):
            raise ExpressionError(
                f"{key!r}은(는) 소수라서 표를 합치는 기준으로 쓸 수 없습니다. 계산한 소수는 같아 "
                "보여도 끝자리가 다를 수 있습니다. 정수나 글자로 된 열을 써 주세요."
            )
        if kinds[0] == kinds[1]:
            types.append(kinds[0])
        elif all(pa.types.is_integer(kind) for kind in kinds) and pa.uint64() not in kinds:
            types.append(pa.int64())
        else:
            raise ExpressionError(
                f"{key!r} 열의 자료형이 서로 달라 견줄 수 없습니다: {kinds[0]}와 {kinds[1]}. "
                'CSV라면 read(..., types={"' + key + '": str})처럼 맞춰 주세요.'
            )
    return types
