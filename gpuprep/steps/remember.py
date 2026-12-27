"""같은 키를 가진 앞 행의 값 가져오기."""

import pyarrow as pa

from gpuprep import previous_rows
from gpuprep.errors import UnknownColumnError
from gpuprep.evaluate import evaluate_all
from gpuprep.previous_rows import line_up
from gpuprep.ram import Held
from gpuprep.steps.holder import Holder, check_key, gathered, one_batch, to_batches
from gpuprep.steps.step import in_parts
from gpuprep.unfinished import Mark

# 한 번에 다룰 표의 최대 크기.
BYTES_AT_ONCE = 256 * 1024 * 1024


class Remember(Holder):
    """previous(), latest()의 값을 구해 숨긴 열로 붙인다.

    앞 행이 앞 청크에 있을 수 있어서 키마다 마지막 값을 기억한다. 다음 청크의 맨 앞에 그
    값들을 붙이면 청크가 나뉘지 않은 것과 같아진다. 메모리는 키의 수에 비례해서 쓴다.
    """

    # 앞쪽 행을 찾는 함수들. GPU는 같은 이름의 커널을 쓴다.
    rows = previous_rows

    def __init__(self, windows):
        self.windows = windows
        self._memory = {}
        self.by_keys = {}
        for name, window in windows.items():
            self.by_keys.setdefault(window.keys, {})[name] = window

    def only(self, wanted):
        kept = {name: window for name, window in self.windows.items() if name in wanted}
        return Remember(kept) if kept else None

    def needs(self, wanted):
        used = {name for w in self.windows.values() for name in w._children[0]._columns()}
        return (wanted - set(self.windows)) | used | {k for keys in self.by_keys for k in keys}

    def run(self, batches):
        if self.was_on_disk:
            yield from self._on_disk(batches, {}, 0)
            return
        batches = iter(batches)
        rows = self.place.state.get("rows", 0)
        with self.place.scratch(self.ram) as scratch:
            self._memory = {keys: past[0] for keys, past in self._past(scratch).items()}
            for table in gathered(batches, self._is_enough):
                if isinstance(table, Mark):
                    kept = [pa.Table.from_batches([kept]) for kept in self._memory.values()]
                    yield from self.place.add(table, rows=rows, memory=scratch.keep(kept))
                    continue
                rows += table.num_rows
                yield from self._added(table)
                del table
                if Held(self.ram.room, self._memory.values()).is_too_big():
                    past = {keys: [kept] for keys, kept in self._memory.items()}
                    self._memory = {}
                    yield from self._on_disk(batches, past, rows)
                    return
            self._memory = {}

    def _is_enough(self, size, rows):
        """기억하는 키만큼은 모아서 한다. 할 때마다 그 키들을 모두 다시 줄 세운다."""
        remembered = max((kept.num_rows for kept in self._memory.values()), default=0)
        return rows >= remembered or size >= self._share(8, BYTES_AT_ONCE)

    def _added(self, table):
        """표에 앞 행의 값을 붙여 내보내고, 다음에 볼 값을 기억한다."""
        for batch in to_batches(table):

            def work(first, last, batch=batch):
                result, self._memory = self._add(batch.slice(first, last - first), self._memory)
                return result

            yield from in_parts(batch.num_rows, batch.num_rows, work)

    def _past(self, scratch):
        """이어 할 때, 전에 기억하던 값."""
        kept = self.place.state.get("memory", [])
        return {
            keys: [one_batch(scratch.load(place))]
            for keys, place in zip(self.by_keys, kept, strict=False)
        }

    @property
    def was_on_disk(self):
        """이어 하는 일이 행을 디스크에 나눠 두던 중이었는지."""
        return any(self.place.inner(i).state for i in range(len(self.by_keys)))

    def _on_disk(self, batches, memory, before):
        """남은 청크를 키의 조각마다 따로 처리하고 원래 순서로 되돌린다.

        memory에는 지금까지 기억한 값이 키마다 여러 조각으로 들어 있다.
        """
        for i, (keys, windows) in enumerate(self.by_keys.items()):
            place = self.place.inner(i)
            batches = self._on_disk_by(
                keys, windows, batches, memory.pop(keys, None), place, before
            )
        yield from batches

    def _on_disk_by(self, keys, windows, batches, memory, place, before):
        def keys_of(table):
            return [table[key] for key in keys]

        step = Remember(windows)
        step.ram = self.ram
        before = place.state.get("before", before)
        with place.scratch(self.ram) as scratch:
            stores = [self._scattered(scratch, keys_of) for _ in range(2)]
            for store, kept in zip(stores, place.state.get("stores", []), strict=False):
                store.restore(kept)
            remembered, waiting = stores
            if memory is not None:
                remembered.add(pa.Table.from_batches(memory))
                del memory
            # 전에 다 받았으면 앞 단계는 끝난 것이라 더 받지 않는다.
            if "runs" not in place.state:
                yield from self._take_in(place, batches, stores, waiting, before=before)

            def work(past, tables):
                step._memory = {keys: one_batch(pa.concat_tables(past))} if past else {}
                for table in gathered(tables, step._is_enough):
                    yield from step._added(table)

            yield from self._give_back(place, scratch, stores, work, before)

    def _add(self, batch, memory):
        """memory는 바꾸지 않는다. GPU에서 메모리가 모자라면 같은 일을 다시 하기 때문이다."""
        columns = {name: batch.column(name) for name in batch.schema.names}
        remembered = {}
        for keys, windows in self.by_keys.items():
            for key in keys:
                if key not in columns:
                    raise UnknownColumnError.among(key, batch.schema.names)
                check_key(key, columns[key].type)
            now = {key: columns[key] for key in keys}
            values = self._evaluate([w._children[0] for w in windows.values()], batch)
            now |= dict(zip(windows, values, strict=True))
            before = memory.get(keys)
            rows_before = before.num_rows if before else 0
            stacked = self._stack(before, now) if before else now

            order, first = self._line_up([stacked[key] for key in keys])
            last = self.rows.last_rows(order, first)
            # 같은 행을 가져올 열은 한 번에 옮긴다. GPU는 부를 때마다 고정 비용이 든다.
            plain = [name for name, w in windows.items() if w.kind == "previous"]
            kept = [*keys, *plain]
            state = dict(zip(kept, self._take([stacked[k] for k in kept], last), strict=True))
            if plain:
                source = self.rows.previous(order, first)[rows_before:]
                found = self._take([stacked[name] for name in plain], source)
                columns |= dict(zip(plain, found, strict=True))
            for name in (name for name in windows if name not in plain):
                values = stacked[name]
                source = self.rows.latest(order, first, self._valid(values))
                state[name] = self._take([values], self.rows.pick(source, last))[0]
                columns[name] = self._take([values], source[rows_before:])[0]
            remembered[keys] = self._table(state)
        return self._table(columns), remembered

    def _evaluate(self, exprs, batch):
        return evaluate_all(exprs, batch)

    def _table(self, columns):
        return pa.record_batch(list(columns.values()), names=list(columns))

    def _stack(self, before, now):
        return {name: pa.concat_arrays([before.column(name), now[name]]) for name in now}

    def _valid(self, values):
        return values.is_valid().to_numpy(zero_copy_only=False)

    def _take(self, columns, rows):
        """rows가 -1인 자리는 빈 값이 된다."""
        rows = pa.array(rows, mask=rows < 0)
        return [column.take(rows) for column in columns]

    def _line_up(self, keys):
        return line_up(keys)
