"""메모리보다 큰 데이터를 정렬하기 위한 저장소.

받는 대로 정렬해 둔 묶음(run)이 여러 개 쌓이면 마지막에 합쳐야 한다. 한 행씩 비교하며 합치면
느리므로, 전체를 값의 구간으로 나누고 구간마다 묶음들에서 해당하는 부분만 꺼내 다시 정렬한다.
구간의 경계는 묶음마다 일정한 간격으로 뽑은 표본으로 정한다.

값이 같은 행의 순서는 "앞선 묶음이 먼저, 같은 묶음 안에서는 앞선 행이 먼저"로 언제나 하나로
정해진다. 그래서 청크를 어떻게 나눴든 결과가 같다.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from gpuprep.pile import Pile

WORKERS = 4


@dataclass
class Part:
    """한 구간의 행이 모두 들어 있는 표. 정렬한 뒤 low 다음 행부터 high 행까지가 이 구간이다.

    표본 간격만큼 여유 있게 꺼내므로 앞뒤 구간의 행도 조금 섞여 있다. low와 high는 정렬하기
    전의 행 번호이고, 맨 앞과 맨 뒤 구간에서는 None이다.
    """

    table: pa.Table
    low: int | None
    high: int | None
    # 묶음마다, 이 표에 담은 첫 행의 번호와 행의 수. 표에는 묶음의 순서대로 들어 있다.
    begins: np.ndarray
    sizes: np.ndarray

    def passed(self, sort_keys):
        """이 구간까지 내보내면 묶음마다 몇 행을 내보낸 것인지."""
        if self.high is None:
            return self.begins + self.sizes
        numbers = pc.sort_indices(self.table, sort_keys=sort_keys).to_numpy()
        numbers = numbers[: int(np.flatnonzero(numbers == self.high)[0]) + 1]
        owners = np.searchsorted(np.cumsum(self.sizes), numbers, "right")
        return self.begins + np.bincount(owners, minlength=len(self.sizes))


class SortedRuns:
    """RAM에 limit바이트 넘게 쌓이면 디스크로 보낸다."""

    def __init__(self, scratch, limit):
        self._scratch = scratch
        self._pile = Pile(scratch, limit)
        # 이어 할 때, 묶음마다 이미 내보낸 행의 수.
        self._given = []

    @property
    def tables(self):
        return self._pile.tables

    @property
    def num_rows(self):
        return sum(run.num_rows for run in self.tables)

    @property
    def nbytes(self):
        return sum(run.nbytes for run in self.tables)

    def add(self, table):
        """정렬한 표를 넣는다. 원본에서 앞에 있던 것부터 넣어야 한다."""
        if table.num_rows:
            self._pile.add(table)
            self._given.append(0)

    def keep(self, passed=None):
        """이어 할 때 restore()에 줄 것. passed는 묶음마다 내보낸 행의 수(Part.passed)다."""
        passed = [0] * len(self.tables) if passed is None else passed
        rows = [run.num_rows for run in self.tables]
        kept = zip(self._pile.keep(), self._given, passed, rows, strict=True)
        return [
            [place, given + int(more)] for place, given, more, all_rows in kept if more < all_rows
        ]

    def restore(self, kept):
        self._given = [given for _, given in kept]
        self._pile.restore([place for place, _ in kept])
        self._pile.tables = [
            table.slice(given) for table, given in zip(self.tables, self._given, strict=True)
        ]

    def merged(self, sort_keys, part_bytes):
        """전체를 순서대로, part_bytes 안팎의 (구간, 그 표)로 나눠 내보낸다."""
        if not self.tables:
            return
        with ThreadPoolExecutor(WORKERS) as pool:
            parts = self.parts(part_bytes, sort_keys)
            yield from in_order(pool, lambda part: (part, merge(part, sort_keys)), parts)

    def parts(self, part_bytes, sort_keys):
        """순서대로 이어 붙이면 전체가 되는 구간들. 구간 하나는 part_bytes 안팎이다."""
        runs = self.tables
        names = [name for name, _ in sort_keys]
        # 행의 수가 아니라 바이트로 나눈다. 글의 길이로 정렬하면 긴 글만 모인 구간이 생긴다.
        block = max(part_bytes // (4 * len(runs)), 1)
        samples, weights, places, starts = [], [], [], []
        for run in runs:
            before = _bytes_before(run)
            rows = np.searchsorted(before, np.arange(0, before[-1], block), "right") - 1
            rows = np.unique(rows)
            weights.append(np.diff(before[rows], append=before[-1]))
            starts.append(sum(map(len, places)))
            places.append(np.append(rows, run.num_rows))
            samples.append(run.select(names).take(pa.array(rows)))
            # 표본은 파일 곳곳에 있어서, 뽑고 나면 파일 전체가 RAM에 올라와 있다.
            self._pile.let_go(run.nbytes)
        owner = np.repeat(np.arange(len(runs), dtype=np.int32), list(map(len, weights)))
        weights, places, starts = np.concatenate(weights), np.concatenate(places), np.array(starts)
        order = pc.sort_indices(pa.concat_tables(samples), sort_keys=sort_keys).to_numpy()
        del samples
        owner = owner[order]
        passed_bytes = np.cumsum(weights[order])
        del order, weights
        # 경계가 되는 표본. 맨 뒤의 표본은 경계가 아니라 전체의 끝이다.
        borders = np.searchsorted(passed_bytes, np.arange(part_bytes, passed_bytes[-1], part_bytes))
        borders = np.unique(borders)
        borders = [*borders[borders < len(owner) - 1].tolist(), len(owner) - 1]

        # 묶음마다, 지금까지의 경계 안에 표본이 몇 개 나왔는지.
        passed = np.zeros(len(runs), np.int64)
        for at, border in enumerate(borders):
            self._scratch.check()
            first = borders[at - 1] + 1 if at else 0
            # 경계보다 앞선 행은 (마지막으로 나온 표본, 다음 표본) 사이에서 끝난다.
            begin = places[starts + np.maximum(passed - 1, 0)]
            passed += np.bincount(owner[first : border + 1], minlength=len(runs))
            sizes = np.maximum(places[starts + passed] - begin, 0)
            before = np.cumsum(sizes) - sizes
            low = high = None
            if at:
                low = int(before[owner[first - 1]])
            if at < len(borders) - 1:
                run = owner[border]
                high = int(before[run] + places[starts[run] + passed[run] - 1] - begin[run])
            pieces = [
                run.slice(first, size)
                for run, first, size in zip(runs, begin, sizes, strict=True)
                if size
            ]
            size = sum(piece.nbytes for piece in pieces)
            yield Part(pa.concat_tables(pieces), low, high, begin, sizes)
            del pieces
            self._pile.let_go(size)


def _bytes_before(table):
    """행마다, 그 앞까지의 바이트 수. 맨 뒤에는 전체가 있다. 언제나 늘기만 한다."""
    total = np.arange(table.num_rows + 1, dtype=np.int64)
    for column in table.columns:
        rows = size = 0
        for chunk in column.chunks:
            here = _sizes(chunk, np.arange(len(chunk) + 1)) + size
            total[rows + 1 : rows + len(chunk) + 1] += here[1:]
            rows, size = rows + len(chunk), here[-1]
    return total


def _sizes(array, at):
    """array의 at번째 자리마다, 그 앞에 있는 값들의 바이트 수."""
    kind = array.type
    if isinstance(kind, pa.BaseExtensionType):
        return _sizes(array.storage, at)
    if pa.types.is_struct(kind):
        fields = [_sizes(array.field(i), at) for i in range(kind.num_fields)]
        return sum(fields, np.zeros(len(at), np.int64))
    large = pa.types.is_large_string(kind) or pa.types.is_large_binary(kind)
    if large or pa.types.is_string(kind) or pa.types.is_binary(kind) or pa.types.is_list(kind):
        width = 8 if large else 4
        ends = np.frombuffer(array.buffers()[1] or bytes(width), f"i{width}")
        ends = ends[array.offset + at].astype(np.int64)
        inside = _sizes(array.values, ends) if pa.types.is_list(kind) else ends
        return inside - inside[0] + width * at
    # 나머지는 값마다 크기가 같거나, 드물어서 고르다고 본다.
    return at * array.nbytes // max(len(array), 1)


def merge(part, sort_keys):
    order = pc.sort_indices(part.table, sort_keys=sort_keys)
    numbers = order.to_numpy()
    first = 0 if part.low is None else int(np.flatnonzero(numbers == part.low)[0]) + 1
    last = len(order) if part.high is None else int(np.flatnonzero(numbers == part.high)[0]) + 1
    return part.table.take(order.slice(first, last - first))


def in_order(pool, work, items, limit=WORKERS):
    """items를 여러 스레드에서 처리하되 결과는 순서대로 준다. limit개까지만 앞서간다."""
    running = deque()
    for item in items:
        running.append(pool.submit(work, item))
        del item
        if len(running) >= limit:
            yield running.popleft().result()
    while running:
        yield running.popleft().result()
