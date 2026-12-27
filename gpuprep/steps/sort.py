"""정렬."""

from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.compute as pc

from gpuprep.errors import ExpressionError, UnknownColumnError
from gpuprep.sorted_runs import WORKERS, SortedRuns, in_order, merge
from gpuprep.steps.holder import PART_BYTES, Holder, to_batches
from gpuprep.unfinished import Mark


class Sort(Holder):
    """값의 크기대로 행을 다시 세운다. 값이 같은 행은 원래 순서를 지킨다.

    빈 값은 항상 맨 뒤, NaN은 그 바로 앞이다. 데이터가 메모리보다 크면 디스크를 빌려 쓴다.
    """

    # 이만큼 모일 때마다 정렬한 묶음을 하나 만들고, 마지막에 이만큼씩 합쳐 내보낸다.
    RUN_BYTES = 128 * 1024 * 1024
    PART_BYTES = PART_BYTES

    def __init__(self, keys, descending=(), is_random=False):
        """is_random이면 shuffle()이 붙인 무작위 수로 섞는 것이다."""
        self.is_random = is_random
        self.keys = keys
        self.sort_keys = [(key, "descending" if key in descending else "ascending") for key in keys]

    def needs(self, wanted):
        return wanted | set(self.keys)

    def run(self, batches):
        self.done = 0
        state = self.place.state
        # 정렬하는 동안 원본과 결과가 스레드마다 하나씩 있고, 모으는 중인 것도 있다.
        run_bytes = self._share(4 * WORKERS + 2, self.RUN_BYTES)
        batches = iter(batches)
        with self.place.scratch(self.ram) as scratch, ThreadPoolExecutor(WORKERS) as pool:
            runs = SortedRuns(scratch, self.ram.room // 2)
            runs.restore(state.get("runs", []))
            empty = scratch.load(state["empty"]) if "empty" in state else None
            mark = None

            def gathered():
                """다음 표식까지의 행."""
                nonlocal empty, mark
                waiting, size = [], 0
                for batch in batches:
                    if isinstance(batch, Mark):
                        mark = batch
                        break
                    if empty is None:
                        empty = pa.Table.from_batches([batch.slice(0, 0)])
                        self._check(empty)
                    waiting.append(batch)
                    size += batch.nbytes
                    del batch
                    if size >= run_bytes:
                        yield pa.Table.from_batches(waiting)
                        waiting, size = [], 0
                if waiting:
                    yield pa.Table.from_batches(waiting)

            # 전에 다 받았으면 앞 단계는 끝난 것이라 더 받지 않는다.
            while "before" not in state:
                mark = None
                for table in in_order(pool, self._sorted, gathered()):
                    runs.add(table)
                    del table
                if mark is None:
                    break
                yield from self._keep(mark, scratch, runs, empty)
            if not runs.num_rows and "before" not in state:
                self.done = 1
                yield pa.RecordBatch.from_pylist([], empty.schema)
                return
            merged = runs.merged(self.sort_keys, self._share(24, self.PART_BYTES))
            before = state.get("before", 0)
            for table in self._give(self.place, runs, self.sort_keys, merged, before):
                # 글자가 2GB를 넘으면 여러 조각이 될 수 있다.
                yield from [table] if isinstance(table, Mark) else to_batches(table)
                del table

    def _keep(self, mark, scratch, runs, empty):
        """받는 동안 지나가는 표식에, 지금까지 정렬한 묶음을 적는다."""
        # 행이 하나도 없이 끝나면 열의 구성을 알 길이 이것뿐이다.
        places = scratch.keep([] if empty is None else [empty])
        kept = {"empty": places[0]} if places else {}
        yield from self.place.add(mark, runs=runs.keep(), **kept)

    def _check(self, empty):
        for key in self.keys:
            if key not in empty.schema.names:
                raise UnknownColumnError.among(key, empty.schema.names)
            if pa.types.is_nested(empty.schema.field(key).type):
                raise ExpressionError(
                    f"{key!r} 열은 목록이나 객체라서 크기를 견줄 수 없습니다. 그 안의 값 하나로 "
                    f'정렬하려면 with_columns(x=col("{key}")[0])처럼 꺼내서 그 열을 적어 주세요.'
                )
        try:
            self._sorted(empty)
        except (pa.ArrowException, TypeError) as error:
            kinds = ", ".join(f"{key}({empty.schema.field(key).type})" for key in self.keys)
            raise ExpressionError(
                f"크기를 비교할 수 없는 열로는 정렬할 수 없습니다: {kinds}. "
                "숫자, 글자, 시각으로 된 열을 적어 주세요."
            ) from error

    def _sorted(self, table):
        return table.take(pc.sort_indices(table, sort_keys=self.sort_keys))

    def _merged(self, part):
        return merge(part, self.sort_keys)
