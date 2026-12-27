"""행을 모아 두는 단계들이 함께 쓰는 것."""

import numpy as np
import pyarrow as pa

from gpuprep.arrays import is_array
from gpuprep.errors import ExpressionError
from gpuprep.ram import Ram
from gpuprep.scattered import BITS, Scattered, parts
from gpuprep.sorted_runs import SortedRuns
from gpuprep.steps.step import Stateful
from gpuprep.unfinished import Mark

# 디스크로 보냈다가 원래 순서로 되돌릴 때 붙이는 열.
# 사용자의 열과 이름이 겹치지 않도록 파일에서 읽은 이름에는 나오지 않을 글자로 시작한다.
ROW = "\0row"
# 묶음 하나의 글자 열이 2GB를 넘으면 Arrow로 다룰 수 없다.
MOST_AT_ONCE = 1024 * 1024 * 1024
PART_BYTES = 64 * 1024 * 1024
# 키의 조각을 모두 끝냈다는 뜻의 조각 번호.
ALL = 1 << BITS


class Holder(Stateful):
    """행을 모아 두는 단계. 자기 몫의 RAM을 넘으면 디스크를 빌려 쓴다."""

    ram = Ram()

    def prepared(self, ram, sides):
        step = super().prepared(ram, sides)
        step.ram = ram
        return step

    def _share(self, parts, at_most=MOST_AT_ONCE):
        return min(self.ram.room // parts, at_most)

    def _scattered(self, scratch, keys_of, **options):
        at_once = self._share(12, 256 * 1024 * 1024)
        return Scattered(scratch, self.ram.room // 6, keys_of, at_once, **options)

    def _take_in(self, place, batches, stores, into, **known):
        """행 번호를 붙여 into에 모두 넣는다. known은 이어 할 때 함께 있어야 하는 것."""
        self.done = 0
        rows = place.state.get("rows", 0)
        for batch in batches:
            if isinstance(batch, Mark):
                kept = [store.keep() for store in stores]
                yield from place.add(batch, rows=rows, stores=kept, **known)
                continue
            numbers = pa.array(np.arange(rows, rows + batch.num_rows))
            rows += batch.num_rows
            into.add(pa.Table.from_batches([batch]).append_column(ROW, numbers))
            del batch

    def _give_back(self, place, scratch, stores, work, before=0):
        """키의 조각마다 work(저장소별 표의 목록)를 한 결과를 원래 행 순서로 내보낸다.

        조각은 마지막 저장소의 것이 몫에 들어가게 나눈다. before는 이미 내보낸 행의 수다.
        """
        runs = SortedRuns(scratch, self.ram.room // 6)
        runs.restore(place.state.get("runs", []))
        at = place.state.get("parts", 0)
        for number, tables in parts(stores, self.ram.room, scratch, at) if at < ALL else ():
            # 큰 조각은 여러 번에 나눠 온다. 번호가 바뀌어야 앞의 조각이 다 끝난 것이다.
            if number != at and place.is_due():
                kept = [store.keep() for store in stores]
                yield from place.mark(before=before, parts=number, stores=kept, runs=runs.keep())
            at = number
            self._add_run(runs, work(*tables))
            del tables
        part_bytes = self._share(24, PART_BYTES)
        by_row = [(ROW, "ascending")]
        merged = runs.merged(by_row, part_bytes)
        for table in self._give(place, runs, by_row, merged, place.state.get("before", before)):
            if isinstance(table, Mark):
                yield table
            else:
                yield from to_batches(table.drop_columns([ROW]))
            del table

    def _give(self, place, runs, sort_keys, merged, before=0):
        """묶음들을 합친 (구간, 표)에서 표만 내보내고, 얼마나 내보냈는지 세고 남긴다."""
        rows, total = before, before + runs.num_rows
        for part, table in merged:
            rows += table.num_rows
            self.done = rows / total
            yield table
            del table
            if place.is_due():
                left = runs.keep(part.passed(sort_keys))
                yield from place.mark(before=rows, parts=ALL, runs=left)

    def _add_run(self, runs, batches):
        """이미 순서대로인 결과들을 되도록 묶음 하나로 넣는다. 묶음이 많으면 합칠 때 느리다."""
        waiting, size = [], 0
        for batch in batches:
            waiting.append(batch)
            size += batch.nbytes
            if size > self._share(8):
                runs.add(pa.Table.from_batches(waiting))
                waiting, size = [], 0
        if waiting:
            runs.add(pa.Table.from_batches(waiting))


def check_key(name, kind):
    if is_array(kind):
        raise ExpressionError(
            f"{name!r} 열은 배열이라서 같은 값끼리 찾는 기준으로 쓸 수 없습니다. "
            "똑같은 파일을 찾으려면 크기를 맞추기 전의 바이트 열을 적어 주세요."
        )
    if pa.types.is_nested(kind):
        raise ExpressionError(
            f"{name!r} 열은 목록이나 객체라서 같은 값끼리 찾는 기준으로 쓸 수 없습니다. 항목마다 "
            f'보려면 explode("{name}")로 펼치고, 아니면 다른 열을 골라 적어 주세요.'
        )


def emptied(tables):
    """차례로 꺼내 준다. 넘긴 표를 목록이 계속 붙들고 있지 않는다."""
    while tables:
        yield tables.pop(0)


def to_batches(table):
    """표의 묶음들. 행이 없는 표에는 묶음도 없어서, 열의 구성을 알 수 있게 빈 것을 하나 준다."""
    batches = table.combine_chunks().to_batches()
    return batches or [pa.RecordBatch.from_pylist([], table.schema)]


def one_batch(table):
    """표 전체를 묶음 하나로. 글자 열이 2GB를 넘는 표에는 쓸 수 없다."""
    [batch] = to_batches(table)
    return batch


def one_chunk(column):
    combined = column.combine_chunks()
    if isinstance(combined, pa.ChunkedArray):
        raise ExpressionError("그룹이 너무 많아 한 번에 담을 수 없습니다.")
    return combined


def gathered(batches, is_enough):
    """is_enough(바이트, 행의 수)가 참이 될 때까지 모아 표 하나로 이어 준다.

    기억하는 것이 많은 단계는 부를 때마다 그것을 모두 훑는다. 작은 청크를 하나씩 넘기면 대부분의
    시간을 거기에 쓴다. 표식은 그 앞까지 모은 것을 내보낸 뒤에 그대로 넘긴다.
    """
    waiting, size, rows = [], 0, 0
    for batch in batches:
        is_mark = isinstance(batch, Mark)
        if not is_mark:
            waiting.append(pa.Table.from_batches([batch]) if _is_batch(batch) else batch)
            size += batch.nbytes
            rows += batch.num_rows
        if waiting and (is_mark or is_enough(size, rows)):
            table = pa.concat_tables(waiting)
            waiting, size, rows = [], 0, 0
            yield table
            del table
        if is_mark:
            yield batch
        del batch
    if waiting:
        table = pa.concat_tables(waiting)
        del waiting
        yield table


def _is_batch(table):
    return isinstance(table, pa.RecordBatch)
