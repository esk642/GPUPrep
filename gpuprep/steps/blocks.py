"""목록과 배열의 값을 이어 고정 길이 배열로 만든다."""

import numpy as np
import pyarrow as pa
from numba import njit

from gpuprep.arrays import from_rows, holds_many, is_array, item_type, numpy_type
from gpuprep.cells import opened
from gpuprep.errors import ExpressionError
from gpuprep.steps.holder import Holder
from gpuprep.unfinished import Mark

# 입력과 출력, 남은 값이 동시에 메모리에 있을 수 있다.
OUTPUT_BYTES = 64 * 1024 * 1024


@njit(cache=True, nogil=True)
def _joined(items, sizes, separator, seen):
    total = len(items) + len(sizes) - (0 if seen else 1)
    out = np.empty(total, items.dtype)
    source = target = 0
    for row in range(len(sizes)):
        if seen or row:
            out[target] = separator
            target += 1
        size = sizes[row]
        out[target : target + size] = items[source : source + size]
        source += size
        target += size
    return out


class Blocks(Holder):
    """목록을 이어 자르는 단계. 다 채우지 못한 꼬리는 다음 청크의 앞에 붙인다."""

    def __init__(self, name, length, between):
        self.name, self.length, self.between = name, length, between

    def needs(self, wanted):
        return {self.name}

    def as_json(self, known):
        return {}

    def run(self, batches):
        with self.place.scratch(self.ram) as scratch:
            yield from self.cut(batches, scratch, *self.remembered(scratch))

    def cut(self, batches, scratch, tail, seen):
        """tail 뒤에 이어서 자른다. seen은 앞에 행이 있었는지. GPU가 하던 일도 여기서 이어받는다."""
        for batch in batches:
            if isinstance(batch, Mark):
                yield from self.remember(batch, scratch, tail, seen)
                continue
            values = batch.column(self.name)
            dtype = self._checked(values.type)
            self.check_room(dtype, len(values))
            many = opened(values)
            if not many.layout.valid.all() or many.items.null_count:
                raise self.missing()
            items = many.items.to_numpy(zero_copy_only=False)
            if self.between is not None and len(values):
                items = _joined(items, many.layout.sizes, dtype.type(self.between), seen)
            seen = seen or len(values) > 0
            if tail is not None and len(tail):
                items = np.concatenate((tail, items))
            count = len(items) // self.length
            end = count * self.length
            tail = items[end:].copy()
            blocks = items[:end].reshape(count, self.length)
            at_once = max(1, OUTPUT_BYTES // (self.length * dtype.itemsize))
            for first in range(0, max(count, 1), at_once):
                part = blocks[first : first + at_once]
                column = from_rows(part, (self.length,), np.ones(len(part), bool))
                yield pa.record_batch([column], names=[self.name])

    def remembered(self, scratch):
        """이어 할 때 남겨 둔 (꼬리, 앞에 행이 있었는지)."""
        tail = None
        for place in self.place.state.get("tail", []):
            tail = scratch.load(place).column("tail").to_numpy().copy()
        return tail, self.place.state.get("seen", False)

    def remember(self, mark, scratch, tail, seen):
        tables = [pa.table({"tail": tail})] if tail is not None and len(tail) else []
        yield from self.place.add(mark, seen=seen, tail=scratch.keep(tables))

    def _checked(self, kind):
        """토큰의 자료형. 이 단계가 다룰 수 없는 열이면 오류를 낸다."""
        if not holds_many(kind) or not pa.types.is_integer(item_type(kind)):
            raise ExpressionError(
                f"blocks()에는 정수 목록이나 정수 배열 열이 필요합니다: {self.name!r}={kind}"
            )
        if is_array(kind) and len(kind.shape) != 1:
            raise ExpressionError("blocks()에는 한 줄짜리 배열이 필요합니다.")
        dtype = np.dtype(numpy_type(item_type(kind)))
        bounds = np.iinfo(dtype)
        if self.between is not None and not bounds.min <= self.between <= bounds.max:
            raise ExpressionError(
                f"between={self.between!r}이(가) {dtype}에 들어가지 않습니다. "
                "열의 정수 자료형이나 between을 바꿔 주세요."
            )
        return dtype

    def check_room(self, dtype, rows):
        if rows and self.length * dtype.itemsize > self.ram.room // 4:
            raise ExpressionError(
                f"블록 하나가 너무 커서 RAM에 담을 수 없습니다: length={self.length:,}. "
                "length를 줄이거나 ram 상한을 늘려 주세요."
            )

    def missing(self):
        return ExpressionError(
            f"{self.name!r}에 빈 목록 값이나 빈 토큰이 있습니다. "
            "blocks() 전에 빈 값을 채우거나 해당 행을 빼 주세요."
        )
