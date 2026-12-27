"""키가 같은 행이 반드시 같은 조각에 들어가도록 표를 나눠 둔다.

키의 종류가 너무 많아 한 번에 다룰 수 없을 때 쓴다. 조각끼리는 같은 키가 없으니 하나씩 따로
처리해도 되고, 한 조각은 전체의 1/64이다. 그래도 메모리에 안 들어가면 그 조각만 필요한
만큼 다시 나눈다. 조각 안에서 행은 넣은 순서 그대로다.
"""

import numpy as np
import pyarrow as pa
from numba import njit

from gpuprep.pile import Pile
from gpuprep.previous_rows import same_bits
from gpuprep.ram import Held, cost

# 조각의 수는 2^6개. 해시의 맨 위 6비트로 고르고, 다시 나눌 때는 그다음 비트들을 쓴다.
BITS = 6

# 한 번에 줄 세울 표의 최대 크기. Arrow의 글자 열은 2GB를 넘으면 이어 붙일 수 없다.
MOST_AT_ONCE = 1024 * 1024 * 1024

NULL = np.uint64(0x9E3779B97F4A7C15)


class Scattered:
    def __init__(
        self, scratch, limit, keys_of, at_once=None, join=pa.concat_tables, bits=BITS, used=0
    ):
        """keys_of(표)는 키 열들, join(표들)은 이어 붙인 표를 준다.

        at_once바이트가 모일 때마다 조각별로 줄 세우고, 그런 것이 limit바이트를 넘으면 디스크로
        보낸다.
        """
        self._limit = limit
        self._at_once = limit if at_once is None else at_once
        self._keys_of = keys_of
        self._join = join
        self.bits = bits
        self._used = used
        self._waiting = []
        self._size = 0
        # 조각의 순서로 줄 세운 표들과, 표마다 조각들이 끝나는 행.
        self._pile = Pile(scratch, limit)
        self._ends = []

    def add(self, table):
        if table.nbytes > MOST_AT_ONCE and table.num_rows > 1:
            middle = table.num_rows // 2
            self.add(table.slice(0, middle))
            self.add(table.slice(middle))
            return
        if not table.num_rows:
            return
        self._waiting.append(table)
        self._size += table.nbytes
        if self._size > min(self._at_once, self._limit):
            self._arrange()

    def _arrange(self):
        table = self._join(self._waiting)
        self._waiting, self._size = [], 0
        hashes = row_hash(self._keys_of(table), table.num_rows) << np.uint64(self._used)
        parts = (hashes >> np.uint64(64 - self.bits)).astype(np.uint8)
        order = np.argsort(parts, kind="stable")
        ends = np.cumsum(np.bincount(parts, minlength=1 << self.bits))
        self._ends.append(ends)
        self._pile.add(table.take(pa.array(order)))

    def finish(self):
        """다 넣었으면 부른다. 넣은 표 전체를 다루는 데 드는 RAM을 돌려준다."""
        if self._waiting:
            self._arrange()
        return sum(map(cost, self._pile.tables))

    def keep(self):
        """이어 할 때 restore()에 줄 것."""
        if self._waiting:
            self._arrange()
        ends = [ends.tolist() for ends in self._ends]
        return list(map(list, zip(self._pile.keep(), ends, strict=True)))

    def restore(self, kept):
        self._pile.restore([place for place, _ in kept])
        self._ends = [np.array(ends) for _, ends in kept]

    def part(self, number):
        """이 조각의 표들. 이어 붙이면 그 조각의 모든 행이다."""
        pieces = []
        for table, ends in zip(self._pile.tables, self._ends, strict=True):
            first = int(ends[number - 1]) if number else 0
            if ends[number] > first:
                pieces.append(table.slice(first, int(ends[number]) - first))
        return pieces

    def smaller(self, scratch, bits):
        """조각 하나를 다시 나눠 담을 곳."""
        return Scattered(
            scratch,
            self._limit // 2,
            self._keys_of,
            min(self._at_once, self._limit) // 2,
            self._join,
            bits,
            self._used + self.bits,
        )

    def let_go(self, size):
        self._pile.let_go(size)


def parts(stores, room, scratch, begin=0):
    """begin번 조각부터, (번호, 저장소별 표의 목록)을 준다. 빈 조각은 빈 목록이다.

    마지막 저장소의 조각이 room보다 크면 다시 나눈다. 같은 키끼리 짝이 맞도록 모든 저장소에서 함께
    나눈다. 그러면 같은 번호가 여러 번 나온다.
    """
    whole = [store.finish() for store in stores][-1]
    for number in range(begin, 1 << stores[0].bits):
        scratch.check()
        pieces = [store.part(number) for store in stores]
        sizes = [sum(piece.nbytes for piece in tables) for tables in pieces]
        held = Held(room, pieces[-1])
        # 절반 넘게 한 조각에 몰렸다면 같은 키가 많은 것이라 더 나눠도 작아지지 않는다.
        if held.is_too_big() and held.cost <= whole // 2:
            # 자잘한 조각이 많으면 느리다. 고르게 나뉘지 않을 것까지 보아 필요한 수의 두 배로 한다.
            times = max(held.cost // room, held.text // held.MOST_TEXT)
            bits = min((2 * times).bit_length(), BITS)
            with scratch.another() as inner:
                split = [store.smaller(inner, bits) for store in stores]
                for store, tables in zip(split, pieces, strict=True):
                    while tables:
                        store.add(tables.pop(0))
                for _, smaller in parts(split, room, inner):
                    yield number, smaller
                    del smaller
                del split
        else:
            yield number, pieces
        del pieces
        for store, size in zip(stores, sizes, strict=True):
            store.let_go(size)


def row_hash(columns, rows):
    """행마다의 해시. 같은 값이면 어느 표에 있든 같다."""
    total = np.zeros(rows, np.uint64)
    for column in columns:
        chunks = column.chunks if isinstance(column, pa.ChunkedArray) else [column]
        first = 0
        for chunk in chunks:
            _mix(total[first : first + len(chunk)], _hash(chunk))
            first += len(chunk)
    return total


def _hash(array):
    if isinstance(array.type, pa.BaseExtensionType):
        array = array.storage
    if pa.types.is_dictionary(array.type):
        array = array.dictionary_decode()
    array = same_bits(array)
    kind, rows = array.type, len(array)
    if not rows:
        return np.zeros(0, np.uint64)
    if pa.types.is_fixed_size_binary(kind):
        array = array.cast(pa.binary())
        kind = array.type
    if pa.types.is_boolean(kind):
        array = array.cast(pa.uint8())
        kind = array.type
    if pa.types.is_large_string(kind) or pa.types.is_large_binary(kind):
        array = array.cast(pa.binary() if pa.types.is_large_binary(kind) else pa.string())
        kind = array.type
    if pa.types.is_string(kind) or pa.types.is_binary(kind):
        _, ends, content = array.buffers()
        ends = np.frombuffer(ends, np.int32, rows + 1, 4 * array.offset)
        content = np.frombuffer(content, np.uint8) if content else np.empty(0, np.uint8)
        result = _hash_bytes(content, ends)
    elif pa.types.is_primitive(kind) or pa.types.is_decimal(kind):
        width = kind.bit_width // 8
        values = np.frombuffer(array.buffers()[1], np.uint8, rows * width, width * array.offset)
        words = values.view(f"u{min(width, 8)}").reshape(rows, -1).astype(np.uint64)
        result = words[:, 0].copy()
        for i in range(1, words.shape[1]):
            _mix(result, words[:, i])
    else:
        # 모르는 자료형은 모두 한 조각으로 보낸다. 느려도 결과는 맞다.
        return np.zeros(rows, np.uint64)
    if array.null_count:
        result[array.is_null().to_numpy(zero_copy_only=False)] = NULL
    return result


@njit(cache=True, nogil=True)
def _hash_bytes(content, ends):
    result = np.empty(len(ends) - 1, np.uint64)
    for row in range(len(result)):
        value = np.uint64(14695981039346656037)
        for at in range(ends[row], ends[row + 1]):
            value = (value ^ np.uint64(content[at])) * np.uint64(1099511628211)
        result[row] = value
    return result


@njit(cache=True, nogil=True)
def _mix(total, more):
    """total에 more를 섞는다. 이웃한 숫자도 전혀 다른 값이 되게 흩는다."""
    for i in range(len(total)):
        value = total[i] * np.uint64(31) + more[i] + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        total[i] = value ^ (value >> np.uint64(31))
