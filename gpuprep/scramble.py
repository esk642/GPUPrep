"""값을 고르게 흩어진 수로 바꾸기. 무작위로 고르고 섞고 나누는 일과 hash()가 쓴다.

행의 번호나 열의 값에서 바로 구하므로, 청크를 어떻게 나누고 어디서 계산해도 같은 수가 나온다.
암호에 쓸 수 있는 것은 아니다. GPU용은 gpu/scramble.py에 있고 규칙이 같으니 함께 고친다.
"""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numba import njit

from gpuprep.threads import over_rows

ALL = 2**64 - 1
STEP = 0x9E3779B97F4A7C15

# 열마다 맨 앞에 섞는 수. 빈 값과 0, 빈 글자가 서로 다른 수가 된다.
MISSING, NUMBER, TEXT = 0, 1, 2

# 단위가 달라도 같은 시각이면 같은 수가 되게 나노초로 맞춘다. 넘쳐도 같은 시각은 같게 넘친다.
NANOSECONDS = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}


def start(*numbers):
    """seed 같은 수 몇 개로 정해지는 첫 값."""
    state = 0
    for number in numbers:
        state = (state + STEP & ALL) ^ number
        state = (state ^ state >> 30) * 0xBF58476D1CE4E5B9 & ALL
        state = (state ^ state >> 27) * 0x94D049BB133111EB & ALL
        state ^= state >> 31
    return state


def check(kind):
    """이 자료형의 값을 섞을 수 있는지. 숫자면 정수로 읽은 뒤에 곱할 수를 돌려준다."""
    if kind in (pa.string(), pa.binary()):
        return None
    if pa.types.is_integer(kind) or kind in (pa.bool_(), pa.date32()):
        return 1
    if pa.types.is_timestamp(kind):
        return NANOSECONDS[kind.unit]
    if pa.types.is_floating(kind):
        raise TypeError(
            "소수는 같아 보여도 끝자리가 다를 수 있어 쓸 수 없습니다. .to_int()나 .to_text()로 "
            "먼저 바꿔 주세요"
        )
    raise TypeError(f"{kind}에는 쓸 수 없습니다. 정수, 글자, 날짜로 된 열을 써 주세요")


def scrambled(columns, first):
    """행마다 64비트 수 하나. first에서 시작해 열의 값을 차례로 섞는다."""
    rows = len(columns[0])
    states = np.full(rows, first, np.uint64)
    for column in columns:
        times = check(column.type)
        valid = column.is_valid().to_numpy(zero_copy_only=False)
        if times is None:
            _, ends, content = column.buffers()
            ends = np.frombuffer(ends or b"\0" * 4, np.int32)[column.offset :][: rows + 1]
            content = np.frombuffer(content or b"", np.uint8)
            size = int(ends[-1] - ends[0]) + 8 * rows

            def work(a, b, content=content, ends=ends, valid=valid):
                _stir_texts(content, ends[a : b + 1], valid[a:b], states[a:b])

            over_rows(work, rows, size, ends)
            continue
        numbers = _as_words(column) * np.uint64(times)

        def work(a, b, numbers=numbers, valid=valid):
            _stir_numbers(numbers[a:b], valid[a:b], states[a:b])

        over_rows(work, rows, 8 * rows)
    return states


def _as_words(column):
    if column.type != pa.uint64():
        # 날짜는 32비트 정수로만 바로 읽을 수 있다.
        column = column.cast(pa.int32()) if column.type == pa.date32() else column
        column = column.cast(pa.int64())
    return pc.fill_null(column, 0).to_numpy(zero_copy_only=False).astype(np.uint64)


def fractions(states):
    """0 이상 1 미만의 소수."""
    return (states >> np.uint64(11)) * 2.0**-53


@njit(inline="always")
def _mix(state, word):
    state = (state + np.uint64(STEP)) ^ word
    state = (state ^ state >> np.uint64(30)) * np.uint64(0xBF58476D1CE4E5B9)
    state = (state ^ state >> np.uint64(27)) * np.uint64(0x94D049BB133111EB)
    return state ^ state >> np.uint64(31)


@njit(cache=True, nogil=True)
def _stir_numbers(numbers, valid, states):
    for row in range(len(states)):
        if valid[row]:
            states[row] = _mix(_mix(states[row], np.uint64(NUMBER)), numbers[row])
        else:
            states[row] = _mix(states[row], np.uint64(MISSING))


@njit(cache=True, nogil=True)
def _stir_texts(content, ends, valid, states):
    for row in range(len(states)):
        if not valid[row]:
            states[row] = _mix(states[row], np.uint64(MISSING))
            continue
        at, end = np.int64(ends[row]), np.int64(ends[row + 1])
        state = _mix(_mix(states[row], np.uint64(TEXT)), np.uint64(end - at))
        # 여덟 바이트씩 작은 자리부터 읽는다. 모자라는 자리는 0이다.
        while at < end:
            word = np.uint64(0)
            for i in range(min(end - at, 8)):
                word |= np.uint64(content[at + i]) << np.uint64(8 * i)
            state = _mix(state, word)
            at += 8
        states[row] = state
