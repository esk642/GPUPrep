"""저장해 둔 표를 학습할 때 NumPy 배열로 꺼낸다."""

from contextlib import closing

import numpy as np
import pyarrow as pa

from gpuprep.arrays import is_array
from gpuprep.conveyor import Ahead
from gpuprep.errors import ExpressionError


def epochs(makes, size, drop_last):
    """makes의 함수마다 한 에폭의 RecordBatch들을 만든다. 차례로 배치로 나눠 내보낸다.

    섞는 데는 시간이 걸린다. 한 에폭이 나오기 시작하면 다음 것을 준비해 학습이 기다리지 않게 한다.
    """
    makes = iter(makes)

    def start():
        make = next(makes, None)
        if make is None:
            return None

        def pieces():
            with closing(make()) as made:
                yield from made

        return Ahead(pieces()).__enter__()

    now = start()
    following = None
    try:
        while now is not None:
            has_begun = False
            with closing(batches(iter(now), size, drop_last)) as found:
                for batch in found:
                    if not has_begun:
                        has_begun, following = True, start()
                    yield batch
            now.__exit__()
            now, following = following if has_begun else start(), None
    finally:
        for one in (now, following):
            if one is not None:
                one.__exit__()


def batches(pieces, size, drop_last):
    """RecordBatch들을 size행씩 다시 나눠, 열 이름마다 NumPy 배열이 든 dict로 내보낸다."""
    waiting, rows = [], 0
    # 중간에 그만두면 앞질러 읽던 스레드와 파일도 그 자리에서 정리한다.
    with closing(pieces):
        for piece in pieces:
            while piece.num_rows:
                taken = piece.slice(0, size - rows)
                piece = piece.slice(taken.num_rows)
                waiting.append(taken)
                rows += taken.num_rows
                if rows == size:
                    yield _as_numpy(waiting)
                    waiting, rows = [], 0
            del piece
        if rows and not drop_last:
            yield _as_numpy(waiting)


def _as_numpy(pieces):
    found = {}
    for name in pieces[0].schema.names:
        parts = [_values(name, piece.column(name)) for piece in pieces]
        # 언제나 새로 담는다. Arrow의 메모리를 그대로 주면 PyTorch가 바꿀 수 없다고 경고한다.
        found[name] = np.concatenate(parts)
    return found


def _values(name, values):
    """열 하나. 글자, 목록, 객체처럼 크기가 제각각인 것은 파이썬 값이 든 배열이 된다."""
    kind = values.type
    if is_array(kind):
        _need_all(name, values)
        return values.to_numpy()
    if pa.types.is_list(kind):
        plain = pa.types.is_integer(kind.value_type) or pa.types.is_floating(kind.value_type)
        rows = np.empty(len(values), object)
        for row, value in enumerate(values):
            if value.is_valid:
                inside = value.values
                rows[row] = _values(name, inside).copy() if plain else inside.to_pylist()
        return rows
    if pa.types.is_integer(kind) or pa.types.is_boolean(kind):
        _need_all(name, values)
    numbers = pa.types.is_primitive(kind) and not pa.types.is_time(kind)
    if numbers or pa.types.is_boolean(kind):
        return values.to_numpy(zero_copy_only=False)
    rows = np.empty(len(values), object)
    rows[:] = values.to_pylist()
    return rows


def _need_all(name, values):
    """빈 값을 담을 수 없는 자료형. 0으로 채우면 사용자가 알 길이 없다."""
    if values.null_count:
        filling = f' with_columns({name}=col("{name}").fill_null(0))으로 채우거나'
        raise ExpressionError(
            f"{name!r} 열에 빈 값이 있어 {values.type}의 NumPy 배열로 만들 수 없습니다. 먼저"
            f'{"" if is_array(values.type) else filling} drop_nulls("{name}")로 빼 주세요.'
        )
