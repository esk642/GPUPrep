"""청크 하나를 여러 CPU 스레드가 나눠 계산한다. 잠금을 푸는 Numba와 Arrow의 계산에만 쓸모가 있다."""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np

from gpuprep.conveyor import undisturbed

# 이보다 작으면 나누는 비용이 더 크다.
BYTES_PER_THREAD = 1 << 20


def split_count(size):
    """size바이트를 몇 조각으로 나누면 좋은지."""
    return max(1, min(os.cpu_count() or 1, size // BYTES_PER_THREAD))


def over_rows(work, rows, size, ends=None):
    """행을 이어진 조각으로 나눠 work(첫 행, 끝 행)를 함께 돌린다. 결과는 조각의 순서다.

    size는 모두 몇 바이트를 다루는지다. 행마다 크기가 다르면 ends(행마다 시작하는 자리와 맨 끝)를
    준다. 그러면 행의 수가 아니라 크기가 비슷하게 나눈다.
    """
    count = split_count(size)
    if ends is None:
        edges = np.linspace(0, rows, count + 1, dtype=np.int64)
    else:
        inner = ends[0] + np.arange(1, count) * (int(ends[-1] - ends[0]) // count)
        edges = np.concatenate([[0], np.searchsorted(ends[:-1], inner), [rows]])
    edges = edges.tolist()
    return together(lambda piece: work(*piece), list(zip(edges[:-1], edges[1:], strict=True)))


def together(work, pieces):
    """조각마다 work를 함께 돌린다. 결과는 조각의 순서다."""
    if len(pieces) == 1:
        return [work(pieces[0])]
    with undisturbed():
        answers = _pool().map(work, pieces)
    return list(answers)


@cache
def _pool():
    return ThreadPoolExecutor(os.cpu_count(), "compute")


if hasattr(os, "register_at_fork"):
    # fork로 만든 프로세스에는 스레드가 따라오지 않는다. 그대로 쓰면 영영 기다린다.
    os.register_at_fork(after_in_child=_pool.cache_clear)
