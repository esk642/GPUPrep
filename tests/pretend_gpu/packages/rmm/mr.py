"""가짜 rmm.mr. 살아 있는 버퍼의 크기를 실제로 세고, 상한을 넘으면 진짜처럼 MemoryError를 낸다.

자원은 겹겹이 쌓는다. 바깥 것이 세거나 막고, 맨 안쪽 것이 VRAM을 잡는다.
"""

import threading
from dataclasses import dataclass

from pretend_device import Memory

# 상한은 할당을 이 크기로 올림해서 센다(librmm의 CUDA_ALLOCATION_ALIGNMENT).
ALIGNMENT = 256


class CudaMemoryResource:
    """풀 없이 바로 잡는다. 아무것도 정하지 않았을 때의 자원."""

    def _take(self, size):
        return Memory(size)

    def _give_back(self, size):
        pass


class CudaAsyncMemoryResource(CudaMemoryResource):
    """진짜는 해제한 것을 모아 두고 다시 쓴다. 그 빈틈이 드는 양은 흉내 내지 않는다."""


class _Adaptor:
    def __init__(self, upstream_mr):
        if not hasattr(upstream_mr, "_take"):
            raise TypeError("upstream_mr은 메모리 자원이어야 합니다.")
        self.upstream_mr = upstream_mr
        # 잠근 채로 쓰레기 수집이 돌면 같은 스레드가 다른 배열을 해제하러 다시 들어온다.
        self._lock = threading.RLock()


class LimitingResourceAdaptor(_Adaptor):
    def __init__(self, upstream_mr, allocation_limit):
        super().__init__(upstream_mr)
        self._limit = allocation_limit
        self._used = 0

    def get_allocated_bytes(self):
        return self._used

    def get_allocation_limit(self):
        return self._limit

    def _take(self, size):
        whole = -(-size // ALIGNMENT) * ALIGNMENT
        with self._lock:
            if self._used + whole > self._limit:
                raise MemoryError("std::bad_alloc: out_of_memory: Exceeded memory limit")
            self._used += whole
        try:
            return self.upstream_mr._take(size)
        except BaseException:
            self._give_back(size)
            raise

    def _give_back(self, size):
        with self._lock:
            self._used -= -(-size // ALIGNMENT) * ALIGNMENT


@dataclass
class Statistics:
    current_bytes: int = 0
    current_count: int = 0
    peak_bytes: int = 0
    peak_count: int = 0
    total_bytes: int = 0
    total_count: int = 0

    def _add(self, size, count):
        self.current_bytes += size
        self.current_count += count
        if count > 0:
            self.total_bytes += size
            self.total_count += count
            self.peak_bytes = max(self.peak_bytes, self.current_bytes)
            self.peak_count = max(self.peak_count, self.current_count)


class StatisticsResourceAdaptor(_Adaptor):
    """push_counters()부터 pop_counters()까지는 0부터 다시 센다. 끝나면 바깥 것에 더한다."""

    def __init__(self, upstream_mr):
        super().__init__(upstream_mr)
        self._counters = [Statistics()]

    @property
    def allocation_counts(self):
        with self._lock:
            return Statistics(**vars(self._counters[-1]))

    def push_counters(self):
        with self._lock:
            self._counters.append(Statistics())
            return Statistics(**vars(self._counters[-2]))

    def pop_counters(self):
        with self._lock:
            if len(self._counters) < 2:
                raise IndexError("push_counters()를 부른 적이 없습니다.")
            inner, outer = self._counters.pop(), self._counters[-1]
            outer.peak_bytes = max(outer.peak_bytes, outer.current_bytes + inner.peak_bytes)
            outer.peak_count = max(outer.peak_count, outer.current_count + inner.peak_count)
            outer.current_bytes += inner.current_bytes
            outer.current_count += inner.current_count
            outer.total_bytes += inner.total_bytes
            outer.total_count += inner.total_count
            return inner

    def _take(self, size):
        memory = self.upstream_mr._take(size)
        with self._lock:
            self._counters[-1]._add(size, 1)
        return memory

    def _give_back(self, size):
        self.upstream_mr._give_back(size)
        with self._lock:
            self._counters[-1]._add(-size, -1)


_current = CudaMemoryResource()


def get_current_device_resource():
    return _current


def set_current_device_resource(mr):
    global _current
    if not hasattr(mr, "_take"):
        raise TypeError("메모리 자원이 아닙니다.")
    _current = mr
