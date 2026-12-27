"""파일을 한 번에 얼마나, 몇이서 읽을지. 처리하는 동안 바뀔 수 있다(tuning.py)."""

import os
import time
from concurrent.futures import ThreadPoolExecutor

from gpuprep.conveyor import undisturbed

# 한 스레드가 이보다 적게 읽으면 나누는 이득이 없다.
SMALLEST_PIECE = 4 * 1024 * 1024
MOST_READERS = 8


class Reading:
    def __init__(self, chunk_size):
        self.chunk_size = chunk_size
        self.readers = 1
        # 파일에서 가져오는 데만 든 시간. 줄의 끝을 찾는 일 등은 읽는 양이 같아도 나눌 수 없다.
        self.seconds = 0
        self._pool = None

    def fill(self, file, data):
        """file의 지금 위치부터 data를 채우고, 몇 바이트를 채웠는지 준다."""
        began = time.perf_counter()
        count = min(self.readers, len(data) // SMALLEST_PIECE)
        filled = self._together(file, data, count) if count > 1 else 0
        # 한 번에 요청한 만큼 다 주지 않는 파일 시스템도 있다.
        while filled < len(data) and (more := file.readinto(data[filled:])):
            filled += more
        self.seconds += time.perf_counter() - began
        return filled

    def _together(self, file, data, count):
        if self._pool is None:
            self._pool = ThreadPoolExecutor(MOST_READERS, "gpuprep-read")
        start, size = file.tell(), -(-len(data) // count)

        def read(first):
            piece, filled = data[first : first + size], 0
            while filled < len(piece):
                more = os.preadv(file.fileno(), [piece[filled:]], start + first + filled)
                if not more:
                    break
                filled += more
            return filled

        begins = range(0, len(data), size)
        with undisturbed():
            running = [self._pool.submit(read, first) for first in begins]
        filled = 0
        for first, one in zip(begins, running, strict=True):
            # 앞 조각이 덜 찼으면 파일이 거기서 끝난 것이다. 뒤의 조각은 세지 않는다.
            if filled == first:
                filled += one.result()
        for one in running:
            one.result()
        file.seek(start + filled)
        return filled

    def close(self):
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None
