"""처음부터 차례로 읽어야 하는 파일을 레코드가 끊기지 않는 덩어리로 나눈다."""

import os

import numpy as np

# 레코드 하나가 청크보다 길면 읽는 양을 두 배씩 늘리는데, 한 번에 이보다 많이 늘리지는 않는다.
LARGEST_READ = 256 * 1024 * 1024


def read_blocks(path, start, allocate, reading, split, on_read=None, unzipped=None):
    """(바이트, split이 찾은 것, 끝나는 파일 위치)를 차례로 내보낸다.

    split(data, position, at_end)은 온전한 레코드가 몇 바이트까지인지와 찾은 것을 돌려준다.
    남은 뒷부분은 다음에 읽은 내용과 이어 붙이고, 파일이 끝났으면 at_end로 한 번 더 묻는다.
    reading(reading.py)은 한 번에 읽을 양이고, 읽는 동안 바뀔 수 있다.
    allocate는 메모리를 주는 함수, on_read는 파일에서 읽은 위치를 알릴 함수다. 압축한 파일이면
    start부터 풀어 주는 Unzipped(gunzip.py)를 넘긴다. 위치는 모두 푼 내용에서의 위치가 된다.
    """
    with unzipped or open(path, "rb", buffering=0) as file:
        position = start
        if unzipped is None:
            file.seek(start)
            size = os.fstat(file.fileno()).st_size
        rest = np.empty(0, np.uint8)
        wanted = reading.chunk_size
        while True:
            # 남은 것보다 크게 잡지 않는다. GPU로 보낼 메모리는 잡는 데 64MB마다 10ms 넘게 든다.
            # 읽는 동안 파일이 길어질 수 있으므로 0으로 두지는 않는다.
            # 압축한 파일은 풀어 보기 전에는 얼마나 남았는지 모른다.
            left = wanted if unzipped else max(size - position - len(rest), 4096)
            data = allocate(len(rest) + min(wanted, left))
            data[: len(rest)] = rest
            filled = len(rest)
            if unzipped is None:
                filled += reading.fill(file, data[filled:])
            while unzipped and filled < len(data) and (more := file.readinto(data[filled:])):
                filled += more
            at_end = filled == len(rest)
            if at_end and not filled:
                return
            data = data[:filled]
            if on_read:
                on_read(unzipped.read_until if unzipped else position + filled)
            used, found = split(data, position, at_end)
            position += used
            rest = data[used:].copy()
            # 레코드가 끝나지 않으면 처음부터 다시 훑는다. 같은 양씩 늘리면 걸리는 시간이 길이의
            # 제곱으로 늘어난다.
            wanted = reading.chunk_size
            if not used:
                wanted = max(wanted, min(len(rest), LARGEST_READ))
            if used:
                yield data[:used], found, position
            if at_end:
                return
