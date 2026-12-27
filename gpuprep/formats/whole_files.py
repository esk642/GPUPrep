"""파일 하나가 한 행인 형식(그림, 소리)이 함께 쓰는 읽기.

내용은 풀지 않고 파일의 바이트 그대로 둔다. 푼 것은 파일의 열 배가 넘기도 하고, 크기를 맞추기 전에는
대부분 버려질 값이다. 푸는 일은 식의 resize()와 resample()이 크기를 맞추면서 함께 한다.
"""

import os
from collections import deque
from dataclasses import dataclass
from itertools import accumulate

import numpy as np
import pyarrow as pa

from gpuprep.errors import FileFormatError

# 작은 파일을 하나씩 읽으면 디스크를 기다리는 시간이 대부분이다. 곧 읽을 파일을 운영체제에 미리
# 알리면 기다리는 동안 함께 읽어 둔다. 스레드 여러 개로 읽는 것은 파이썬의 잠금을 서로 기다리느라
# 몇 배 느렸다.
READ_AHEAD = 32

# 내용은 읽지 않고 크기나 길이만 알아볼 때 미리 읽어 둘 양.
FIRST_LOOK = 1 << 16

# Arrow의 바이트 열 하나에 담을 수 있는 양.
MOST_BYTES = 2**31 - 1

# 아주 작은 파일이 많아도 청크 하나가 끝없이 커지지 않게 한다.
MOST_FILES = 16384


@dataclass
class Chunk:
    first: int
    pieces: int
    end: int
    rows: pa.RecordBatch

    @property
    def after(self):
        return self.first + self.pieces


class WholeFiles:
    """형식마다 schema와 바이트를 담는 열 content, 풀지 않고 아는 값을 구하는 measure를 정한다."""

    # 파일마다 Reader를 만들면 백만 개를 열 수 없어서, 한꺼번에 받는다.
    READS_MANY = True
    guessed = blank = frozenset()

    def __init__(self, paths):
        self.paths = paths
        self.name = paths[0].name + (f" 외 {len(paths) - 1}개" if len(paths) > 1 else "")
        self.sizes = [os.stat(path).st_size for path in paths]
        self.size = sum(self.sizes)
        self.rows = len(paths)

    def open(self, columns, device, reading):
        return WholeFileSource(self, columns, device, reading)


class WholeFileSource:
    def __init__(self, reader, columns, device, reading):
        self._reader = reader
        self._paths, self._sizes = reader.paths, reader.sizes
        self._schema = pa.schema([field for field in reader.schema if field.name in columns])
        self._device = device
        self._reading = reading

    def chunks(self, on_read, after=0):
        first, position = after, sum(self._sizes[:after])
        while first < len(self._paths):
            last, size = first, 0
            most = min(self._reading.chunk_size, MOST_BYTES)
            while last < len(self._paths) and last - first < MOST_FILES:
                if last > first and size + self._sizes[last] > most:
                    break
                size += self._sizes[last]
                last += 1
            rows = self._read(first, last)
            position += size
            on_read(position)
            yield Chunk(first, last - first, position, rows)
            del rows
            first = last

    def _read(self, first, last):
        paths, reader = self._paths[first:last], self._reader
        names = self._schema.names
        columns = {}
        if "path" in names:
            columns["path"] = _texts(paths)
        place = None
        if reader.content in names:
            ends = np.fromiter(accumulate(self._sizes[first:last], initial=0), np.int64)
            if ends[-1] > MOST_BYTES:
                raise FileFormatError(
                    f"{paths[0]}은(는) 2GB가 넘어 읽을 수 없습니다. 더 작게 나눠 저장하거나 읽을 "
                    "파일에서 빼 주세요."
                )
            data = np.empty(ends[-1], np.uint8)
            place = memoryview(data)
            buffers = [None, pa.py_buffer(ends.astype(np.int32)), pa.py_buffer(data)]
            columns[reader.content] = pa.Array.from_buffers(pa.binary(), len(paths), buffers)
        known = [name for name in names if name not in columns]
        found = []
        # 내용을 읽지 않으면 앞부분만 있으면 된다.
        for i, file in enumerate(_opened(paths, FIRST_LOOK if place is None else 0)):
            if place is not None:
                _fill(place[ends[i] : ends[i + 1]], file)
            if known:
                file.seek(0)
                found.append(reader.measure(file))
        for name in known:
            kind = self._schema.field(name).type
            columns[name] = pa.array([values.get(name) for values in found], kind)
        return pa.record_batch([columns[name] for name in names], schema=self._schema)

    def decode(self, chunk, first, last):
        rows = chunk.rows.slice(first, last - first)
        if self._device == "cpu":
            return rows
        from gpuprep.gpu.table import GpuTable

        return GpuTable.from_arrow(rows)

    def close(self):
        pass


def _texts(paths):
    names = [path.as_posix() for path in paths]
    try:
        return pa.array(names, pa.string())
    except UnicodeEncodeError as error:
        raise FileFormatError(
            f"이름이 UTF-8이 아닌 파일이 있어 path 열에 담을 수 없습니다: {error.object!r}. "
            "파일의 이름을 바꾸거나, select()로 path를 뺀 나머지 열만 골라 주세요."
        ) from error


def _opened(paths, size):
    """파일을 차례로 열어 준다. 곧 읽을 파일의 앞 size바이트(0이면 전부)를 미리 알려 둔다."""
    opened = deque()
    try:
        for i in range(len(paths) + READ_AHEAD):
            if i < len(paths):
                opened.append(open(paths[i], "rb", buffering=0))
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(opened[-1].fileno(), 0, size, os.POSIX_FADV_WILLNEED)
            if i >= READ_AHEAD and opened:
                with opened.popleft() as file:
                    yield file
    finally:
        for file in opened:
            file.close()


def _fill(place, file):
    filled = 0
    while filled < len(place) and (more := file.readinto(place[filled:])):
        filled += more
    if filled < len(place) or file.read(1):
        raise FileFormatError(
            f"{file.name}의 크기가 읽는 동안 바뀌었습니다. 다 저장된 뒤에 다시 실행해 주세요."
        )
