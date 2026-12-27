"""기록의 길이가 제각각이라 처음부터 차례로 찾아야 하는 형식(FASTQ, WARC)이 함께 쓰는 읽기.

기록이 어디 있는지 찾고 온전한지 확인하는 일은 CPU가 하고, 찾은 뒤의 해석은 모든 기록을 한꺼번에
한다. gzip으로 압축한 파일은 풀면서 읽는다(gunzip.py).
"""

import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

from gpuprep.errors import FileFormatError
from gpuprep.formats.blocks import read_blocks
from gpuprep.formats.gunzip import STEP, Unzipped
from gpuprep.formats.sampling import LONGEST_RECORD


@dataclass
class Chunk:
    data: np.ndarray
    places: np.ndarray  # 기록마다 find()가 찾은 자리들. 첫 칸은 시작하는 자리다.
    end: int
    after: list

    @property
    def pieces(self):
        return len(self.places)

    def part(self, first, last):
        begin = self.places[first, 0] if first < last else 0
        stop = self.places[last, 0] if last < len(self.places) else len(self.data)
        return self.data[begin:stop], self.places[first:last] - begin


class RecordReader:
    """형식마다 정할 것

    schema
    PLACES                          기록 하나에서 찾는 자리의 수
    find(data, position, at_end)    (온전한 기록이 끝나는 곳, 기록마다의 자리들). 잘못된 기록이
                                    있으면 오류를 낸다. position은 파일(압축을 푼 것)에서의 위치다.
    decoder(schema, device)         decode(data, places)가 있는 해석기
    """

    guessed = blank = frozenset()

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        self.size = self.path.stat().st_size
        with open(self.path, "rb") as file:
            # 이름이 아니라 내용을 본다. 풀어 놓고 이름을 바꾸지 않은 파일도 흔하다.
            self.is_zipped = file.read(2) == b"\x1f\x8b"

    def open(self, columns, device, reading):
        schema = pa.schema([field for field in self.schema if field.name in columns])
        return RecordSource(self, schema, device, reading)

    def first_bytes(self, size):
        """내용의 앞부분. 압축이 손상됐는지는 읽을 때 알린다."""
        with open(self.path, "rb") as file:
            if not self.is_zipped:
                return file.read(size)
            try:
                return zlib.decompressobj(31).decompress(file.read(STEP), size)
            except zlib.error:
                return b""

    def broken(self, position, problem):
        where = "압축을 푼 내용의 " if self.is_zipped else ""
        return FileFormatError(f"{self.name}의 {where}{position:,}바이트 위치에서 {problem}")


class RecordSource:
    def __init__(self, reader, schema, device, reading):
        self._reader = reader
        self._reading = reading
        self._pinned = None
        if device == "gpu":
            from gpuprep.gpu.kernels import PinnedMemory

            self._pinned = PinnedMemory()
        self._decoder = reader.decoder(schema, device)

    def _allocate(self, size):
        return np.empty(size, np.uint8) if self._pinned is None else self._pinned.allocate(size)

    def chunks(self, on_read, after=(0, 0, 0)):
        """after는 gunzip.py의 place()다. 압축하지 않은 파일은 마지막 칸만 쓴다."""
        reader = self._reader
        unzipped = Unzipped(reader.path, after) if reader.is_zipped else None

        def split(data, position, at_end):
            used, places = reader.find(data, position, at_end)
            if not used and len(data) > LONGEST_RECORD:
                raise reader.broken(position, "시작한 기록이 1GB가 넘도록 끝나지 않습니다.")
            return used, places

        empty = True
        for data, places, end in read_blocks(
            *(reader.path, after[2], self._allocate, self._reading, split, on_read, unzipped)
        ):
            empty = False
            at = [0, 0, end] if unzipped is None else unzipped.place(end)
            yield Chunk(data, places, end if unzipped is None else unzipped.read_until, at)
        if empty:
            places = np.empty((0, reader.PLACES), np.int64)
            yield Chunk(np.empty(0, np.uint8), places, reader.size, list(after))

    def decode(self, chunk, first, last):
        return self._decoder.decode(*chunk.part(first, last))

    def close(self):
        if self._pinned is not None:
            self._pinned.close()
