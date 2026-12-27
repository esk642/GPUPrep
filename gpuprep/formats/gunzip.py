"""gzip으로 압축한 파일을 풀면서 읽는다.

gzip 파일은 따로 압축한 조각 여러 개를 이은 것일 수 있다. bgzip이 만든 유전체 파일은 64KB마다, 웹
기록은 기록마다 한 조각이다. 조각끼리는 서로 몰라도 풀 수 있어서 여러 스레드가 함께 푼다. 어디서
시작하는지는 적혀 있지 않으므로 시작처럼 보이는 곳부터 풀어 보고, 앞 조각이 정확히 거기서 끝났을
때만 쓴다. 한 조각뿐인 파일은 앞에서부터 차례로 풀 수밖에 없다.
"""

import os
import zlib
from collections import deque

import numpy as np
import pyarrow as pa
from isal import isal_zlib

from gpuprep.errors import FileFormatError
from gpuprep.threads import split_count, together

MAGIC = b"\x1f\x8b\x08"
# 압축된 채로 한 번에 읽는 양.
READ = 8 * 1024 * 1024
# 스레드 하나가 이만큼 풀면 멈춘다. 아주 잘 압축된 파일이 메모리를 채우지 않게 한다.
MOST_AT_ONCE = 32 * 1024 * 1024
# 푼 것을 이만큼씩 담는다.
BLOCK = 1024 * 1024
# 풀 때 한 번에 넘기는 양. 조각이 끝나면 zlib이 남은 것을 복사하므로 작아야 한다.
STEP = 64 * 1024

WHOLE, NEEDS_MORE, TOO_LARGE = range(3)


class Unzipped:
    """풀린 내용을 차례로 주는 파일. 이어 읽을 자리는 place()가 알려준다."""

    def __init__(self, path, place=(0, 0, 0)):
        """place는 (조각이 시작하는 파일 위치, 그 조각에서 건너뛸 바이트 수, 풀린 내용의 위치)."""
        self._name = os.path.basename(path)
        self._at, skip, position = place
        self._file = open(path, "rb", buffering=0)
        self._unzipping = None
        self._rest = b""
        self._ready = deque()
        # 풀어 둔 내용의 끝 위치와, 조각마다 (풀린 내용에서 시작하는 위치, 파일 위치).
        self._made = position - skip
        self._pieces = deque([(self._made, self._at)])
        while skip:
            while not self._ready:  # 풀었는데 나온 것이 없을 때도 있다.
                if not self._unzip():
                    raise self._broken("중간에 끊겼습니다")
            first = self._ready.popleft()
            if len(first) > skip:
                self._ready.appendleft(first[skip:])
            skip -= min(skip, len(first))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._file.close()

    @property
    def read_until(self):
        """지금까지 읽은, 압축된 파일에서의 위치."""
        return self._at

    def place(self, position):
        """풀린 내용의 position부터 이어 읽으려면 넘겨야 할 place. position은 줄어들지 않는다."""
        while len(self._pieces) > 1 and self._pieces[1][0] <= position:
            self._pieces.popleft()
        start, at = self._pieces[0]
        return [at, position - start, position]

    def readinto(self, place):
        while not self._ready:
            if not self._unzip():
                return 0
        first = self._ready.popleft()
        size = min(len(first), len(place))
        place[:size] = np.frombuffer(first, np.uint8, size)
        if size < len(first):
            self._ready.appendleft(memoryview(first)[size:])
        return size

    def _unzip(self):
        """조금 더 풀어 둔다. 파일이 끝났으면 거짓이다."""
        if self._unzipping is not None:
            self._go_on()
            return True
        self._file.seek(self._at)
        data = self._file.read(READ)
        if data[:1] == b"\0":  # 테이프에 맞추려고 조각 뒤를 0으로 채운 파일이 있다.
            self._at += len(data) - len(data.lstrip(b"\0"))
            return True
        if not data:
            return False
        used = self._unzip_together(data)
        self._at += used
        if not used:
            # 이 조각은 한 번에 읽은 것보다 길다. 나눠서 푼다.
            self._add_piece(self._at)
            # 스레드 하나로 풀어야 해서 가장 빠른 것을 쓴다. 2GB 유전체 파일에서 zlib의 2.5배였다.
            self._unzipping = isal_zlib.decompressobj(31)
        return True

    def _add_piece(self, at):
        if self._pieces[-1] != (self._made, at):
            self._pieces.append((self._made, at))

    def _go_on(self):
        data = self._rest or self._file_from(self._at)
        if not data:
            raise self._broken("중간에 끊겼습니다")
        try:
            made = self._unzipping.decompress(data[:STEP], MOST_AT_ONCE)
        except isal_zlib.error as error:
            raise self._broken(f"풀 수 없습니다({error})") from error
        left = self._unzipping.unconsumed_tail or self._unzipping.unused_data
        used = min(len(data), STEP) - len(left)
        self._at += used
        self._rest = data[used:]
        self._keep(made)
        if self._unzipping.eof:
            self._unzipping, self._rest = None, b""

    def _file_from(self, at):
        self._file.seek(at)
        return memoryview(self._file.read(READ))

    def _keep(self, made):
        if len(made):
            self._ready.append(made)
            self._made += len(made)

    def _unzip_together(self, data):
        """data에 온전히 든 조각들을 푼다. 거기까지의 바이트 수를 준다."""
        count = split_count(8 * len(data))
        # 마지막 조각은 온전히 들었는지 알 수 없어서 따로 푼다.
        last = max(data.rfind(MAGIC), 0)
        starts = [0]
        for i in range(1, count):
            found = data.find(MAGIC, max(i * last // count, starts[-1] + 1), last)
            if found < 0:
                break
            starts.append(found)
        if last:
            starts.append(last)
        ends = [*starts[1:], len(data)]
        view, packed = memoryview(data), pa.py_buffer(data)

        def work(part):
            start, end = part
            if start == last:
                return _unzip_pieces(view, start, end)
            made = _unzip_whole(packed.slice(start, end - start))
            return None if made is None else ([(start, made)], end, WHOLE)

        done = together(work, list(zip(starts, ends, strict=True)))
        at = 0
        for start, end, found in zip(starts, ends, done, strict=True):
            if end <= at:  # 조각의 시작처럼 보였을 뿐이다.
                continue
            # 앞 조각이 이 구간의 중간에서 끝났거나, 온전한 조각들이 아니었다.
            if start < at or found is None:
                found = _unzip_pieces(view, at, end)
            pieces, at, state = found
            for begin, made in pieces:
                self._add_piece(self._at + begin)
                for part in made:
                    self._keep(part)
            if isinstance(state, zlib.error):
                self._at += at
                raise self._broken(f"풀 수 없습니다({state})")
            if state != WHOLE:
                break
        return at

    def _broken(self, problem):
        return FileFormatError(
            f"{self._name}의 {self._at:,}바이트 위치에서 압축이 {problem}. 받다가 끊긴 "
            "파일이면 다시 받아 주세요."
        )


def _unzip_whole(packed):
    """처음부터 끝까지가 온전한 조각들이면 모두 푼 것. 아니면 None.

    파이썬의 zlib은 조각마다 잠금을 주고받아서 스레드를 늘려도 빨라지지 않았다. Arrow는 이어진
    조각을 잠금 없이 푼다. 대신 어디서 잘못됐는지는 알려주지 않는다.
    """
    made, room = [], MOST_AT_ONCE
    file = pa.CompressedInputStream(pa.BufferReader(packed), "gzip")
    try:
        while True:
            place = np.empty(BLOCK, np.uint8)
            size = file.readinto(place)
            if not size:
                return made
            made.append(place[:size])
            room -= size
            if room < 0:
                return None
    except OSError:
        return None


def _unzip_pieces(data, at, end):
    """at에서 시작해 end에 닿을 때까지 조각들을 푼다. ([(시작, 풀린 것들)], 멈춘 자리, 이유)."""
    pieces, room = [], MOST_AT_ONCE
    while at < end:
        unzipping, made, here = zlib.decompressobj(31), [], at
        while not unzipping.eof:
            part = data[here : here + STEP]
            if not part:
                return pieces, at, NEEDS_MORE
            try:
                made.append(unzipping.decompress(part, max(room, 1)))
            except zlib.error as error:
                return pieces, at, error
            room -= len(made[-1])
            here += len(part)
            if unzipping.unconsumed_tail or room <= 0 and not unzipping.eof:
                return pieces, at, TOO_LARGE
        pieces.append((at, made))
        at = here - len(unzipping.unused_data)
        while at < len(data) and not data[at]:
            at += 1
    return pieces, at, WHOLE
