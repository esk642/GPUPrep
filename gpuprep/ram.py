"""RAM을 얼마나 쓸지 정하고, 모자라면 디스크를 빌려 쓴다.

읽고 저장하는 데 드는 양은 청크 크기에 따라 정해진다. 데이터에 따라 끝없이 커질 수 있는 것은
행을 모아 두는 단계(묶기, 앞 행 보기, 정렬, 합치기)뿐이다. 그래서 상한에서 읽고 저장하는 몫을 뺀
나머지를 그런 단계들이 나눠 갖고, 자기 몫을 넘으면 디스크로 보낸다.
"""

import mmap
import os
import tempfile
from itertools import groupby
from pathlib import Path

import pyarrow as pa

from gpuprep.errors import GPUPrepError

MB = 1024 * 1024

# 상한을 정하지 않으면 비어 있는 RAM의 이만큼까지 쓴다.
RAM_SHARE = 0.5
# 상한을 정했어도 비어 있는 RAM의 이만큼을 넘기지 않는다.
MOST_SHARE = 0.9
# 비어 있는 RAM을 알 수 없는 운영체제에서 쓸 값.
UNKNOWN_RAM = 8 * 1024 * MB

LARGEST_CHUNK, SMALLEST_CHUNK = 64 * MB, 8 * MB
# 상한이 작으면 청크도 상한의 이만큼으로 줄인다.
CHUNK_SHARE = 48

# 읽고 저장하는 데 드는 양: 고정으로 드는 양과, 청크 크기의 몇 배가 함께 있는지. 재서 정했다.
FIXED = {"cpu": 320 * MB, "gpu": 800 * MB}
CHUNKS_AT_ONCE = {"cpu": 8, "gpu": 9}
SMALLEST_ROOM = 128 * MB
# 메모리 관리자는 다 쓴 메모리를 바로 돌려주지 않는다. 표의 크기로 세는 몫은 그만큼 줄여 잡는다.
COUNTED = 0.65

# 디스크에서 읽은 것이 이만큼 쌓일 때마다 RAM에서 내려놓는다. 자주 하면 그만큼 느리다.
LET_GO_AT = 64 * MB


def available_ram():
    """지금 더 쓸 수 있는 RAM. 도커처럼 프로그램마다 따로 묶어 둔 곳에서는 그 안에서 남은 양이다."""
    free = UNKNOWN_RAM
    try:
        with open("/proc/meminfo") as file:
            for line in file:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1]) * 1024
    except OSError:
        pass
    return min([free, *_free_in_groups()])


def _free_in_groups(root="/sys/fs/cgroup", own="/proc/self/cgroup"):
    """리눅스가 프로그램 묶음(cgroup)마다 정해 둔 상한에서 남은 양. 상한은 겹겹이 있을 수 있다."""
    try:
        lines = Path(own).read_text().splitlines()
    except OSError:
        return
    for line in lines:
        _, kinds, place = line.split(":", 2)
        if not kinds:
            top, names = Path(root), ("memory.max", "memory.current", "")
        elif "memory" in kinds.split(","):
            top = Path(root) / "memory"
            names = ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_")
        else:
            continue
        here = top / place.lstrip("/")
        for folder in (here, *here.parents):
            if folder.is_relative_to(top):
                try:
                    limit, used = (int((folder / name).read_text()) for name in names[:2])
                    stat = dict(
                        line.split() for line in (folder / "memory.stat").read_text().splitlines()
                    )
                except (OSError, ValueError):
                    continue  # 상한이 없으면 숫자 대신 max라고 적혀 있다.
                # 파일을 읽느라 담아 둔 것은 필요하면 운영체제가 바로 거둬 간다.
                cached = sum(
                    int(stat.get(f"{names[2]}{kind}_file", 0)) for kind in ("inactive", "active")
                )
                yield max(limit - max(used - cached, 0), 0)


class Ram:
    """write() 한 번이 쓸 RAM. holders는 그것을 나눠 쓸, 행을 모아 두는 단계의 수."""

    def __init__(self, limit=None, folder=None, holders=1, chunk_size=None, check=None):
        self._folder = folder
        self._check = check
        self._limit = limit
        self._holds, self._holders = holders > 0, max(holders, 1)
        self._chosen_chunk_size = chunk_size
        self._available = available_ram()
        # 실제로 비어 있는 것보다 큰 상한을 그대로 믿으면 운영체제가 프로그램을 꺼 버린다.
        self._total = int(self._available * RAM_SHARE)
        if limit:
            self._total = min(limit, int(self._available * MOST_SHARE))
        self._device = "cpu"

    def scratch(self, make=None):
        return (make or Scratch)(self._folder, self._check)

    def use(self, device):
        """어디서 처리할지 정해지면 부른다. GPU를 켜는 데 드는 RAM이 따로 있다."""
        self._device = device
        if self._limit is not None and not self.is_enough_for(device):
            needed = _smallest(device) // MB
            raise GPUPrepError(
                f"RAM 상한이 너무 작습니다. {device.upper()}로 처리하려면 적어도 {needed}MB가 "
                f'필요합니다. ram="{needed}MB"처럼 더 크게 정해 주세요.'
            )

    def is_enough_for(self, device):
        return (self._limit or self._available) >= _smallest(device)

    @property
    def chunk_size_is_chosen(self):
        return self._chosen_chunk_size is not None

    @property
    def chunk_size(self):
        if self._chosen_chunk_size:
            return self._chosen_chunk_size
        return min(max(self._total // CHUNK_SHARE, SMALLEST_CHUNK), LARGEST_CHUNK)

    @property
    def spare_for_chunks(self):
        """읽는 중이거나 처리를 기다리는 청크에 쓸 수 있는 양. 행을 모으는 단계의 몫은 빼 둔다."""
        moving = CHUNKS_AT_ONCE[self._device] * self.chunk_size
        if self._holds:
            return moving
        return max(moving, self._total - FIXED[self._device])

    @property
    def room(self):
        """행을 모아 두는 단계 하나의 몫."""
        moving = FIXED[self._device] + CHUNKS_AT_ONCE[self._device] * self.chunk_size
        return max(int((self._total - moving) * COUNTED) // self._holders, SMALLEST_ROOM)


def _smallest(device):
    needed = FIXED[device] + CHUNKS_AT_ONCE[device] * SMALLEST_CHUNK + SMALLEST_ROOM / COUNTED
    return -int(-needed // (100 * MB)) * 100 * MB


def cost(table):
    """이 표를 키로 묶거나 찾는 동안 드는 RAM.

    표 자체보다 해시표와 행 번호가 더 크다. 그룹과 키가 1,600만 개일 때 잰 값에 맞췄다.
    """
    return 4 * table.nbytes + 150 * table.num_rows


class Held:
    """들고 있는 표들의 크기. 더해 가기만 해서 표가 아무리 많아도 다시 훑지 않는다."""

    # Arrow의 글자 열 하나에는 2GB까지만 담긴다. RAM이 넉넉해도 이보다 크면 나눠야 한다.
    MOST_TEXT = 1024 * MB

    def __init__(self, room, tables=()):
        self._room = room
        self.count = self.rows = self.cost = self.text = 0
        for table in tables:
            self.add(table)

    def add(self, table):
        self.count += 1
        self.rows += table.num_rows
        self.cost += cost(table)
        self.text += _largest_text(table)

    def is_too_big(self, share=1):
        """몫의 share분의 1을 넘는지."""
        return self.cost > self._room // share or self.text > self.MOST_TEXT // share


def _largest_text(table):
    """글자나 바이너리 열 중 가장 큰 것의 바이트 수. 목록과 객체는 안에 든 것까지 센다."""
    kinds = pa.string(), pa.binary()
    return max(
        (c.nbytes for c in table.columns if c.type in kinds or pa.types.is_nested(c.type)),
        default=0,
    )


class Scratch:
    """디스크에 잠시 두는 표들. with를 벗어나면 모두 지운다.

    이름 없는 파일에 두므로, 프로그램이 갑자기 죽어도 운영체제가 지운다. 중단된 뒤에 이어서 쓸
    것은 unfinished.py의 Shelf에 둔다.
    """

    gave_up = False

    def __init__(self, folder=None, check=None):
        """check()는 그만두라고 했으면 예외를 낸다. 입력을 다 읽은 뒤에는 달리 알 방법이 없다."""
        self._folder = folder
        self.check = check or (lambda: None)
        self._files = []
        self._read = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._files.clear()

    def another(self):
        """먼저 지울 것을 따로 둘 곳."""
        return Scratch(self._folder, self.check)

    def let_go(self, size):
        """size바이트를 더 읽어 썼다. 꽤 쌓였으면 읽은 부분을 RAM에서 내려놓는다.

        다시 보면 파일에서 또 읽으므로 언제 내려놓아도 된다.

        내려놓지 않으면 운영체제가 급할 때까지 들고 있어서 상한보다 많이 쓰는 것으로 보인다.
        """
        self._read += size
        if self._read < LET_GO_AT:
            return
        self._read = 0
        if hasattr(mmap, "MADV_DONTNEED"):
            for file in self._files:
                file.madvise(mmap.MADV_DONTNEED)
        pa.default_memory_pool().release_unused()

    def store(self, tables):
        """파일에 적고, (그 파일을 가리키는 같은 표, 파일로 남긴 곳)들을 준다.

        그 표들은 읽을 때까지 RAM을 쓰지 않는다. 이름 없는 파일이면 남긴 곳은 None이다.
        """
        self.check()
        try:
            return self._store(tables)
        except OSError as error:
            folder = self._folder or tempfile.gettempdir()
            raise GPUPrepError(
                f"모아 둘 데이터가 RAM 상한보다 커서 {os.fspath(folder)}에 임시로 저장하려다 "
                f"실패했습니다: {error}. 디스크를 비우거나, select()로 필요 없는 열을 빼거나, "
                'write(..., ram="8GB")처럼 상한을 늘려 주세요.'
            ) from error

    def _store(self, tables):
        stored = []
        for schema, alike in same_columns(tables):
            with tempfile.TemporaryFile(dir=self._folder) as file:
                counts = write_tables(file, schema, alike)
                batches = iter(self._content(file).read_all().to_batches())
            stored += [
                (pa.Table.from_batches([next(batches) for _ in range(count)], schema), None)
                for count in counts
            ]
        return stored

    def _content(self, file):
        """파일에 적힌 표들. 파일을 메모리에 비춰 읽는다."""
        content = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        self._files.append(content)
        return pa.ipc.open_file(pa.py_buffer(content))


def same_columns(tables):
    """묶기의 중간 결과는 표마다 열이 다를 수 있다. 파일 하나에는 같은 열만 담을 수 있다."""
    for schema, alike in groupby(tables, key=lambda table: table.schema):
        yield schema, list(alike)


def write_tables(file, schema, tables):
    """표마다 몇 개의 묶음으로 적었는지 돌려준다."""
    counts = []
    with pa.ipc.new_file(pa.PythonFile(file, "w"), schema) as out:
        for table in tables:
            batches = table.to_batches()
            counts.append(len(batches))
            for batch in batches:
                out.write_batch(batch)
    file.flush()
    return counts
