"""처리하면서 재어, 한도 안에서 가장 빠른 설정을 찾는다.

무엇을 고르든 결과는 같다. 여기서 바꾸는 것은 한 번에 다루는 양과 몇이서 하는지뿐이다.
"""

import math
import os
import time
from collections import deque
from dataclasses import dataclass, replace
from itertools import product
from operator import sub

from gpuprep.formats.reading import MOST_READERS
from gpuprep.ram import CHUNKS_AT_ONCE, MB

# 맨 앞은 메모리를 처음 잡고 GPU 코드를 준비하느라 느려서 재지 않는다.
WARM_SECONDS = 0.5
# 한 번 재는 길이. GPU는 여러 청크를 모아 한꺼번에 계산해서, 짧게 재면 들쭉날쭉하다.
WINDOW_SECONDS = 0.8
WINDOW_BYTES = 1024 * MB
WINDOW_CHUNKS = 4
# 남은 일이 이만큼 재는 시간보다 짧으면 더 바꾸지 않는다. 맞추는 동안의 손해를 갚을 수 없다.
WORTH_WINDOWS = 6
# 더 느린 설정을 해 보느라 잃은 시간이 전체의 이만큼을 넘으면 그만 찾는다.
MOST_LOST = 0.02
# 한 번에 바꿀 값의 수. 여럿을 함께 바꾸면 어림의 오차가 겹친다.
MOST_CHANGES = 3
# 가장 빨랐던 것의 이만큼도 안 되면 끝까지 재지 않고 되돌린다.
HOPELESS = 0.75
# 스레드나 작업자를 두 배로 늘려도 시간이 절반이 되지는 않는다. 해 보기 전에는 이만큼이 된다고 본다.
DOUBLED = 0.75
# 재는 값은 몇 %씩 흔들린다. 이보다 적게 빨라진 것은 빨라졌다고 보지 않는다.
WORTH_KEEPING = 1.04
# 다 맞춘 뒤에 속도가 이만큼 달라지면 데이터가 달라진 것으로 보고 다시 맞춘다.
CHANGED = 1.4
MOST_SEARCHES = 3

SMALLEST_READ = 8 * MB
LARGEST_READ = 256 * MB
MOST_WORKERS = 4
MOST_QUEUED = 4
# 해석한 표는 읽은 것의 몇 배까지 된다고 볼지.
DECODED_TIMES = 4

SHOW_SECONDS = 0.2
RECENT_SECONDS = 1.0


@dataclass(frozen=True)
class Choice:
    read: int  # 청크 하나의 바이트
    readers: int  # 청크 하나를 나눠 읽는 스레드
    workers: int  # 함께 해석하는 청크
    queue: int  # 읽어 두고 기다리는 청크
    write: int  # 모아서 한 번에 저장하는 바이트. 모으지 않는 형식이면 0


@dataclass
class Counted:
    """그때까지 센 것. 둘을 빼면 그 사이의 것이 된다."""

    wall: float
    size: int  # 처리까지 마친 원본의 바이트
    chunks: int
    fetch: float  # 읽기 중 파일에서 가져오는 일
    find: float  # 읽기 중 나머지
    read_blocked: float
    decode: float  # 처리 중 나눠 맡길 수 있는 일
    steps: float  # 처리 중 나머지
    process_idle: float
    encode: float
    save_idle: float
    disk: float

    def __sub__(self, other):
        return Counted(*map(sub, vars(self).values(), vars(other).values()))

    @property
    def stages(self):
        """단계마다 일한 시간. 기다린 시간은 들어 있지 않다."""
        return {
            "read": self.fetch + self.find,
            "process": self.decode + self.steps,
            # 압축과 디스크는 함께 돌아서 오래 걸리는 쪽이 저장의 속도다.
            "save": max(self.encode, self.disk),
        }

    @property
    def idle(self):
        """단계마다 기다리느라 논 시간의 비율."""
        waited = self.read_blocked, self.process_idle, self.save_idle
        wall = max(self.wall, 1e-9)
        return {
            name: min(max(seconds / wall, 0), 1)
            for name, seconds in zip(self.stages, waited, strict=True)
        }

    @property
    def slowest(self):
        """가장 적게 기다린 단계. 일한 시간이 아니라 이것을 보아야 뒤가 막혀 느린 것과 구별된다."""
        return min(self.idle, key=self.idle.get)


@dataclass
class Trial:
    choice: Choice
    counted: Counted
    gpu: float | None

    @property
    def speed(self):
        return self.counted.size / max(self.counted.wall, 1e-9)

    def per_byte(self, name):
        return max(getattr(self.counted, name), 0) / max(self.counted.size, 1)


class Limits:
    """고를 수 있는 값과, 자원이 견디는지."""

    def __init__(self, start, ram, vram=None, *, fixed_read=False, can_share_reading=False):
        self.start = start
        self._at_once = CHUNKS_AT_ONCE["cpu" if vram is None else "gpu"] - 2
        self._ram, self._vram = ram, vram
        self.reads = [start.read] if fixed_read else _doublings(start.read, SMALLEST_READ)
        self.readers = _powers(MOST_READERS if can_share_reading else 1)
        self.workers = _powers(1 if vram is None else MOST_WORKERS)
        self.queues = _powers(MOST_QUEUED)
        self.writes = _doublings(start.write, start.write // 2) if start.write else [0]

    def ram_needed(self, choice):
        chunks = self._at_once + choice.queue + choice.workers
        return chunks * choice.read + max(choice.write - self.start.write, 0)

    def allow(self, choice):
        if choice != self.start and self.ram_needed(choice) > self._ram:
            return False
        many = choice.workers * choice.read
        return self._vram is None or many * DECODED_TIMES <= max(self._vram // 4, choice.read)

    def all(self):
        for values in product(self.reads, self.readers, self.workers, self.queues, self.writes):
            choice = Choice(*values)
            if self.allow(choice):
                yield choice


def _powers(most):
    return [2**i for i in range(most.bit_length())]


def _doublings(start, smallest):
    sizes = [start * 2**i // 4 for i in range(5)]
    return [size for size in sizes if size == start or smallest <= size <= 4 * LARGEST_READ]


class Search:
    """재 본 것들로 다음에 해 볼 설정을 정한다. 시간도 스레드도 모르고 계산만 한다."""

    def __init__(self, limits):
        self._limits = limits
        self._trials = []
        self._tried = set()
        # 값을 키웠는데 빨라지지 않은 것. 그보다 큰 값은 해 보지 않는다.
        self._useless = {"readers": 1 << 30, "workers": 1 << 30, "queue": 1 << 30}
        self._is_checked = False
        self.best = None

    def add(self, trial):
        """잰 것을 넣고, 지금까지 가장 빠른 것이 바뀌었는지 준다."""
        if trial.choice in self._tried:
            self._is_checked = True
            if self.best.speed > trial.speed * WORTH_KEEPING:
                return False
            self.best = trial
            return True
        self._trials.append(trial)
        self._tried.add(trial.choice)
        before = self.best
        if before is None or trial.speed > before.speed * WORTH_KEEPING:
            self.best = trial
            return True
        for name, work in (("readers", "fetch"), ("workers", "decode"), ("queue", "wall")):
            tried = getattr(trial.choice, name)
            # 함께 바꾼 다른 것 때문에 느려졌을 수도 있다. 그 일이 빨라졌는지만 본다.
            faster = trial.per_byte(work) * WORTH_KEEPING < before.per_byte(work)
            if tried > getattr(before.choice, name) and not faster:
                self._useless[name] = min(self._useless[name], tried)
        return False

    def next(self, has_lost_enough=False):
        """다음에 재 볼 설정. 다 맞췄으면 None."""
        if self._is_checked:
            return None
        choice = None if has_lost_enough else self._promising()
        first = self._trials[0].choice
        if choice is None and self.best.choice != first:
            # 같은 설정도 시작한 직후에는 느려서, 나중에 잰 것은 나아진 것이 없어도 빨라 보인다.
            # 고른 것을 쓰기 전에 처음 설정을 다시 재어 견준다.
            return first
        return choice

    def _promising(self):
        """다음에 해 볼 설정. 더 빨라질 것이 없어 보이면 None."""
        if len(self._trials) == 1:
            # 크기 하나만 재서는 고정 비용과 바이트당 시간을 나눌 수 없다.
            here = self.best.choice
            # 크게 하면 메모리를 새로 잡아야 해서 작은 쪽을 먼저 재 본다.
            for size in (here.read // 2, 2 * here.read):
                probe = replace(here, read=size)
                if size in self._limits.reads and self._limits.allow(probe):
                    return probe
        least, chosen = self.seconds(self.best.choice) / WORTH_KEEPING, None
        for choice in self._limits.all():
            if choice in self._tried or self._is_useless(choice) or not self._is_near(choice):
                continue
            seconds = self.seconds(choice)
            if chosen is not None and abs(seconds - least) <= 0.01 * least:
                better = self._burden(choice) < self._burden(chosen)
            else:
                better = seconds < least
            if better:
                least, chosen = seconds, choice
        return chosen

    def _burden(self, choice):
        """속도가 비슷하면 덜 바꾸는 쪽, 그다음은 메모리를 덜 쓰는 쪽을 고른다."""
        pairs = zip(vars(choice).values(), vars(self.best.choice).values(), strict=True)
        return sum(a != b for a, b in pairs), self._limits.ram_needed(choice)

    def _is_near(self, choice):
        """몇 값만, 두 배까지만 다른지. 멀리 있는 것은 어림이 빗나가 손해가 크다."""
        pairs = zip(vars(choice).values(), vars(self.best.choice).values(), strict=True)
        changed = [(a, b) for a, b in pairs if a != b]
        return len(changed) <= MOST_CHANGES and all(a <= 2 * b and b <= 2 * a for a, b in changed)

    def _is_useless(self, choice):
        return any(getattr(choice, name) >= value for name, value in self._useless.items())

    def seconds(self, choice):
        """이 설정이면 원본 1바이트에 걸릴 시간. 가장 오래 걸리는 단계가 전체의 속도를 정한다."""
        best, here = self.best, self.best.choice
        fetch = self._sized("fetch", "read", "readers", choice)
        fetch *= DOUBLED ** math.log2(choice.readers / here.readers)
        find = self._sized("find", "read", "readers", choice)
        decode = self._sized("decode", "read", "workers", choice)
        decode *= DOUBLED ** math.log2(choice.workers / here.workers)
        steps = self._sized("steps", "read", "workers", choice)
        process = decode + steps
        if best.gpu is not None and choice.workers > here.workers:
            # GPU가 이미 바쁘면 일을 나눠도 GPU를 기다린다.
            busy = best.gpu * (best.per_byte("decode") + best.per_byte("steps"))
            process = max(process, busy)
        encode = self._sized("encode", "write", "read", choice)
        slowest = max(fetch + find, process, encode, best.per_byte("disk"))
        stages = max(best.counted.stages.values()) / max(best.counted.size, 1)
        # 평균으로는 충분한데도 전체가 더 느린 것은 빠르고 느린 때가 어긋나서다. 큐가 줄여 준다.
        stalled = max(best.per_byte("wall") - stages, 0)
        if best.counted.slowest != "save":
            stalled *= here.queue / choice.queue
        return slowest + stalled

    def _sized(self, name, size, alike, choice):
        """고정 비용 + 양 × 바이트당 시간으로 어림한 바이트당 시간."""
        here = self.best.choice
        now, points = self.best.per_byte(name), {}
        for trial in self._trials:
            if getattr(trial.choice, alike) == getattr(here, alike):
                points[getattr(trial.choice, size)] = trial.per_byte(name)
        wanted, mine = getattr(choice, size), getattr(here, size)
        if wanted == mine:
            return now
        if len(points) < 2:
            # 아직 나눌 수 없다. 줄이면 모두 고정 비용이라 보고, 늘리면 반쯤 줄어든다고 본다.
            return now * (mine / wanted if wanted < mine else DOUBLED)
        # 바이트당 시간 = 고정 비용 / 양 + 나머지. 1/양에 대한 직선이다.
        x = [1 / at for at in points]
        y = list(points.values())
        middle, height = sum(x) / len(x), sum(y) / len(y)
        fixed = sum((a - middle) * (b - height) for a, b in zip(x, y, strict=True))
        fixed /= sum((a - middle) ** 2 for a in x)
        return max(now + fixed * (1 / wanted - 1 / mine), 0)


class Tuner:
    """처리하는 동안 재고, 설정을 바꾼다. 청크를 하나 처리할 때마다 step()을 부른다."""

    def __init__(self, engine, chunks, results, saving, writer, ram, total, show):
        """chunks와 results는 읽기와 처리를 하는 Ahead, saving은 저장한 시간을 재는 시계다."""
        self._engine, self._writer = engine, writer
        self._chunks, self._results, self._saving = chunks, results, saving
        self._total, self._show = total, show
        reading = engine.reading
        self._now = Choice(
            reading.chunk_size, reading.readers, 1, 1, getattr(writer, "bytes_at_once", 0)
        )
        self._limits = Limits(
            self._now,
            ram.spare_for_chunks,
            engine.vram,
            fixed_read=ram.chunk_size_is_chosen,
            can_share_reading=hasattr(os, "preadv"),
        )
        self._search = Search(self._limits)
        self._searches, self._different = 1, 0
        self._lost, self._changed_at = 0, None
        self.is_searching = True
        self._size = self._first = None
        self._seen = 0
        self._window = None
        self._settled_at = WINDOW_CHUNKS
        self._recent = deque()
        self._shown = 0
        self._gpu = []

    def step(self, position):
        """청크 하나를 처리했다. position은 원본의 어디까지인지다."""
        self._seen += 1
        self._size = position
        now = self._count()
        if self._first is None:
            self._first = now
        # 처음 물을 때는 0.1초쯤 걸려서, 금방 끝나는 일이면 묻지 않는다.
        if now.wall - self._first.wall >= WARM_SECONDS:
            busy = self._engine.gpu_busy()
            if busy is not None:
                self._gpu.append((now.wall, busy))
        if self._window is None:
            if self._seen >= self._settled_at and now.wall - self._first.wall >= WARM_SECONDS:
                self._window = now
            return
        passed = now - self._window
        enough = min(WINDOW_BYTES, self._total // 50)
        best = self._search.best
        if best is not None and self.is_searching and passed.chunks >= WINDOW_CHUNKS:
            slow = passed.size / passed.wall < HOPELESS * best.speed
            if slow and passed.wall >= WINDOW_SECONDS / 2:
                self._measured(Trial(self._now, passed, self._gpu_since(self._window.wall)))
                return
        if (
            passed.wall >= WINDOW_SECONDS
            and passed.chunks >= WINDOW_CHUNKS
            and passed.size >= enough
        ):
            self._measured(Trial(self._now, passed, self._gpu_since(self._window.wall)))

    def _measured(self, trial):
        self._window = None
        self._settled_at = self._seen
        left = (self._total - self._size) / max(trial.speed, 1e-9)
        if not self.is_searching:
            ratio = trial.speed / max(self._search.best.speed, 1e-9)
            is_same = 1 / CHANGED < ratio < CHANGED
            self._different = 0 if is_same else self._different + 1
            # 한 번은 이어 하려고 남기느라 디스크를 기다린 것일 수도 있다.
            if self._different < 2 or self._searches >= MOST_SEARCHES:
                return
            self._search = Search(self._limits)
            self._searches += 1
            self.is_searching = True
        self._search.add(trial)
        best = self._search.best.speed
        if self._changed_at is not None:
            # 바꾼 직후의 재지 않은 청크에서도 시간을 잃는다.
            passed = self._count() - self._changed_at
            self._lost += max(passed.wall - passed.size / best, 0)
        choice = None
        if left > WORTH_WINDOWS * trial.counted.wall:
            choice = self._search.next(self._lost > MOST_LOST * self._total / best)
        if choice is None:
            self.is_searching = False
            choice = self._search.best.choice
        self._apply(choice)

    def _apply(self, choice):
        if choice == self._now:
            return
        # 이미 읽어 둔 청크는 전의 설정으로 읽은 것이고, 그 뒤의 몇 개는 메모리를 새로 잡는다.
        still = self._now.queue + self._now.workers + choice.workers
        self._settled_at = self._seen + still + WINDOW_CHUNKS
        self._now, self._changed_at = choice, self._count()
        self._engine.reading.chunk_size = choice.read
        self._engine.reading.readers = choice.readers
        self._engine.workers = choice.workers
        self._chunks.limit = choice.queue
        if choice.write:
            self._writer.bytes_at_once = choice.write

    def _count(self):
        fetch, starved = self._engine.reading.seconds, self._chunks.starved.seconds
        decode = self._engine.decoding.seconds
        output = getattr(self._writer, "output", None)
        # 저장이 디스크를 기다린 시간은 압축이 느린 것이 아니다.
        stuck = output.blocked.seconds if output else 0
        return Counted(
            wall=time.perf_counter(),
            size=self._size or 0,
            chunks=self._seen,
            fetch=fetch,
            find=self._chunks.making.seconds - fetch,
            read_blocked=self._chunks.blocked.seconds,
            decode=decode,
            steps=self._results.making.seconds - starved - decode,
            process_idle=starved + self._results.blocked.seconds,
            encode=self._saving.seconds - stuck,
            save_idle=self._results.starved.seconds,
            disk=output.writing.seconds if output else 0,
        )

    def _gpu_since(self, moment):
        found = [busy for at, busy in self._gpu if at >= moment]
        return sum(found) / len(found) if found else None

    def show(self):
        """요즘 단계마다의 처리량을 화면에 보낸다. 저장하는 쪽에서 자주 불러도 된다."""
        moment = time.perf_counter()
        if self._first is None or moment - self._shown < SHOW_SECONDS:
            return
        self._shown = moment
        now = self._count()
        self._recent.append(now)
        while len(self._recent) > 2 and now.wall - self._recent[1].wall >= RECENT_SECONDS:
            self._recent.popleft()
        passed = now - self._recent[0]
        if passed.size > 0:
            speeds = {
                name: passed.size / seconds if seconds > 1e-3 else None
                for name, seconds in passed.stages.items()
            }
            waiting = {name for name, share in passed.idle.items() if share > 0.5}
            self._show(speeds, waiting, self.is_searching)

    def summary(self):
        """(가장 느렸던 단계, GPU를 쓴 비율). 너무 짧아 재지 못했으면 None."""
        if self._first is None:
            return None
        passed = self._count() - self._first
        if passed.wall < WARM_SECONDS:
            return None
        return passed.slowest, self._gpu_since(self._first.wall)
