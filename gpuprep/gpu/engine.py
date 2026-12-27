import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa

from gpuprep.conveyor import Clock
from gpuprep.errors import GpuError
from gpuprep.formats import find_writer
from gpuprep.formats.reading import Reading
from gpuprep.gpu.busy import Busy
from gpuprep.gpu.memory import FULL, MARGIN, GpuMemory
from gpuprep.gpu.steps import ON_GPU
from gpuprep.gpu.table import GpuTable, NotOnGpu
from gpuprep.steps.step import Step

# 처음에 모을 양. 아직 재 보지 않았으므로 상한의 일부만 쓴다. 여러 형식에서 512MB를 넘기면 더
# 빨라지지 않았다. 조금씩 키워 가면 작은 양을 처리하는 동안 손해를 본다.
FIRST_SHARE = 16
FIRST_AT_MOST = 512 * 1024 * 1024

# 저장을 아직 한 번도 하지 않았을 때, 결과를 들고 저장하는 데 드는 양이 모은 양의 몇 배라고 볼지.
# 결과가 모은 표만 하고 저장에 그 두 배가 드는 경우다.
UNSEEN_SAVING = 2 + 2 * MARGIN

# 두 배로 모았는데 초당 처리량이 이만큼도 늘지 않으면 그만 키운다.
WORTH_GROWING = 1.1

# 계산이 전체 시간에서 이보다 적게 차지하면 그만 키운다. 두 배로 모아서 줄일 수 있는 것은 많아야
# 계산 시간의 절반이라 전체는 10%도 빨라지지 않는데, VRAM은 1GB마다 잡고 돌려주는 데 약 28ms가 든다.
WORTH_SPEEDING_UP = 0.2


def _source(chunk):
    """여러 파일을 이어 읽을 때, 이 청크가 어느 파일의 것인지."""
    return getattr(chunk, "source", None)


class ToArrow(Step):
    """여기서부터는 CPU에서 처리한다."""

    def run(self, tables):
        for table in tables:
            yield from table.to_batches()


class Gather(Step):
    """작은 표를 이어 붙인다. GPU는 행이 적어도 부를 때마다 드는 시간이 같다.

    처음부터 크게 읽으면 RAM을 그만큼 더 쓰고 첫 청크를 오래 기다려야 해서, 읽기는 작게 하고
    계산만 크게 한다. 얼마나 모을지는 처음에만 어림잡고, 처리하면서 잰 것으로 고친다. VRAM에
    안 들어가면 줄이고, 계산이 느린 원인이면 더 빨라지지 않을 때까지 두 배씩 키운다.
    """

    def __init__(self, memory, added=0):
        """added는 다음 단계들이 행마다 새로 만드는 바이트. 그림은 풀면 훨씬 커져서 함께 센다."""
        self._memory = memory
        self._added = added
        self._target = self._wanted = min(self._memory.budget // FIRST_SHARE, FIRST_AT_MOST)
        self._best = 0
        # 한 번 잰 시간은 저장과 겹치느냐에 따라 흔들린다. 두 번 빨라지지 않아야 멈춘다.
        self._chances = 2
        self._before = 0

    def run(self, tables):
        waiting, size = [], 0
        began = time.perf_counter()
        for table in tables:
            waiting.append(table)
            last = table.nbytes + self._added * table.num_rows
            size += last
            next_size = size + last
            del table
            if next_size > self._target:
                yield from self._watch(waiting, size, began)
                size = 0
                began = time.perf_counter()
        yield from self._join(waiting)

    def _watch(self, waiting, size, began):
        """다음 단계들이 이 표를 처리하는 동안을 재서 다음에 모을 양을 정한다."""
        total = self._memory.processing
        seconds, failures = total.seconds, total.failures
        total.largest_need = 0
        yield from self._join(waiting)

        seconds = max(total.seconds - seconds, 1e-9)
        speed = size / seconds
        if total.failures > failures:
            self._wanted = size // 2
            self._chances = 0
        elif not self._chances:
            pass
        elif seconds < WORTH_SPEEDING_UP * (time.perf_counter() - began):
            self._chances = 0
        elif speed > self._best * WORTH_GROWING:
            self._best = speed
            self._wanted = 2 * size
        else:
            self._chances -= 1
        self._target = min(self._wanted, self._room(size))
        self._before = size

    def _room(self, size):
        """VRAM에 들어가는 가장 큰 양.

        한 번 모은 양에 비례해 함께 있어야 하는 것: 모은 표, 그것을 처리하는 데 드는 양,
        저장을 기다리는 결과 두 개(줄 선 것과 막 만든 것), 저장하는 데 드는 양.
        """
        saving = self._memory.saving
        # 지금 저장 쪽에 있는 것은 하나 앞에서 모은 표의 결과다.
        behind = (2 * saving.largest_table + MARGIN * saving.largest_need) / (self._before or size)
        if not saving.largest_table:
            behind = UNSEEN_SAVING
        times = 1 + MARGIN * self._memory.processing.largest_need / size + behind
        return max(int((self._memory.budget - sum(self._memory.kept.values())) / times), 0)

    def _join(self, waiting):
        """이어 붙인 표를 내보내고 waiting을 비운다. 자리가 없으면 하나씩 그대로 내보낸다."""
        if len(waiting) > 1:
            try:
                with self._memory.reserve(sum(table.nbytes for table in waiting)):
                    joined = GpuTable.concat(waiting)
            except MemoryError:
                pass
            else:
                waiting[:] = [joined]
                del joined
        while waiting:
            yield waiting.pop(0)


class GpuEngine:
    """해석부터 Parquet 변환까지 GPU에서 한다. GPU로 못 하는 단계가 나오면 그 뒤는 CPU가 한다."""

    def __init__(self, reader, columns, steps, ram, vram=None, memory=None):
        """memory를 주면 이미 켜 둔 것을 함께 쓴다. join()으로 붙일 표를 읽을 때다."""
        self._reader = reader
        self._columns = columns
        self._cpu_steps = steps
        self._ram = ram
        self._memory = memory or GpuMemory(vram)
        self._owns_memory = memory is None
        self.reading, self.decoding = Reading(ram.chunk_size), Clock()
        self.gpu_busy = Busy()
        # 함께 해석할 청크의 수. 도는 동안 바뀔 수 있다.
        self.workers = 1

    def __enter__(self):
        if self._owns_memory:
            self._memory.__enter__()
        try:
            self._decoding = self._memory.job()
            self._source = self._reader.open(self._columns, "gpu", self.reading)
            self.chunks = self._source.chunks
            self.steps, self._stays = self._plan()
            # chunk_size를 직접 정한 사람은 한 번에 다루는 양을 정한 것이므로 그대로 따른다.
            if (
                not self._ram.chunk_size_is_chosen
                and self.steps
                and not isinstance(self.steps[0], ToArrow)
            ):
                added = sum(step.added_bytes() for step in self._cpu_steps)
                self.steps = [Gather(self._memory, added), *self.steps]
        except BaseException:
            if self._owns_memory:
                self._memory.__exit__()
            raise
        return self

    def __exit__(self, kind, error, _):
        self._source.close()
        self.reading.close()
        # join()으로 붙일 표를 읽은 엔진도 여기에 남긴다.
        if not self._stays or getattr(self._source, "used_cpu", False):
            self._memory.used_cpu = True
        # 풀을 돌려주기 전에 GPU에 있는 것을 모두 놓아야 한다.
        del self._source, self.chunks, self.steps
        if not self._owns_memory:
            return
        self._memory.__exit__()
        if isinstance(error, MemoryError):
            raise GpuError(FULL) from error

    def _plan(self):
        """빈 표를 흘려 봐서 어디까지 GPU로 할 수 있는지 정한다."""
        schema = pa.schema([f for f in self._reader.schema if f.name in self._columns])
        batch = pa.RecordBatch.from_pylist([], schema=schema)
        planned = []
        # 빈 표를 흘리는 동안 단계들이 등록한 함수는 필요 없다.
        relief = list(self._memory.relief)
        for i, step in enumerate(self._cpu_steps):
            expected = next(step.run(iter([batch])))
            try:
                on_gpu = ON_GPU[type(step)](step, self._memory)
                result = next(on_gpu.run(iter([GpuTable.from_arrow(batch)])))
                # 만들 수 있어도 저장할 수 없는 자료형이면 여기서 걸러진다.
                if result.schema != expected.schema:
                    raise NotOnGpu(result.schema)
            except NotOnGpu:
                self._memory.relief[:] = relief
                return [*planned, ToArrow(), *self._cpu_steps[i:]], False
            planned.append(on_gpu)
            self._memory.relief[:] = relief
            batch = expected.slice(0, 0)  # 표 전체의 통계는 행이 없어도 한 행을 내보낸다.
        return planned, True

    @property
    def device(self):
        return "GPU" if self._stays and not self._memory.used_cpu else "GPU + CPU"

    @property
    def vram(self):
        return self._memory.budget

    def decoded(self, chunks):
        """청크마다 (청크, 그 행들). 행들은 (표, 청크의 끝까지인지)를 차례로 준다.

        workers가 2 이상이면 뒤의 청크를 다른 스레드에서 미리 해석한다. 순서는 그대로다.
        """
        waiting, pool = deque(), None
        try:
            for chunk in chunks:
                if self.workers > 1 or waiting:
                    # 다른 파일의 청크를 해석하면 앞 파일이 닫힌다(files.py). 앞의 것부터 끝낸다.
                    while waiting and _source(waiting[-1][0]) is not _source(chunk):
                        yield self._taken(waiting)
                    pool = pool or ThreadPoolExecutor(thread_name_prefix="gpuprep-decode")
                    waiting.append((chunk, pool.submit(self._decode_early, chunk)))
                    del chunk
                    while len(waiting) >= self.workers:
                        yield self._taken(waiting)
                    continue
                yield chunk, self._decode(chunk)
                del chunk
            while waiting:
                yield self._taken(waiting)
        finally:
            if pool is not None:
                pool.shutdown(cancel_futures=True)

    def _taken(self, waiting):
        chunk, running = waiting.popleft()
        return chunk, self._finish(chunk, running)

    def _finish(self, chunk, running):
        table = running.result()
        del running
        if table is None:
            yield from self._decode(chunk)
        else:
            yield table, True

    def _decode_early(self, chunk):
        """미리 해석한 표. 자리가 없거나 얼마나 필요한지 아직 모르면 None.

        VRAM을 비우거나 청크를 나누지는 않는다. 비우는 일은 단계들을 돌리는 스레드만 할 수 있다.
        """
        need = self._decoding.need(chunk.pieces)
        if not need:
            return None
        try:
            with self._memory.reserve(need) as turn:
                if turn.fits:
                    return self._source.decode(chunk, 0, chunk.pieces)
        except MemoryError:
            pass
        return None

    def _decode(self, chunk):
        """VRAM이 모자라면 여러 번에 나눠 내보낸다."""

        def work(first, last):
            return self._source.decode(chunk, first, last), last == chunk.pieces

        return self._decoding.fit(chunk.pieces, work, self.reading.chunk_size)

    def open_writer(self, path, schema, final_path, ends=()):
        on_gpu = find_writer(final_path, "gpu") if self._stays else None
        if on_gpu and on_gpu.can_store(schema):
            return on_gpu(path, schema, self._memory, ends)
        self.give_arrow()
        return find_writer(final_path)(path, schema, ends)

    def give_arrow(self):
        """결과를 RAM으로 내려서 준다."""
        if self._stays:
            self.steps = [*self.steps, ToArrow()]
            self._stays = False
