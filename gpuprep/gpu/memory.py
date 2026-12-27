"""VRAM을 상한 안에서 나눠 쓰고, 모자라면 일을 나누고, 끝나면 돌려준다.

처리와 저장은 서로 다른 스레드에서 동시에 VRAM을 쓴다. 각자는 괜찮아도 합치면 넘칠 수 있어서
시작하기 전에 필요한 만큼 예약한다. 얼마나 필요한지는 데이터와 식마다 다르므로 돌리면서 잰다.
아직 모르는 일은 넉넉히 어림잡고, 그만한 자리가 없으면 혼자 돌린다.
"""

import gc
import threading
import time
from contextlib import contextmanager

import cupy as cp
import rmm
from rmm.allocators.cupy import rmm_cupy_allocator

from gpuprep.errors import GpuError

FULL = (
    "GPU 메모리가 부족합니다. GPU를 쓰는 다른 프로그램을 닫거나 "
    'write(..., device="cpu")로 바꿔 주세요.'
)


# 이만큼 나눠도 안 되면 데이터 크기가 문제가 아니다. 더 나누면 끝없이 느려지기만 한다.
MOST_PIECES = 256


@contextmanager
def memory_errors():
    """메모리 부족을 언제나 MemoryError로 받는다. libcudf는 RuntimeError로 알릴 때도 있다."""
    try:
        yield
    except RuntimeError as error:
        if "cudaErrorMemoryAllocation" not in str(error):
            raise
        raise MemoryError(str(error)) from error


# 비어 있는 VRAM 중 쓰지 않고 남기는 비율. 화면 표시처럼 다른 프로그램의 사용량은 계속 바뀐다.
SPARE = 0.05

# 풀 밖에서 드는 VRAM. CUDA를 켜고 커널을 올리는 데 쓰여서 우리가 줄일 수 없다.
OUTSIDE_POOL = 400 * 1024 * 1024

# 잰 값보다 이만큼 넉넉히 예약한다. 행의 수가 같아도 글자의 길이는 다를 수 있다.
MARGIN = 1.25

# 재 본 크기의 이 배가 넘으면 다시 잰다. 고정으로 드는 양이 있어서 작을 때 잰 값으로 큰 일을
# 예상하면 대개 넉넉하다. 그래도 끝없이 믿지는 않는다.
TRUSTED_GROWTH = 3

# 비어 있는 VRAM이 이보다 적으면 표를 잘게 나누느라 GPU가 CPU보다 빠르지 않고, 더 적으면 실패한다.
ENOUGH = 1024 * 1024 * 1024

# 할당자는 프로세스에 하나뿐이라, write()를 여러 스레드에서 불러도 GPU는 차례로 쓴다. 겹치면 나중
# 것이 먼저 것의 풀을 원래 할당자로 잘못 알고 되돌려 놓아서, 끝난 뒤에도 VRAM과 상한이 남는다.
IN_USE = threading.Lock()

# 아직 재 보지 않은 일은 다루는 데이터의 이 배를 쓴다고 본다. 지금까지 잰 것은 7배를 넘지 않았다.
GUESSED_TIMES = 8


def free_bytes():
    return cp.cuda.Device().mem_info[0]


def has_room():
    """GPU로 일할 만큼 VRAM이 비어 있는지. 이 프로세스가 쓰는 중이면 끝나고 돌려줄 것이다."""
    return IN_USE.locked() or free_bytes() >= ENOUGH


def new_pool():
    return rmm.mr.CudaAsyncMemoryResource()


class GpuMemory:
    """with 안에서 libcudf와 CuPy가 상한이 있는 같은 메모리 풀을 쓰게 한다.

    할당자는 프로세스 전체에 하나뿐이다. 사용자가 쓰던 것을 기억해 두었다가 되돌린다.
    """

    def __init__(self, limit=None):
        self._limit = limit
        # 급할 때 VRAM을 비울 수 있는 함수들. 비운 것이 있으면 True를 돌려준다.
        self.relief = []
        # 이 메모리를 함께 쓰는 엔진 중에 CPU의 도움을 받은 것이 있는지. 진행 화면에 보여준다.
        self.used_cpu = False
        # 단계가 다음 청크에도 쓰려고 붙들고 있는 양.
        self.kept = {}
        self._turns = []
        self._used_before = 0
        self._waiting_alone = 0
        self._changed = threading.Condition()
        self.processing = Job(self)
        self.saving = Job(self)

    def __enter__(self):
        IN_USE.acquire()
        try:
            self._start()
        except BaseException:
            IN_USE.release()
            raise
        return self

    def _start(self):
        self.budget = int(free_bytes() * (1 - SPARE))
        if self._limit is not None:
            self.budget = min(self.budget, self._limit - OUTSIDE_POOL)
        if self.budget <= 0:
            raise GpuError(
                f"VRAM 상한이 너무 작습니다. GPU를 켜는 데만 {OUTSIDE_POOL >> 20}MB가 필요합니다. "
                'vram="1GB"처럼 더 크게 정해 주세요.'
            )
        self._before = rmm.mr.get_current_device_resource(), cp.cuda.get_allocator()
        limited = rmm.mr.LimitingResourceAdaptor(new_pool(), self.budget)
        self._pool = rmm.mr.StatisticsResourceAdaptor(limited)
        rmm.mr.set_current_device_resource(self._pool)
        cp.cuda.set_allocator(rmm_cupy_allocator)

    def __exit__(self, *_):
        try:
            self._stop()
        finally:
            IN_USE.release()

    def _stop(self):
        resource, allocator = self._before
        cp.cuda.set_allocator(allocator)
        rmm.mr.set_current_device_resource(resource)
        # 등록된 함수가 단계와 저장 도구를, 그것들이 다시 풀을 붙들고 있다.
        self.relief.clear()
        self.kept.clear()
        # 서로를 가리키는 객체들이 풀을 붙들고 있으면 VRAM이 언제 돌아올지 알 수 없다. 이어서
        # 학습을 시작할 수도 있으므로 지금 돌려준다.
        del self._pool
        gc.collect()

    @property
    def used(self):
        return self._used_before + self._pool.allocation_counts.current_bytes

    def job(self, saving=False):
        """한 종류의 일. 종류마다 필요한 VRAM이 달라서 따로 잰다."""
        return Job(self, self.saving if saving else self.processing)

    @contextmanager
    def reserve(self, need=None):
        """need바이트를 쓸 자리가 날 때까지 기다린다. need가 None이면 혼자 쓴다.

        다른 일이 없으면 자리가 모자라도 기다리지 않는다. 그래야 서로 기다리다 멈추지 않는다.
        """
        alone = need is None
        turn = Turn()
        with self._changed:
            self._waiting_alone += alone
            try:
                # 다 쓴 표가 사라지는 것은 알림이 오지 않으므로 가끔 다시 본다.
                while self._turns and not self._fits(need):
                    self._changed.wait(0.005)
            finally:
                self._waiting_alone -= alone
            # 겹치는 일이 없으면 여유분까지 따지지 않고 해 본다. 저장은 작게 나눌수록 느려서,
            # 어쩌다 실패해 다시 하는 편이 늘 미리 나누는 것보다 빠르다.
            turn.fits = alone or self.used + need / MARGIN <= self.budget
            turn.need = self.budget if alone else need
            turn.alone = alone
            turn.by_itself = not self._turns
            for other in self._turns:
                other.by_itself = False
            self._turns.append(turn)
        try:
            with memory_errors():
                yield turn
        finally:
            with self._changed:
                self._turns.remove(turn)
                self._changed.notify_all()

    def can_overlap(self, need):
        """need바이트를 더 써도 넉넉한지. 어림값이 상한의 큰 부분이면 제대로 재는 편이 낫다."""
        with self._changed:
            return need <= self.budget // 3 and self._fits(need)

    def _fits(self, need):
        # 혼자 쓰려고 기다리는 쪽이 있으면 새치기하지 않는다.
        if need is None or self._waiting_alone:
            return False
        return self.used + sum(turn.need for turn in self._turns) + need <= self.budget

    @contextmanager
    def measured(self):
        """안에서 새로 잡은 VRAM의 최댓값을 목록에 담아 준다. 겹치지 않을 때만 정확하다."""
        peak = []
        # 재기 시작하면 통계가 0부터 다시 세므로 그때까지의 양은 따로 기억한다.
        self._used_before = self._pool.allocation_counts.current_bytes
        self._pool.push_counters()
        try:
            yield peak
        finally:
            counted = self._pool.pop_counters()
            # 재는 동안 다른 스레드가 다 쓴 표를 해제하면 그만큼 작게 나온다. 끝났을 때 시작보다
            # 줄어든 양은 남이 해제한 것이므로 더해서 모자라게 잡지 않는다.
            peak.append(counted.peak_bytes + max(-counted.current_bytes, 0))
            self._used_before = 0


class Turn:
    """VRAM을 쓰고 있는 일 하나."""

    fits = True  # 예약한 만큼 자리가 있었는지
    alone = False  # 전부 예약했는지
    by_itself = True  # 처음부터 끝까지 다른 일과 겹치지 않았는지
    need = 0


class Job:
    """같은 종류의 일을 되풀이하면서 행마다 VRAM이 얼마나 필요한지 배운다.

    total에는 처리 쪽이나 저장 쪽 전체의 기록을 모은다.
    """

    def __init__(self, memory, total=None):
        self._memory = memory
        self._total = total
        self._per_row = 0
        self._measured_rows = 0
        # 아래는 total에서만 쓴다.
        self.largest_need = 0
        self.guessed = False
        self.largest_table = 0
        self.seconds = 0
        self.failures = 0

    def need(self, rows):
        """예상하는 양. 아직 모르면 None."""
        if rows > self._measured_rows * TRUSTED_GROWTH:
            return None
        return int(self._per_row * rows * MARGIN)

    def fit(self, rows, work, size):
        """work(처음, 끝)의 결과를 차례로 내보낸다. VRAM이 모자라면 행을 절반씩 나눈다.

        나눠도 행의 순서는 그대로다. size는 다룰 데이터의 바이트 수로, 얼마나 필요한지 모를 때
        어림잡는 데 쓴다.
        """
        relief = [] if self._total is self._memory.saving else self._memory.relief
        smallest = max(rows // MOST_PIECES, 1)
        waiting = [(0, rows)]
        unsure = False
        while waiting:
            first, last = waiting.pop()
            count = last - first
            need = None if unsure else self.need(count)
            if need is None and not unsure:
                guess = GUESSED_TIMES * size * count // max(rows, 1)
                if self._memory.can_overlap(guess):
                    need = guess
            result = None
            try:
                with self._memory.reserve(need) as turn:
                    if turn.fits or count <= smallest:
                        result = self._run(work, first, last, turn)
                        self._note(rows, turn)
            except MemoryError:
                self._total.failures += 1
                if need is not None:
                    # 예상이 빗나갔거나 다른 일과 겹쳤다. 나누기 전에 혼자서 다시 해 본다.
                    unsure = True
                    waiting.append((first, last))
                    gc.collect()
                    continue
            if result is not None:
                unsure = False
                yield result
                # 다음 것을 만드는 동안 이미 넘긴 표를 붙들고 있지 않는다.
                del result
                continue
            # 실패한 계산이 잡고 있던 메모리는 오류가 사라져야 풀린다.
            gc.collect()
            if any([free() for free in relief]):
                waiting.append((first, last))
            elif count <= smallest:
                raise GpuError(FULL)
            else:
                middle = (first + last) // 2
                waiting += [(middle, last), (first, middle)]

    def _run(self, work, first, last, turn):
        rows = last - first
        began = time.perf_counter()
        # 재는 도구가 하나뿐이라 먼저 시작한 일이 있으면 재지 않는다.
        # 예상이 빗나가 혼자 다시 하는 일은 이미 잰 크기여도 다시 잰다.
        if rows and turn.by_itself and (turn.alone or self.need(rows) is None):
            with self._memory.measured() as peak:
                result = work(first, last)
            if turn.by_itself:
                self._learn(rows, peak[0])
        else:
            result = work(first, last)
        self._total.seconds += time.perf_counter() - began
        return result

    def _note(self, rows, turn):
        """나누지 않았다면 필요했을 양을 남긴다.

        나눈 조각의 양을 남기면 모으는 쪽이 자리가 충분하다고 보고 계속 많이 모으고, 그래서 계속
        나누게 된다.
        """
        known = self._measured_rows > 0
        if known and self._total.guessed:
            self._total.largest_need = 0  # 이제 쟀으므로 어림값은 버린다.
        self._total.guessed = not known
        expected = self._per_row * rows if known else turn.need / MARGIN
        self._total.largest_need = max(self._total.largest_need, int(expected))

    def _learn(self, rows, peak):
        # 고정으로 드는 양이 있어서 작을 때 잰 값을 큰 일에 쓰면 지나치게 크게 잡는다.
        if rows > self._measured_rows:
            self._per_row, self._measured_rows = peak / rows, rows
        else:
            self._per_row = max(self._per_row, peak / rows)
