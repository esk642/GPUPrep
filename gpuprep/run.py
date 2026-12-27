"""Dataset에 적어 둔 할 일을 실제로 실행한다."""

import errno
import os
import shutil
import signal
import threading
from contextlib import closing, contextmanager

import pyarrow as pa

from gpuprep.conveyor import Ahead, Clock, Stopped, undisturbed
from gpuprep.errors import ExpressionError, FileFormatError, GPUPrepError
from gpuprep.formats import find_writer
from gpuprep.steps.step import Stateful
from gpuprep.tuning import Tuner
from gpuprep.unfinished import Mark, Place, Unfinished, apart


class Run:
    """write() 한 번. 읽기와 처리는 각자의 스레드에서 앞서가고, 저장은 부른 스레드가 한다."""

    def __init__(self, bar):
        self._bar = bar
        self._stopping = threading.Event()
        self._finished = 0

    def check_stopping(self):
        """오래 걸리는 단계가 중간중간 불러, 멈추라고 했으면 빠져나온다."""
        if self._stopping.is_set():
            raise Stopped

    def side_read(self, size):
        """join()으로 붙일 표를 size바이트 더 읽었다."""
        self.check_stopping()
        self._bar.side_read(size)

    def save(self, engine, writer, interrupts, unfinished, ram):
        """끝까지 처리해 저장하고, 저장한 행의 수를 돌려준다."""
        rows, after = 0, {}
        if unfinished.state:
            rows, after = unfinished.state["rows"], {"after": unfinished.state["after"]}
            self._finished = unfinished.state["end"]
            self._bar.resume(unfinished.state)
        with undisturbed():
            self._bar.start()
        chunks = Ahead(engine.chunks(self._bar.read, **after))
        results = Ahead(self._results(engine, chunks, unfinished))
        saving = Clock()
        self._tuner = Tuner(
            engine, chunks, results, saving, writer, ram, self._bar.size, self._bar.speeds
        )
        with chunks, results:
            try:
                for batch, end in results:
                    if isinstance(batch, Mark):
                        self._bar.saved(end)
                        unfinished.save(batch, writer.save_point(), rows, end)
                        interrupts.check()
                        continue
                    with saving:
                        written = writer.write(batch)
                    if written:
                        self._bar.saved(end)
                    self._tuner.show()
                    rows += batch.num_rows
                    del batch
                    interrupts.check()
            except BaseException:
                # 처리 쪽은 입력을 끝까지 모으는 중일 수 있다. 입력부터 끊어야 바로 멈춘다.
                self._stopping.set()
                chunks.stop()
                raise
        interrupts.check()
        self._bar.summary = self._tuner.summary()
        return rows

    def _results(self, engine, chunks, unfinished):
        """(결과, 결과가 담은 원본의 끝 위치)를 내보낸다."""
        stateful = [step for step in engine.steps if isinstance(step, Stateful)]
        for i, step in enumerate(stateful):
            step.settle(Place(unfinished, str(i)))

        def remember(after, end):
            unfinished.received = after, end, self._bar.rows_read

        def mark(after, end):
            remember(after, end)
            return unfinished.mark() if unfinished.is_due() else None

        if not unfinished.is_wanted:
            mark = remember = None
        for batch in flow(engine, chunks, self._decoded, self._passed, mark, remember):
            self._bar.processed(self._finished)
            if isinstance(batch, Mark):
                unfinished.leaving(batch)
            # 정렬처럼 다 읽은 뒤에야 내보내는 단계가 있다. 내보낸 만큼만 저장한 것으로 센다.
            yield batch, int(self._finished * min((step.done for step in engine.steps), default=1))
            del batch

    def _passed(self, end):
        self._bar.processed(end)
        self._tuner.step(end)
        self._tuner.show()

    def _decoded(self, rows, end):
        self._bar.rows_read += rows
        if end is not None:
            self._finished = end


class SideTables:
    """흘러오는 표 말고 따로 읽는 표들. 여러 단계가 같은 표를 써도 한 번만 구한다.

    열마다 통계를 이어 쓰면 뒤의 통계를 구할 때 앞의 통계가 모두 다시 필요하다. 그때마다 구하면 열이
    하나 늘 때마다 파일을 읽는 횟수가 두 배가 된다.
    """

    # 이보다 큰 표는 RAM에 두지 않고 다시 읽는다.
    MOST_KEPT = 64 * 1024 * 1024

    def __init__(self, uses, ram, on_read):
        """uses는 표마다 몇 번 쓰이는지. on_read에는 새로 읽은 바이트 수를 준다."""
        self._uses = dict(uses)
        self._ram = ram
        self._on_read = on_read
        self._kept = {}

    def read(self, dataset, make_engine):
        self._uses[dataset] -= 1
        if dataset in self._kept:
            kept = self._kept[dataset] if self._uses[dataset] else self._kept.pop(dataset)
            yield from kept
            return
        kept, size = [], 0
        for piece in load(dataset._engine(make_engine, self._ram, self), self._on_read):
            if self._uses[dataset] and size <= self.MOST_KEPT:
                kept += [piece] if isinstance(piece, pa.RecordBatch) else piece.to_batches()
                size += piece.nbytes
                if size > self.MOST_KEPT:
                    kept.clear()
            yield piece
            del piece
        if self._uses[dataset] and size <= self.MOST_KEPT:
            self._kept[dataset] = kept


def load(engine, on_read):
    """저장하지 않고 결과를 차례로 내보낸다. on_read에는 새로 읽은 바이트 수를 준다."""
    position = 0

    def moved(end):
        nonlocal position
        on_read(end - position)
        position = end

    with engine, Ahead(engine.chunks(lambda _: None)) as chunks:
        yield from flow(engine, chunks, lambda rows, end: None, moved)


def flow(engine, chunks, on_decoded, on_passed, mark=None, remember=None):
    """청크를 표로 해석해 모든 단계에 차례로 흘려보낸다.

    on_decoded(행의 수, 끝 위치)는 표가 나올 때마다 부른다. 끝 위치는 청크의 마지막 표에만 있다.
    on_passed(끝 위치)는 단계들이 그 청크를 다 받아 간 뒤에 부른다.
    mark(다음에 읽을 곳, 끝 위치)가 표식을 주면 그 자리에 끼워 넣는다.
    """

    def decoded():
        with closing(engine.decoded(chunks)) as pairs:
            for chunk, made in pairs:
                end = chunk.end
                after = getattr(chunk, "after", end)
                while True:
                    with engine.decoding:
                        batch, is_last = next(made, (None, None))
                    if batch is None:
                        break
                    on_decoded(batch.num_rows, end if is_last else None)
                    # head()가 청크 중간에서 입력을 멈춰도, 뒤의 모으는 단계는 완료 후
                    # 스스로 표식을 낼 수 있다. 그 단계의 상태가 앞 단계를 건너뛰게 한다.
                    if remember:
                        remember(after, end)
                    yield batch
                    del batch
                del chunk, made
                # 다음을 달라고 했으니 이 청크는 처리됐거나 GPU 안에 모이는 중이다. group_by처럼
                # 끝까지 모으는 단계는 중간에 내보내는 것이 없어서 여기서만 알 수 있다.
                on_passed(end)
                if mark and (found := mark(after, end)):
                    yield found

    running = [decoded()]
    for step in engine.steps:
        running.append(apart(step, running[-1]) if mark else step.run(running[-1]))
    try:
        yield from running[-1]
    finally:
        # 한 단계가 오류로 끝나면 그 앞의 단계들은 멈춘 채 남는다. 사용자가 예외를 쥐고 있는 동안
        # 정렬용 스레드와 디스크의 임시 파일이 남지 않게 여기서 끝낸다.
        for batches in reversed(running):
            batches.close()


class Interrupts:
    """멈추라는 신호를 예외로 바꾼다. with 안에서만 그렇게 한다.

    Ctrl+C만이 아니라 터미널을 닫거나 kill로 끌 때도 예외로 바꿔야 쓰다 만 파일을 지울 수 있다.
    """

    def __init__(self):
        self._received = []
        self._usual = {}

    def __enter__(self):
        usual = {signal.SIGINT: signal.default_int_handler, signal.SIGTERM: signal.SIG_DFL}
        if hasattr(signal, "SIGHUP"):
            usual[signal.SIGHUP] = signal.SIG_DFL
        # 신호 처리는 메인 스레드에서만 바꿀 수 있고, 사용자가 따로 정한 처리는 건드리지 않는다.
        if threading.current_thread() is threading.main_thread():
            self._usual = {n: how for n, how in usual.items() if signal.getsignal(n) is how}
        for number in self._usual:
            signal.signal(number, self._remember)
        return self

    def __exit__(self, *_):
        for number, handler in self._usual.items():
            signal.signal(number, handler)

    def _remember(self, number, frame):
        # 터미널을 닫으면 신호가 여러 번 올 수 있다. 정리하는 도중에 또 끊지 않는다.
        again = number in self._received
        self._received.append(number)
        if number == signal.SIGINT or not again:
            self.check()

    def check(self):
        """신호를 받았으면 예외를 낸다. 청크마다 부른다.

        C 코드가 파이썬을 되부르는 순간에 신호가 들어오면 파이썬은 그 예외를 버리고 계속
        실행한다. 받은 사실을 기억해 두어야 다음 청크에서라도 멈출 수 있다.
        """
        if self._received:
            number = self._received[0]
            # 신호로 끝난 프로그램의 종료 코드는 128 + 신호 번호로 적는 것이 관례다.
            raise KeyboardInterrupt if number == signal.SIGINT else SystemExit(128 + number)


class InMemory:
    """결과를 파일에 쓰지 않고 모아 둔다."""

    def __init__(self):
        self.batches = []

    def write(self, batch):
        self.batches.append(batch)
        return True


def check_target(path, schema, overwrite):
    """GPU를 켜기 전에 저장할 수 있는 열과 곳인지부터 확인한다."""
    find_writer(path).check(schema)
    if path.is_dir():
        inside = path / f"result{path.suffix}"
        raise GPUPrepError(
            f"{path}은(는) 폴더입니다. 결과는 파일 하나로 저장하니 {inside}처럼 그 안의 파일 "
            "이름이나 다른 이름을 적어 주세요."
        )
    if path.exists() and not overwrite:
        # 전에 결과를 다 만들고 정리하기 직전에 꺼졌으면, 남은 것을 지울 기회가 여기뿐이다.
        Unfinished(path, None).clean_up()
        raise GPUPrepError(f"{path}이(가) 이미 있습니다. 덮어쓰려면 overwrite=True를 넣으세요.")
    if not path.parent.is_dir():
        raise GPUPrepError(f"저장할 폴더가 없습니다: {path.parent}")
    if not os.access(path.parent, os.W_OK):
        raise GPUPrepError(f"파일을 만들 권한이 없는 폴더입니다: {path.parent}")


@contextmanager
def open_writer(path, schema, engine, unfinished):
    """임시 파일에 쓰고 끝까지 성공했을 때만 진짜 이름을 붙인다.

    중간에 멈춰도 반쪽짜리 결과가 완성된 파일처럼 남지 않는다. 이어 할 수 있으면 임시 파일을 남긴다.
    """
    partial = unfinished.partial
    ends = unfinished.begin()
    try:
        writer = engine.open_writer(partial, schema, path, ends)
        try:
            yield writer
            writer.close()
        except BaseException:
            writer.abort()
            raise
        unfinished.finish(path)
    except (ExpressionError, FileFormatError) as error:
        # 같은 코드로 이어 해도 같은 곳에서 또 멈춘다. 고친 코드나 파일로는 처음부터 해야 한다.
        if not isinstance(error.__cause__, OSError):
            unfinished.discard()
        raise
    except OSError as error:
        if error.errno not in (errno.ENOSPC, errno.EDQUOT, errno.EFBIG):
            raise
        written = partial.stat().st_size / 1e6 if partial.exists() else 0
        free = shutil.disk_usage(path.parent).free / 1e6
        if error.errno == errno.EFBIG:
            unfinished.discard()  # 이어 해도 같은 크기에서 또 막힌다.
        kept = unfinished.keep()
        raise GPUPrepError(_no_space(error, path, written, free, kept)) from error
    finally:
        unfinished.keep()


def _no_space(error, path, written, free, kept):
    nothing_left = "쓰다 만 파일은 지웠습니다."
    if kept:
        nothing_left = (
            f"저장한 데까지 {path.name}.partial에 남겨 두어, 다시 실행하면 이어서 합니다."
        )
    if error.errno == errno.EFBIG:
        return (
            f"{path}이(가) {written:,.0f}MB를 넘자 운영체제가 더 쓰지 못하게 했습니다. "
            f"{nothing_left} 파일 하나의 크기에 제한이 없는 곳에 저장하거나"
            "(FAT32는 4GB까지입니다), select()로 필요한 열만 남겨 주세요."
        )
    return (
        f"{path}을(를) {written:,.0f}MB까지 쓰고 디스크가 가득 찼습니다(남은 자리 {free:,.0f}MB). "
        f"{nothing_left} 디스크를 비우거나, 다른 디스크의 폴더에 저장하거나, "
        "select()로 필요한 열만 남겨 주세요."
    )
