"""앞 단계를 기다리지 않고 단계들을 겹쳐 돌린다."""

import io
import signal
import threading
import time
from collections import deque
from contextlib import contextmanager
from functools import partial


class Stopped(Exception):
    """앞 단계를 멈췄으니 더 기다리지 말라는 뜻. 멈추라고 한 쪽 밖으로는 나가지 않는다."""


@contextmanager
def undisturbed():
    """스레드를 켜는 것처럼 도중에 끊기면 안 되는 짧은 일을 할 때, 신호 처리를 끝난 뒤로 미룬다.

    스레드를 켜는 도중에 Ctrl+C가 예외를 내면, 파이썬이 스레드 목록을 지키려고 건 잠금이 풀리지
    않을 수 있다. 그러면 새 스레드는 시작도 끝도 못 하고, 그것을 기다리는 쪽도 영영 멈춘다.
    """
    # 신호 처리는 메인 스레드에서만 돌고, 메인 스레드에서만 바꿀 수 있다.
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    received = []
    numbers = [getattr(signal, name, None) for name in ("SIGHUP", "SIGTERM", "SIGINT")]
    usual = {number: signal.getsignal(number) for number in numbers if number is not None}
    usual = {number: handler for number, handler in usual.items() if callable(handler)}
    try:
        for number in usual:
            signal.signal(number, lambda *arguments: received.append(arguments))
        yield
    finally:
        for number, handler in usual.items():
            signal.signal(number, handler)
        # 하던 일이 오류로 끝났어도 받은 신호를 잊지 않는다.
        for number, frame in received:
            usual[number](number, frame)


def _start(thread, stop):
    """스레드를 켠다. 켜는 도중에 Ctrl+C가 들어왔으면 그 스레드를 끝내고 멈춘다.

    아직 with에 들어가기 전이라, 여기서 정리하지 않으면 스레드가 남는다.
    """
    try:
        with undisturbed():
            thread.start()
    except BaseException:
        stop()
        if thread.ident is not None:
            thread.join()
        raise


class Clock:
    """with 안에서 보낸 시간의 합. 다른 스레드가 도중에 물어도 그때까지를 준다."""

    def __init__(self):
        self._total = 0
        self._since = None

    def __enter__(self):
        self._since = time.perf_counter()

    def __exit__(self, *_):
        self._total, self._since = self.seconds, None

    @property
    def seconds(self):
        since = self._since
        return self._total + (0 if since is None else time.perf_counter() - since)


class Ahead:
    """다른 스레드에서 미리 만들어 둔다. 만든 순서 그대로 나온다.

    limit개가 쌓이면 꺼내 갈 때까지 멈춘다. 상한이 없으면 뒤 단계가 느릴 때 파일 전체가
    메모리에 쌓인다. with를 벗어나면 스레드가 끝난 것까지 확인하고 돌아온다.

    limit은 도는 동안 바꿔도 된다. making은 만드는 데, blocked는 쌓을 자리를, starved는 꺼낼 것을
    기다리는 데 든 시간이다. 어느 쪽이 느린지는 이 셋을 나눠 봐야 안다.
    """

    def __init__(self, items, limit=1):
        self._items = items
        self.limit = limit
        self.making, self.blocked, self.starved = Clock(), Clock(), Clock()
        self._ready = deque()
        self._changed = threading.Condition()
        self._finished = self._stopped = False
        self._error = None
        self._thread = threading.Thread(target=self._fill, name="gpuprep-ahead", daemon=True)

    def __enter__(self):
        _start(self._thread, self.stop)
        return self

    def __exit__(self, *_):
        self.stop()
        self._thread.join()

    def stop(self):
        with self._changed:
            self._stopped = True
            self._ready.clear()
            self._changed.notify_all()

    def _fill(self):
        try:
            items = iter(self._items)
            while True:
                with self.making:
                    item = next(items, self)
                if item is self:
                    break
                with self._changed:
                    with self.blocked:
                        self._changed.wait_for(
                            lambda: self._stopped or len(self._ready) < self.limit
                        )
                    if self._stopped:
                        return
                    self._ready.append(item)
                    self._changed.notify_all()
                # 다음 것을 만드는 동안 이미 넘긴 청크를 붙들고 있으면 메모리를 하나 더 쓴다.
                del item
        except BaseException as error:
            self._error = error
        finally:
            # 열어 둔 파일은 이 스레드에서 바로 닫는다.
            if hasattr(self._items, "close"):
                self._items.close()
            with self._changed:
                self._finished = True
                self._changed.notify_all()

    def __iter__(self):
        while True:
            with self._changed:
                with self.starved:
                    self._changed.wait_for(lambda: self._ready or self._finished or self._stopped)
                if self._stopped:
                    # 끝난 것처럼 보이면 group_by나 정렬이 여기까지만 모아 마무리를 시작한다.
                    raise Stopped
                if not self._ready:
                    break
                item = self._ready.popleft()
                self._changed.notify_all()
            yield item
            del item
        if self._error is not None:
            raise self._error


class WriteBehind(io.RawIOBase):
    """쓰라고 한 내용을 받아만 두고, 파일에 쓰는 일은 다른 스레드가 한다.

    디스크를 기다리는 동안 GPU가 다음 표를 압축할 수 있다. limit바이트까지만 받아 두고, 그보다
    밀리면 기다리게 한다.

    libcudf가 부르는 write()에서 난 오류는 아무도 받지 못하고 사라진다. 그래서 write()는 오류를
    내지 않고 기억해 두며, 부른 쪽이 check()나 finish()로 확인해야 한다.
    """

    def __init__(self, path, limit=128 * 1024 * 1024, append=False):
        self._file = open(path, "ab" if append else "wb", buffering=0)
        self._limit = limit
        self._waiting = deque()
        self._waiting_bytes = 0
        self.blocked, self.writing = Clock(), Clock()
        self._total = self._file.seek(0, io.SEEK_END)
        self._finished = False
        self._error = None
        self._changed = threading.Condition()
        self._thread = threading.Thread(target=self._drain, name="gpuprep-write", daemon=True)
        try:
            _start(self._thread, partial(self._stop, discard=True))
        except BaseException:
            self._file.close()
            raise

    def writable(self):
        return True

    def tell(self):
        return self._total

    def write(self, data):
        # 받은 메모리는 libcudf가 곧 다시 쓰므로 복사해 둔다.
        data = bytes(data)
        with self._changed:
            with self.blocked:
                self._changed.wait_for(lambda: self._waiting_bytes < self._limit or self._finished)
            self._total += len(data)
            if not self._finished:
                self._waiting.append(data)
                self._waiting_bytes += len(data)
                self._changed.notify_all()
        return len(data)

    def _drain(self):
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._waiting or self._finished)
                if not self._waiting:
                    return
                data = self._waiting[0]
            try:
                rest = memoryview(data)
                with self.writing:
                    while rest:
                        rest = rest[self._file.write(rest) :]
            except OSError as error:
                self._error = error
                self._stop(discard=True)
                return
            with self._changed:
                # 그 사이에 abort()가 비웠을 수 있다.
                if self._waiting:
                    self._waiting.popleft()
                    self._waiting_bytes -= len(data)
                self._changed.notify_all()

    def _stop(self, discard):
        with self._changed:
            self._finished = True
            if discard:
                self._waiting.clear()
                self._waiting_bytes = 0
            self._changed.notify_all()

    def check(self):
        if self._error is not None:
            raise self._error

    def wait(self):
        """받아 둔 것을 모두 쓸 때까지 기다린다."""
        with self._changed:
            self._changed.wait_for(lambda: not self._waiting or self._finished)
        self.check()

    def finish(self):
        """받아 둔 것을 모두 쓰고 파일을 닫는다."""
        self._stop(discard=False)
        self._thread.join()
        self._file.close()
        self.check()

    def abort(self):
        """남은 것을 버리고 파일을 닫는다."""
        self._stop(discard=True)
        self._thread.join()
        self._file.close()
