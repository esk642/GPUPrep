"""진행 화면.

읽기(Read), 처리(Process), 저장(Save)이 각각 원본 파일의 어디까지 왔는지 보여준다. 필터를
거치면 출력 크기가 달라지므로, 세 단계 모두 원본의 바이트로 세어야 서로 비교할 수 있다.

터미널이 아니면(로그 파일, Jupyter) 막대 대신 가끔 한 줄씩 남긴다.
"""

import os
import sys
import time
import warnings
from contextlib import contextmanager

from gpuprep import _progresskit as progresskit

READ, PROCESS, SAVE = "Read", "Process", "Save"
STAGES = (READ, PROCESS, SAVE)

REDRAW_SECONDS = 0.1
LOG_INTERVAL_SECONDS = 10

# 막대 아래에서 단계마다의 처리량을 보여주는 줄.
SPEEDS = "speeds"
OPTIMIZING = "Optimizing..."


class Progress:
    def __init__(self, main_bytes, side_bytes=0, enabled=True):
        """main은 흘려보내는 파일, side는 join()으로 붙이려고 먼저 다 읽는 파일들."""
        self.rows_read = 0
        # (가장 느렸던 단계, GPU를 쓴 비율). 재지 못했으면 None.
        self.summary = None
        self._speeds = ""
        self._main = self.size = main_bytes
        self._total = main_bytes + side_bytes
        self._side = side_bytes
        self._side_read = self._main_read = 0
        self._enabled = enabled
        self._done = dict.fromkeys(STAGES, 0)
        self._view = None
        self._resumed = 0
        self._last_words = None

    def __enter__(self):
        return self

    def resume(self, state):
        """전에 하던 것(Unfinished.state)을 이어서 한다. start()보다 먼저 부른다."""
        self.rows_read = state["rows_read"]
        position, saved = state["end"], state["saved"]
        self._resumed = self._main_read = position
        self._done[READ] = self._done[PROCESS] = position
        self._done[SAVE] = saved * self._total // max(self._main, 1)
        if self._enabled:
            self._print(f"Resuming from {self._how_far(state)}")

    @contextmanager
    def telling_what_is_kept(self, name, unfinished):
        """중단됐는데 이어 할 수 있으면 막대를 치운 뒤에 그렇다고 알린다."""
        try:
            yield
        except BaseException:
            if unfinished.state and self._enabled:
                kept = unfinished.partial
                done = self._how_far(unfinished.state)
                size = unfinished.size() / 1e6
                self._last_words = (
                    f"{name}: stopped, {done} kept in {kept.name} ({size:,.0f}MB). "
                    "Run the same code again to continue."
                )
            raise

    def _how_far(self, state):
        """정렬처럼 다 읽은 뒤에야 저장하는 일은 읽은 것과 저장한 것이 크게 다르다."""
        read, saved = (
            min(state[name], self._main) * 100 // max(self._main, 1) for name in ("end", "saved")
        )
        return f"{read}%" if read == saved else f"{read}% read and {saved}% saved"

    def start(self):
        """출력 파일을 연 뒤에 부른다. 잘못된 경로 같은 오류에는 막대를 그리지 않는다."""
        self._started = self._last_log = time.monotonic()
        if not self._enabled or not _is_terminal(sys.stderr) or os.environ.get("TERM") == "dumb":
            return
        self._view = progresskit.Progress(
            tasks=[progresskit.TaskSpec(stage, total=self._total, unit="B") for stage in STAGES],
            rows=[
                *(progresskit.BarRow(stage) for stage in STAGES),
                progresskit.TextRow(SPEEDS, template="{text}"),
            ],
            stream=sys.stderr,
            backend="terminal",
            style=progresskit.Style(width=100, bar_width=20),
            interval=REDRAW_SECONDS,
            log_events=False,
            log_format="compact",
            wrap_logs=False,
        )
        # 경고가 막대 사이에 끼어들면 화면이 깨지므로 막대 위에 찍는다.
        self._show_warning = warnings.showwarning
        warnings.showwarning = self._warn_above_bars
        self._draw(lambda view: view.start())
        self._draw(lambda view: view.set_text(SPEEDS, text=OPTIMIZING))
        for stage in STAGES:
            done = self._done[stage]
            if done:
                # 처음부터 이만큼 한 것으로 세면 속도와 남은 시간이 엉뚱해진다.
                self._draw(lambda view, stage=stage, done=done: self._restore(view, stage, done))
            else:
                self._draw(lambda view, stage=stage: view.task(stage).start())

    def _restore(self, view, stage, done):
        view.task(stage).restore(current=done)

    def __exit__(self, kind, error, _):
        if self._view is not None:
            try:
                if error is not None:
                    self._draw(self._stop_unfinished)
                self._draw(lambda view: view.close())
            finally:
                self._remove_view()
        if self._last_words:
            self._print(self._last_words)

    def read(self, position):
        self._main_read = position
        self._move(READ, self._side_read + position)

    def side_read(self, size):
        """붙일 표를 size바이트 더 읽었다."""
        # 커서 RAM에 두지 못한 표는 두 번 읽을 수 있다. 전체 양에는 한 번만 들어 있다.
        self._side_read = min(self._side_read + size, self._side)
        self._move(READ, self._side_read + self._main_read)
        self._move(PROCESS, self._side_read)

    def processed(self, position):
        self._move(PROCESS, self._side_read + position)

    def saved(self, position):
        # 붙일 표는 따로 저장하지 않으므로, 흘려보내는 파일만으로 얼마나 끝났는지 정한다.
        self._move(SAVE, position * self._total // max(self._main, 1))

    def speeds(self, speeds, waiting, is_searching):
        """단계마다 일하는 동안의 처리량. waiting은 앞이나 뒤를 기다리느라 노는 단계들."""
        parts = [
            f"{stage} {_speed(speeds[stage.lower()])}"
            + (" (waiting)" if stage.lower() in waiting else "")
            for stage in STAGES
        ]
        self._speeds = (f"{OPTIMIZING} " if is_searching else "") + " | ".join(parts)
        if self._enabled:
            self._draw(lambda view: view.set_text(SPEEDS, text=self._speeds))

    def finish(self, words, excluded, device):
        """결과 파일에 진짜 이름을 붙인 뒤에 부른다. words는 무엇이 끝났는지."""
        for stage in STAGES:
            self._move(stage, self._total)
            self._draw(lambda view, stage=stage: view.task(stage).complete())
        drew_bars = self._view is not None
        # 막대와 함께 남는 줄이라, 끝났는데 맞추는 중이라고 적혀 있으면 안 된다.
        self._speeds = self._speeds.removeprefix(OPTIMIZING).strip() or " "
        self._draw(lambda view: view.set_text(SPEEDS, text=self._speeds))
        self.__exit__(None, None, None)
        if not self._enabled:
            return

        if self.summary is not None:
            slowest, busy = self.summary
            device += "" if busy is None else f" {busy:.0%} busy"
            device += f", slowest: {slowest}"
        text = words
        if excluded is not None:
            text += f", {excluded:,} filtered out"
        if drew_bars:
            text += f" ({device})"
        else:
            seconds = time.monotonic() - self._started
            speed = (self._total - self._resumed) / 1e6 / max(seconds, 1e-9)
            # 다 읽은 뒤에 끊긴 정렬을 이어 하면 새로 읽는 것이 없다.
            speed = f"{speed:,.0f}MB/s, " if speed > 0 else ""
            text += f" ({seconds:.1f}s, {speed}{device})"
        self._print(text)

    def _move(self, stage, position):
        # 캡처 중인 파일은 읽는 동안 커져서 처음에 잰 크기를 넘을 수 있다.
        position = min(position, self._total)
        if not self._enabled or position <= self._done[stage]:
            return
        self._done[stage] = position
        if self._view is not None:
            self._draw(lambda view: self._show(view, stage, position))
        elif time.monotonic() - self._last_log >= LOG_INTERVAL_SECONDS:
            self._last_log = time.monotonic()
            shares = "  ".join(f"{s} {self._done[s] * 100 // self._total}%" for s in STAGES)
            self._print(f"{shares}  {self._speeds}".rstrip())

    def _show(self, view, stage, position):
        task = view.task(stage)
        task.update(current=position)
        # 저장은 파일을 닫고 이름을 붙여야 끝난 것이라 finish()에서 완료로 바꾼다. 이어 하면서 이미
        # 끝까지 간 막대도 그렇다.
        if position == self._total and stage != SAVE:
            task.complete()

    def _stop_unfinished(self, view):
        for stage in STAGES:
            task = view.task(stage)
            status = task.snapshot().status
            if status == "pending":
                task.start()  # 막대를 그리자마자 멈추면 아직 시작하지 않은 단계가 있다.
            if status in ("pending", "running"):
                task.interrupt()

    def _draw(self, action):
        """화면을 그리지 못해도 전처리는 계속한다."""
        # 단계마다 스레드가 달라서, 확인한 뒤에 다른 스레드가 화면을 치울 수 있다.
        view = self._view
        if view is None:
            return
        try:
            action(view)
        except (progresskit.ProgressError, OSError, ValueError):
            self._remove_view()

    def _remove_view(self):
        if self._view is not None:
            self._view = None
            # 여러 write()가 겹치면 켠 순서대로 끝나지 않는다. 남이 바꿔 둔 것은 그대로 둔다.
            if warnings.showwarning == self._warn_above_bars:
                warnings.showwarning = self._show_warning

    def _warn_above_bars(self, message, category, filename, lineno, file=None, line=None):
        if self._view is None:
            self._show_warning(message, category, filename, lineno, file, line)
            return
        text = warnings.formatwarning(message, category, filename, lineno, line)
        self._draw(lambda view: view.log(text.rstrip()))

    def _print(self, text):
        # 화면이 없는 프로그램은 sys.stderr가 None이고, 닫혔거나 로그로 돌려 둔 것일 수도 있다.
        try:
            if sys.stderr is not None:
                print(text, file=sys.stderr)
                sys.stderr.flush()
        except (OSError, ValueError, AttributeError):
            self._enabled = False


def _speed(speed):
    if speed is None:
        return "-"
    return f"{speed / 1e9:.1f}GB/s" if speed >= 1e9 else f"{speed / 1e6:,.0f}MB/s"


def _is_terminal(stream):
    """터미널에 이어져 있는지. sys.stderr를 write()만 있는 것으로 바꿔 두는 프로그램도 있다."""
    try:
        return stream.isatty()
    except (AttributeError, ValueError):
        return False
