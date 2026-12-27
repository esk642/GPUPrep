"""파일 쓰기를 다른 스레드에 맡겨도 내용과 오류가 사라지지 않는지."""

import subprocess
import sys
import threading

import pytest

from gpuprep.conveyor import Ahead, WriteBehind


def test_keeps_order_and_content(tmp_path):
    pieces = [bytes([i % 256]) * (i * 37 % 5000) for i in range(300)]
    output = WriteBehind(tmp_path / "out", limit=4000)
    for piece in pieces:
        assert output.write(memoryview(piece)) == len(piece)
    assert output.tell() == sum(map(len, pieces))
    output.finish()
    assert (tmp_path / "out").read_bytes() == b"".join(pieces)


def test_full_disk_is_reported_without_blocking():
    output = WriteBehind("/dev/full", limit=1000)
    for _ in range(50):
        output.write(b"x" * 900)
    with pytest.raises(OSError, match="No space"):
        output.finish()


def test_abort_leaves_no_thread(tmp_path):
    output = WriteBehind(tmp_path / "out")
    for _ in range(100):
        output.write(b"x" * 1_000_000)
    output.abort()
    output.write(b"late")  # 늦게 온 것은 버린다.
    assert not [t for t in threading.enumerate() if t.name == "gpuprep-write"]


def test_interrupt_while_the_thread_starts(monkeypatch):
    started = threading.Thread.start

    def interrupted(thread):
        started(thread)
        raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "start", interrupted)
    before = threading.active_count()
    with pytest.raises(KeyboardInterrupt), Ahead(iter(range(10))):
        pass
    assert threading.active_count() == before


EXIT_WHILE_WAKING = """
import importlib.util, time
from gpuprep import engine

def slow():
    time.sleep(0.5)
    print("다 켰다", flush=True)

engine._wake = slow
importlib.util.find_spec = lambda name: True
try:
    engine.choose_device("auto")
finally:
    raise SystemExit
"""


def test_the_program_does_not_end_while_the_gpu_is_waking():
    """켜는 도중에 끝나면 드라이버 안에서 비정상으로 죽을 수 있다."""
    done = subprocess.run([sys.executable, "-c", EXIT_WHILE_WAKING], capture_output=True, text=True)
    assert "다 켰다" in done.stdout, done.stderr
