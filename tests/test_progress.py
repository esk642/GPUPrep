"""진짜 터미널(pty)에서 진행 화면과 종료 뒤의 정리를 확인한다."""

import os
import re
import signal
import subprocess
import sys
import threading

import pytest
from capture import random_traffic

from gpuprep.conveyor import Ahead, WriteBehind
from gpuprep.formats.parquet.writer import ParquetWriter
from gpuprep.run import Interrupts

pty = pytest.importorskip("pty", reason="pty는 Linux와 macOS에만 있음")
import fcntl  # noqa: E402
import struct  # noqa: E402
import termios  # noqa: E402

# 청크마다 조금씩 쉬어서 도중에 끊을 시간을 만든다.
SCRIPT = """
import sys, threading, time
import gpuprep as gpp
if "{device}" == "gpu":
    from gpuprep.gpu.steps import Filter
else:
    from gpuprep.steps import Filter

run = Filter.run
def slow(self, batches):
    for number, batch in enumerate(run(self, batches)):
        time.sleep({delay})
        if number == {fail_at}:
            raise RuntimeError("일부러 낸 오류")
        yield batch
Filter.run = slow

try:
    data = gpp.read(sys.argv[1], chunk_size=100_000)
    data.filter(gpp.col("length") > 0).write(sys.argv[2], device="{device}")
finally:
    print("남은 스레드", threading.active_count() - 1, flush=True)
"""


def run_in_terminal(folder, content, device, *, delay=0, fail_at=-1, interrupt=None):
    source, output = folder / "capture.pcap", folder / "out.parquet"
    source.write_bytes(content)
    screen, terminal = pty.openpty()
    fcntl.ioctl(terminal, termios.TIOCSWINSZ, struct.pack("HHHH", 24, 120, 0, 0))
    before = termios.tcgetattr(terminal)
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            SCRIPT.format(delay=delay, fail_at=fail_at, device=device),
            source,
            output,
        ],
        stdin=terminal,
        stdout=terminal,
        stderr=terminal,
        # 파이썬 3.13부터 오류 글에 색이 섞여 글자를 찾을 수 없다.
        env=os.environ | {"TERM": "xterm-256color", "PYTHON_COLORS": "0"},
    )
    shown = b""
    try:
        # 검사할 설정이 사라지지 않도록 terminal은 끝까지 열어 두고, 끝난 표시까지만 읽는다.
        while b"\xec\x8a\xa4\xeb\xa0\x88\xeb\x93\x9c " not in shown or process.poll() is None:
            if interrupt and b"Save:      0%" in shown:
                process.send_signal(interrupt)
                interrupt = None
            os.set_blocking(screen, False)
            try:
                shown += os.read(screen, 65536)
            except BlockingIOError:
                try:
                    process.wait(0.02)
                except subprocess.TimeoutExpired:
                    pass
        try:
            while more := os.read(screen, 65536):
                shown += more
        except (BlockingIOError, OSError):
            pass
        assert termios.tcgetattr(terminal) == before
    finally:
        process.kill()
        process.wait()
        os.close(screen)
        os.close(terminal)

    text = shown.decode()
    assert "남은 스레드 0" in text
    assert "\x1b[?25l" not in text  # 커서를 숨기지 않으니 강제로 꺼져도 되살릴 것이 없다
    assert not list(folder.glob("*.partial"))
    return process.returncode, output, text


def last_bars(text):
    return {
        stage: re.findall(rf"{stage}: .*?\]", text)[-1] for stage in ("Read", "Process", "Save")
    }


def test_success(tmp_path, device):
    code, output, text = run_in_terminal(tmp_path, random_traffic(2000, seed=1), device)
    assert code == 0 and output.exists()
    for bar in last_bars(text).values():
        assert "100%|████████████████████|" in bar and "interrupted" not in bar
    assert "out.parquet: 2,000 rows saved, 0 filtered out (" in text


def test_ctrl_c(tmp_path, device):
    code, output, text = run_in_terminal(
        tmp_path, random_traffic(5000, seed=1), device, delay=0.2, interrupt=signal.SIGINT
    )
    assert code == -signal.SIGINT and not output.exists()
    assert "interrupted" in last_bars(text)["Save"]
    assert "rows saved" not in text


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP])
def test_being_closed_leaves_nothing(tmp_path, device, number):
    """kill로 끄거나 터미널을 닫아도 쓰다 만 파일이 남지 않는다."""
    code, output, text = run_in_terminal(
        tmp_path, random_traffic(5000, seed=1), device, delay=0.2, interrupt=number
    )
    assert code == 128 + number
    assert [path.name for path in tmp_path.iterdir()] == ["capture.pcap"]
    assert "rows saved" not in text


def test_error(tmp_path, device):
    code, output, text = run_in_terminal(tmp_path, random_traffic(5000, seed=1), device, fail_at=1)
    assert code == 1 and not output.exists()
    assert "interrupted" in last_bars(text)["Save"]
    assert text.count("RuntimeError: 일부러 낸 오류") == 1


def test_warning_goes_above_the_bars(tmp_path, device):
    code, output, text = run_in_terminal(tmp_path, random_traffic(2000, seed=1)[:-5], device)
    assert code == 0 and output.exists()
    # 경고가 나온 뒤에 막대 세 줄이 다시 온전히 그려져야 한다.
    after = text[text.index("TruncatedFileWarning") :]
    assert all("100%" in bar for bar in last_bars(after).values())


def test_ctrl_c_is_not_lost_inside_c_code(pcap, tmp_path, monkeypatch, device):
    # C 코드가 예외를 버리는 상황: 신호는 왔지만 KeyboardInterrupt는 사라진다.
    if device == "gpu":
        from gpuprep.formats.parquet.gpu_writer import GpuParquetWriter as Writer
    else:
        Writer = ParquetWriter
    data = pcap(random_traffic(2000), chunk_size=100_000)
    write, written = Writer.write, []

    def swallow(self, batch):
        written.append(1)
        try:
            signal.raise_signal(signal.SIGINT)
        except KeyboardInterrupt:
            pass
        return write(self, batch)

    monkeypatch.setattr(Writer, "write", swallow)
    with pytest.raises(KeyboardInterrupt):
        data.write(tmp_path / "out.parquet", progress=False, device=device)
    assert len(written) == 1
    assert not list(tmp_path.glob("out.parquet*"))
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM])
def test_signals_wait_while_threads_start(monkeypatch, tmp_path, number):
    """스레드를 켜는 도중에 끊기면 파이썬의 잠금이 풀리지 않아 영영 멈출 수 있다."""
    usual = signal.getsignal(number)
    start = threading.Thread.start
    started = []

    def interrupted(thread):
        signal.raise_signal(number)
        start(thread)
        started.append(thread)

    monkeypatch.setattr(threading.Thread, "start", interrupted)
    for make in (lambda: Ahead(iter([1])).__enter__(), lambda: WriteBehind(tmp_path / "x")):
        with pytest.raises((KeyboardInterrupt, SystemExit)), Interrupts():
            make()
        assert not started.pop().is_alive()
        assert signal.getsignal(number) is usual
