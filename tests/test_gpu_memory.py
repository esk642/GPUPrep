"""VRAM을 상한 안에서 나눠 쓰는지. 결과가 같은지는 test_gpu_steps.py에서 본다."""

import gc
import os
import subprocess
import sys
import threading
import time

import pytest
from capture import random_traffic
from conftest import has_gpu

import gpuprep as gpp
from gpuprep import col
from gpuprep.engine import parse_size

needs_gpu = pytest.mark.skipif(not has_gpu(), reason="쓸 수 있는 NVIDIA GPU나 CuPy가 없음")
MB = 1024 * 1024


def test_sizes():
    assert parse_size("4GB") == 4096 * MB
    assert parse_size(" 1.5 gb") == 1536 * MB
    assert parse_size("512MB") == 512 * MB
    assert parse_size(1000) == 1000
    for wrong in ("4", "GB", "4TB", "-1GB", "nanGB", 0, -5, 1.5, True):
        with pytest.raises(ValueError, match="4GB"):
            parse_size(wrong)


def test_the_limit_is_checked_even_on_cpu(pcap, tmp_path):
    data = pcap(random_traffic(100))
    data.write(tmp_path / "a.parquet", progress=False, device="cpu", vram="2GB")
    with pytest.raises(ValueError, match="vram"):
        data.write(tmp_path / "b.parquet", progress=False, device="cpu", vram="많이")


@needs_gpu
def test_a_limit_too_small_to_start(pcap, tmp_path):
    with pytest.raises(gpp.GpuError, match='vram="1GB"'):
        pcap(random_traffic(100)).write(
            tmp_path / "a.parquet", progress=False, device="gpu", vram="100MB"
        )
    assert not list(tmp_path.glob("a*"))


@needs_gpu
def test_vram_is_returned_as_soon_as_write_ends(pcap, tmp_path):
    """이어서 학습을 시작할 수 있어야 한다. 파이썬이 나중에 치워 주기를 기다리지 않는다."""
    import rmm

    data = pcap(random_traffic(2000))
    counted = data.group_by("src_ip").agg(n=gpp.count(), size=col("length").mean())
    gap = col("timestamp") - col("timestamp").previous("src_ip")
    gc.collect()
    gc.disable()
    try:
        for dataset in (counted, data.select(gap=gap), data):
            dataset.write(tmp_path / "a.parquet", progress=False, overwrite=True, device="gpu")
            pools = [o for o in gc.get_objects() if isinstance(o, rmm.mr.StatisticsResourceAdaptor)]
            assert not pools
    finally:
        gc.enable()


@pytest.fixture
def memory():
    from gpuprep.gpu.memory import OUTSIDE_POOL, GpuMemory

    with GpuMemory(OUTSIDE_POOL + 100 * MB) as memory:
        yield memory


@needs_gpu
def test_the_limit_is_a_wall(memory):
    import cupy as cp

    assert memory.budget == 100 * MB
    with pytest.raises(MemoryError):
        cp.empty(101 * MB, cp.uint8)


@needs_gpu
def test_work_alone_never_overlaps(memory):
    """재는 동안에도 사용량을 바르게 알아야 다른 일이 끼어들지 않는다."""
    import cupy as cp

    kept = cp.empty(60 * MB, cp.uint8)
    events = []

    def other():
        with memory.reserve(10 * MB):
            events.append("other")

    with memory.reserve() as turn, memory.measured():
        thread = threading.Thread(target=other)
        thread.start()
        cp.empty(20 * MB, cp.uint8)
        del kept
        time.sleep(0.05)
        events.append("alone")
    thread.join(5)
    assert events == ["alone", "other"]
    assert turn.by_itself


@needs_gpu
def test_what_others_free_does_not_hide_the_need(memory):
    import cupy as cp

    others = cp.empty(60 * MB, cp.uint8)
    with memory.reserve(), memory.measured() as peak:
        del others
        cp.empty(20 * MB, cp.uint8)
    assert peak[0] >= 20 * MB


@needs_gpu
def test_too_big_reservations_do_not_wait_forever(memory):
    """둘 다 상한보다 많이 필요해도 하나씩은 지나간다."""
    done = []

    def work():
        with memory.reserve(1000 * MB) as turn:
            done.append(turn.fits)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5)
    assert done == [False] * 4


@needs_gpu
def test_work_known_to_be_too_big_is_split_before_it_fails(memory):
    import cupy as cp

    tried = []

    def work(first, last):
        tried.append(last - first)
        cp.empty((last - first) * MB, cp.uint8)
        return first, last

    job = memory.job()
    assert list(job.fit(40, work, 40 * MB)) == [(0, 40)]
    # 1행에 1MB가 드는 것을 배웠으므로 110행은 시도하지 않고 나눈다.
    assert list(job.fit(110, work, 110 * MB)) == [(0, 55), (55, 110)]
    assert tried == [40, 55, 55]
    assert memory.processing.failures == 0


@needs_gpu
def test_a_wrong_expectation_is_corrected_once(memory):
    """같은 실패를 되풀이하지 않는다."""
    import cupy as cp

    each, tried = [MB], []

    def work(first, last):
        tried.append(last - first)
        cp.empty((last - first) * each[0], cp.uint8)
        return first, last

    job = memory.job()
    list(job.fit(40, work, 0))
    each[0] = 2 * MB  # 글자가 갑자기 길어졌다.
    kept = cp.empty(30 * MB, cp.uint8)
    list(job.fit(40, work, 0))
    failures = memory.processing.failures
    list(job.fit(40, work, 0))
    list(job.fit(40, work, 0))
    assert failures == 2 and memory.processing.failures == 2
    assert tried[-4:] == [20, 20, 20, 20]
    del kept


class FakeTable:
    def __init__(self, nbytes):
        self.nbytes = nbytes
        self.num_rows = 1

    @classmethod
    def concat(cls, tables):
        return cls(sum(table.nbytes for table in tables))


@pytest.fixture
def gathered(memory, monkeypatch):
    """모은 크기마다 behave(크기)를 부르고, 모은 크기들을 돌려준다."""
    from gpuprep.gpu import engine

    monkeypatch.setattr(engine, "GpuTable", FakeTable)

    def run(behave, count=200):
        memory.saving.largest_table = 1  # 저장은 거의 자리를 쓰지 않는다고 본다.
        sizes = []
        for table in engine.Gather(memory).run(FakeTable(MB) for _ in range(count)):
            behave(table.nbytes)
            sizes.append(table.nbytes // MB)
        assert sum(sizes) == count
        return sizes

    return run


@needs_gpu
def test_gathers_more_while_it_gets_faster(memory, gathered):
    def fixed_cost_only(size):
        memory.processing.seconds += 1  # 크기와 상관없이 같은 시간

    sizes = gathered(fixed_cost_only)
    assert sizes[:4] == [6, 12, 24, 48]


@needs_gpu
def test_stops_growing_when_it_does_not_help(memory, gathered):
    def proportional(size):
        memory.processing.seconds += size

    sizes = gathered(proportional)
    assert max(sizes) == 12


@needs_gpu
def test_gathers_less_when_vram_is_short(memory, gathered):
    def hungry(size):
        memory.processing.seconds += 1
        memory.processing.largest_need = 20 * size

    # 100MB 안에 모은 표와 그 20배(와 여유분)가 들어가야 하므로 3MB까지만 모을 수 있다.
    assert set(gathered(hungry)[1:-1]) == {3}

    def failing(size):
        memory.processing.seconds += 1
        memory.processing.failures += size > 5 * MB

    assert set(gathered(failing)[1:-1]) == {3}


@needs_gpu
def test_two_writes_at_once_leave_nothing_behind(pcap, tmp_path):
    """GPU는 차례로 쓰고, 끝나면 사용자의 할당자를 그대로 돌려놓는다."""
    import cupy as cp
    import rmm

    data = pcap(random_traffic(3000), chunk_size=50_000)
    before = type(rmm.mr.get_current_device_resource()), cp.cuda.get_allocator()
    errors = []

    def work(name):
        try:
            for _ in range(3):
                data.write(tmp_path / name, progress=False, overwrite=True, device="gpu")
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=work, args=(f"{i}.parquet",)) for i in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert not errors and not any(thread.is_alive() for thread in threads)
    assert (type(rmm.mr.get_current_device_resource()), cp.cuda.get_allocator()) == before


@needs_gpu
def test_auto_uses_cpu_when_others_fill_the_vram(pcap, tmp_path, monkeypatch, capfd):
    monkeypatch.setattr("gpuprep.engine.USAGE.is_worth", lambda size: True)
    monkeypatch.setattr("gpuprep.gpu.memory.free_bytes", lambda: 60 * MB)
    data = pcap(random_traffic(100))
    with pytest.warns(UserWarning, match="60MB뿐이라 CPU로") as caught:
        data.write(tmp_path / "a.parquet")
    assert caught[0].filename == __file__
    assert "CPU)" in "".join(capfd.readouterr())


SCRIPT = """
import multiprocessing, sys, gpuprep as gpp

def work(name):
    gpp.read(sys.argv[1]).write(sys.argv[2] + name, progress=False, device="auto")

gpp.engine.USAGE.is_worth = lambda size: True
gpp.ram.Ram.is_enough_for = lambda self, device: True
work("a.parquet")
if sys.argv[3] == "fork":
    child = multiprocessing.get_context("fork").Process(target=work, args=("b.parquet",))
    child.start()
    child.join()
"""


@pytest.fixture
def run_script(pcap, tmp_path):
    source = pcap(random_traffic(100))._reader.path

    def run(how, **env):
        done = subprocess.run(
            [sys.executable, "-c", SCRIPT, source, f"{tmp_path}/", how],
            env=os.environ | env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, done.stderr
        return done.stderr

    return run


@needs_gpu
def test_a_forked_process_is_told_to_spawn(run_script, tmp_path):
    shown = run_script("fork")
    assert shown.count("spawn") == 1 and "드라이버" not in shown
    assert (tmp_path / "b.parquet").exists()


@needs_gpu
def test_works_when_kernels_cannot_be_stored(run_script, tmp_path):
    if os.geteuid() == 0:
        pytest.skip("관리자는 어디에나 쓸 수 있다")
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    shown = run_script("once", CUPY_CACHE_DIR=str(locked / "kernels"))
    assert shown.count("CUPY_CACHE_DIR") == 1
    assert "<string>:5" in shown  # 경고는 사용자가 write()를 부른 줄을 가리킨다.
    assert (tmp_path / "a.parquet").exists()
