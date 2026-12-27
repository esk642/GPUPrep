"""속도를 스스로 맞추기: 고르는 계산이 맞는지와, 무엇으로 바꿔도 결과가 같은지."""

import io
import os
import random
import threading
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from capture import random_traffic
from special_files import random_fastq, random_las

import gpuprep as gpp
from gpuprep import col, tuning
from gpuprep.conveyor import Ahead
from gpuprep.formats.reading import Reading
from gpuprep.progress import Progress
from gpuprep.ram import MB, Ram
from gpuprep.tuning import Choice, Counted, Limits, Search, Trial

START = Choice(read=64 * MB, readers=1, workers=1, queue=1, write=256 * MB)


class Machine:
    """단계마다 고정 비용과 MB당 시간(ms)을 정해 둔 가짜 컴퓨터."""

    def __init__(self, fetch=(1, 0.1), find=(0, 0), decode=(5, 0.1), steps=0.1, encode=(20, 0.1)):
        self.fetch, self.find, self.decode = fetch, find, decode
        self.steps, self.encode = steps, encode
        self.most_readers, self.gpu = 1, 0.9

    def run(self, choice):
        def per_mb(cost, size):
            return cost[0] / (size / MB) + cost[1]

        fetch = per_mb(self.fetch, choice.read) / min(choice.readers, self.most_readers)
        find = per_mb(self.find, choice.read)
        decode = per_mb(self.decode, choice.read) / min(choice.workers, 1 / self.gpu)
        encode = per_mb(self.encode, choice.write)
        slowest = max(fetch + find, decode + self.steps, encode)
        counted = Counted(
            wall=slowest,
            size=MB,
            chunks=10,
            fetch=fetch,
            find=find,
            read_blocked=slowest - fetch - find,
            decode=decode,
            steps=self.steps,
            process_idle=slowest - decode - self.steps,
            encode=encode,
            save_idle=slowest - encode,
            disk=0,
        )
        return Trial(choice, counted, self.gpu)


def search(machine, limits):
    found = Search(limits)
    choice = limits.start
    for _ in range(20):
        found.add(machine.run(choice))
        choice = found.next()
        if choice is None:
            return found.best
    raise AssertionError("끝나지 않습니다")


def limits(ram=8192 * MB, vram=16384 * MB, **options):
    return Limits(START, ram, vram, **options)


def test_a_slow_start_makes_the_chunks_bigger():
    machine = Machine(decode=(30, 0.1))
    best = search(machine, limits())
    assert best.choice.read > START.read
    assert best.speed > machine.run(START).speed * 1.2


def test_every_stage_is_weighed_together():
    """한 단계를 고치면 다음으로 느린 단계가 드러난다. 끝까지 가야 전체가 빨라진다."""
    machine = Machine(fetch=(1, 0.5), decode=(20, 0.05), steps=0.05, encode=(80, 0.1))
    machine.most_readers = 8
    best = search(machine, limits(can_share_reading=True))
    everything = [machine.run(choice).speed for choice in limits(can_share_reading=True).all()]
    assert best.speed > 0.85 * max(everything)
    assert best.choice.readers > 1


def test_nothing_to_gain_changes_nothing():
    machine = Machine(fetch=(0, 0.1), decode=(0, 0.1), steps=0.5)
    assert search(machine, limits()).choice == START


def test_a_slow_beginning_does_not_make_a_change_look_better():
    """처음 잰 것은 준비하느라 느리다. 뒤에 잰 설정이 그것만 이겨서는 고르지 않는다."""
    machine = Machine(fetch=(0, 0.1), decode=(0, 0.1), steps=0.5)
    runs, run = [], machine.run

    def slow_at_first(choice):
        trial = run(choice)
        if not runs:
            trial.counted.wall *= 1.25
        runs.append(choice)
        return trial

    machine.run = slow_at_first
    assert search(machine, limits()).choice == START
    assert runs.count(START) == 2


def test_more_readers_that_do_not_help_are_not_kept():
    machine = Machine(fetch=(0, 1), decode=(0, 0.1))
    assert search(machine, limits(can_share_reading=True)).choice.readers == 1


def test_resources_are_never_exceeded():
    small = Limits(START, 700 * MB, 1024 * MB)
    allowed = list(small.all())
    assert START in allowed
    for choice in allowed:
        assert choice == START or small.ram_needed(choice) <= 700 * MB
        assert choice.workers * choice.read <= 64 * MB
    machine = Machine(decode=(30, 0.1))
    assert search(machine, small).choice in allowed


def test_a_chosen_chunk_size_is_kept():
    assert {choice.read for choice in limits(fixed_read=True).all()} == {START.read}


def test_rows_waiting_in_ram_leave_no_room_for_bigger_chunks():
    """정렬처럼 행을 모으는 단계의 몫을 읽기가 빼앗지 않는다."""
    free, holding = Ram(4096 * MB, holders=0), Ram(4096 * MB, holders=1)
    assert holding.spare_for_chunks < free.spare_for_chunks


@pytest.mark.parametrize("slow", ["read", "process", "save"])
def test_waiting_is_not_slowness(slow):
    """빨리 끝내고 기다리는 단계는 시간당 양이 적어도 느린 것이 아니다."""
    costs = dict.fromkeys(("read", "process", "save"), 0.002) | {slow: 0.02}
    engine = type("Engine", (), {})()
    engine.reading, engine.vram, engine.workers = Reading(100), None, 1
    engine.decoding = tuning_clock()
    engine.gpu_busy = lambda: None
    saving = tuning_clock()

    def read():
        for i in range(30):
            time.sleep(costs["read"])
            yield i

    def process():
        for i in chunks:
            with engine.decoding:
                time.sleep(costs["process"])
            yield i
            tuner.step(i * 100)

    chunks = Ahead(read())
    results = Ahead(process())
    shown = []
    tuner = tuning.Tuner(
        engine, chunks, results, saving, None, Ram(), 3000, lambda *seen: shown.append(seen)
    )
    with chunks, results:
        for _ in results:
            with saving:
                time.sleep(costs["save"])
    passed = tuner._count() - tuner._first
    assert passed.slowest == slow
    stages = passed.stages
    assert max(stages, key=stages.get) == slow
    for name in set(costs) - {slow}:
        # 속도는 일한 시간으로만 나누므로 기다린 만큼 낮아 보이지 않는다.
        assert stages[name] < stages[slow] / 2 and passed.idle[name] > passed.idle[slow]


def tuning_clock():
    from gpuprep.conveyor import Clock

    return Clock()


@pytest.mark.parametrize("readers", [1, 2, 8])
def test_reading_together_gives_the_same_bytes(tmp_path, monkeypatch, readers):
    monkeypatch.setattr("gpuprep.formats.reading.SMALLEST_PIECE", 10)
    content = random.Random(1).randbytes(10_007)
    path = tmp_path / "a"
    path.write_bytes(content)
    before = set(threading.enumerate())
    for size in (1, 99, 1000, 10_007, 20_000):
        reading = Reading(size)
        reading.readers = readers
        got = io.BytesIO()
        with open(path, "rb", buffering=0) as file:
            while True:
                data = np.empty(size, np.uint8)
                filled = reading.fill(file, data)
                got.write(data[:filled])
                if filled < size:
                    break
        reading.close()
        assert got.getvalue() == content
    assert set(threading.enumerate()) == before


def test_a_file_that_grows_while_reading_leaves_no_hole(tmp_path, monkeypatch):
    """앞 조각을 읽을 때는 없던 내용이 뒤 조각을 읽을 때 생길 수 있다. 캡처 중인 파일이 그렇다."""
    monkeypatch.setattr("gpuprep.formats.reading.SMALLEST_PIECE", 10)
    path = tmp_path / "a"
    path.write_bytes(bytes(range(100)))
    preadv, ended = os.preadv, []

    def early_end(file, buffers, at):
        if at == 25 and not ended:
            ended.append(at)
            return 0
        return preadv(file, buffers, at)

    monkeypatch.setattr(os, "preadv", early_end)
    reading, data = Reading(100), np.zeros(100, np.uint8)
    reading.readers = 4
    with open(path, "rb", buffering=0) as file:
        assert reading.fill(file, data) == 100
    reading.close()
    assert ended and data.tolist() == list(range(100))


class Restless(tuning.Tuner):
    """청크마다 설정을 아무렇게나 바꾼다."""

    rng = random.Random(0)
    applied = 0

    def step(self, position):
        super().step(position)
        now, rng = self._now, self.rng
        choice = Choice(
            read=rng.choice([300, 5_000, 40_000, 1_000_000]),
            readers=rng.choice([1, 2, 8]),
            workers=rng.choice([1, 2, 4]) if self._engine.vram else 1,
            queue=rng.choice([1, 2, 4]),
            write=rng.choice([1, 100_000, 1 << 28]) if now.write else 0,
        )
        self._apply(choice)
        Restless.applied += 1


def make(kind, folder):
    path = folder / f"data.{kind}"
    if kind == "pcap":
        path.write_bytes(random_traffic(3000, seed=1))
    elif kind == "fastq":
        path.write_bytes(random_fastq(2000, seed=1)[0])
    elif kind == "las":
        path.write_bytes(random_las(3000, seed=1)[0])
    else:
        rows = 20_000
        numbers = np.random.default_rng(1).integers(0, 1000, rows)
        table = pa.table({"a": numbers, "b": [f"글{i % 77}" for i in range(rows)]})
        source = folder / "source.parquet"
        pq.write_table(table, source, row_group_size=700)
        if kind == "parquet":
            return gpp.read(source)
        if kind == "many":
            paths = [folder / f"{i}.csv" for i in range(5)]
            for i, one in enumerate(paths):
                part = gpp.read(source).filter(col("a") % 5 == i)
                part.write(one, progress=False, device="cpu")
            return gpp.read(paths)
        gpp.read(source).write(path, progress=False, device="cpu")
    return gpp.read(path)


@pytest.mark.parametrize("kind", ["csv", "jsonl", "parquet", "many", "pcap", "fastq", "las"])
def test_changing_everything_midway_keeps_the_result(kind, tmp_path, monkeypatch, device):
    data = make(kind, tmp_path)
    first = data.columns[0]
    # GPU는 다룬 양을 재 본 뒤에야 나눠 맡긴다.
    monkeypatch.setattr("gpuprep.formats.files.SMALL_ON_GPU", 0)
    monkeypatch.setattr("gpuprep.formats.reading.SMALLEST_PIECE", 100)
    monkeypatch.setattr(Ram, "chunk_size", 30_000)
    works = {
        "rows": data.with_columns(n=col(first)),
        "sort": data.sort(first, descending=True),
        "group": data.group_by(first).agg(rows=gpp.count()),
    }
    want = {name: work.to_arrow(progress=False, device="cpu") for name, work in works.items()}
    monkeypatch.setattr("gpuprep.run.Tuner", Restless)
    early = []
    if device == "gpu":
        from gpuprep.gpu.engine import GpuEngine

        decode = GpuEngine._decode_early

        def counted(self, chunk):
            table = decode(self, chunk)
            early.append(table is not None)
            return table

        monkeypatch.setattr(GpuEngine, "_decode_early", counted)
    before = Restless.applied
    for name, work in works.items():
        out = tmp_path / f"{name}.parquet"
        for _ in range(3):
            work.write(out, progress=False, device=device, overwrite=True)
            assert pq.read_table(out).equals(want[name])
    assert Restless.applied > before + 10
    if device == "gpu" and kind != "many":
        assert any(early)


def test_the_real_tuner_keeps_the_result(tmp_path, monkeypatch, device):
    """재는 시간을 없애 진짜 조절기가 끝까지 찾게 한다."""
    data = make("csv", tmp_path)
    want = data.to_arrow(progress=False, device="cpu")
    monkeypatch.setattr(Ram, "chunk_size", 2_000)
    for name in (
        "WARM_SECONDS",
        "WINDOW_SECONDS",
        "WINDOW_BYTES",
        "WORTH_WINDOWS",
        "SMALLEST_READ",
    ):
        monkeypatch.setattr(tuning, name, 0)
    chosen = []
    apply = tuning.Tuner._apply
    monkeypatch.setattr(
        tuning.Tuner, "_apply", lambda self, choice: chosen.append(choice) or apply(self, choice)
    )
    data.write(tmp_path / "out.parquet", progress=False, device=device)
    assert pq.read_table(tmp_path / "out.parquet").equals(want)
    assert len(set(chosen)) > 1


def test_what_is_shown():
    bar = Progress(100, enabled=False)
    speeds = {"read": 2.44e9, "process": 1.8e9, "save": 9e8}
    bar.speeds(speeds, {"save"}, True)
    assert bar._speeds == ("Optimizing... Read 2.4GB/s | Process 1.8GB/s | Save 900MB/s (waiting)")
    bar.speeds(speeds | {"save": None}, set(), False)
    assert bar._speeds == "Read 2.4GB/s | Process 1.8GB/s | Save -"
