"""섞는 방법이 달라도 결과가 같은지와, 자원에 맞는 방법을 고르는지."""

import shutil
import threading
from collections import namedtuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col, shuffling, unfinished
from gpuprep.ram import Ram

ROWS = 5_000


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "in.parquet"
    table = pa.table(
        {
            "id": range(ROWS),
            "text": [None if i % 9 == 0 else f"글{i}" * (i % 40) for i in range(ROWS)],
        }
    )
    pq.write_table(table, path, row_group_size=700)
    return gpp.read(path)


def works(data):
    return [
        data.shuffle(3),
        data.filter(col("id") % 3 > 0).with_columns(x=col("id") * 2).shuffle(1).head(1_000),
        data.shuffle(5).group_by("text").agg(first=col("id").min()),
        data.shuffle(2).shuffle(4),
    ]


@pytest.mark.parametrize("passes", [2, 3, 16])
def test_reading_again_and_again_gives_the_same_rows(data, tmp_path, monkeypatch, device, passes):
    for work in works(data):
        want = work.to_arrow(progress=False, device="cpu")
        with monkeypatch.context() as patch:
            patch.setattr(shuffling, "passes_for", lambda *_: passes)
            out = tmp_path / "out.parquet"
            work.write(out, progress=False, device=device, overwrite=True)
            assert pq.read_table(out).equals(want)
            assert work.to_arrow(progress=False, device=device).equals(want)


def test_nothing_is_stored_when_reading_again(data, monkeypatch):
    monkeypatch.setattr(shuffling, "passes_for", lambda *_: 4)
    monkeypatch.setattr("gpuprep.ram.Scratch._store", None)
    assert data.shuffle(1).to_arrow(progress=False, device="cpu").num_rows == ROWS


def choose(work, monkeypatch, tmp_path, *, room, free=10**12, disk=10**9, seconds=1):
    size = 1_000_000
    monkeypatch.setattr(shuffling, "WORTH_CHOOSING", 0)
    monkeypatch.setattr(shuffling, "UNPACKED_TIMES", 10**9)
    monkeypatch.setattr(shuffling, "_sampled", lambda *_: (size, seconds))
    monkeypatch.setattr(shuffling, "_writing_speed", lambda _: disk)
    usage = namedtuple("usage", "free")
    monkeypatch.setattr(shutil, "disk_usage", lambda _: usage(free))
    monkeypatch.setattr(Ram, "room", room)
    return shuffling.passes_for(work, Ram(), tmp_path)


def test_the_faster_way_is_chosen(data, tmp_path, monkeypatch):
    def chosen(**options):
        return choose(data.shuffle(1), monkeypatch, tmp_path, **options)

    assert chosen(room=10_000_000) == 1  # 다 들어간다.
    assert chosen(room=1_500_000, disk=10**5, seconds=1) == 2  # 디스크가 느리다.
    assert chosen(room=1_500_000, disk=10**9, seconds=1) == 1  # 입력이 느리다.
    assert chosen(room=500_000, disk=10**9, free=1000) == 5  # 적어 둘 자리가 없다.
    assert chosen(room=1_000, free=1000) == 1  # 너무 여러 번이다.


def test_only_cheap_and_repeatable_work_is_repeated(data, tmp_path, monkeypatch):
    options = {"room": 1_500_000, "disk": 10**5}
    assert choose(data.sort("text").shuffle(1), monkeypatch, tmp_path, **options) == 1
    assert choose(data.sort("text"), monkeypatch, tmp_path, **options) == 1
    kept = data.filter(col("id") > 5).shuffle(1)
    assert choose(kept, monkeypatch, tmp_path, **options) == 2


def test_guesses_from_the_first_chunk(data, tmp_path, monkeypatch):
    monkeypatch.setattr(Ram, "chunk_size", 100_000)
    size, seconds = shuffling._sampled(data, Ram(), tmp_path)
    whole = data.to_arrow(progress=False, device="cpu").nbytes
    assert 0.6 * whole < size < 1.6 * whole and seconds > 0
    assert shuffling._writing_speed(tmp_path) > 1


def test_continuing_uses_the_way_it_began(data, tmp_path, monkeypatch):
    """남은 RAM이 달라져 다른 방법을 고를 상황이어도, 남긴 것을 버리지 않는다."""
    work, out = data.shuffle(3), tmp_path / "out.parquet"
    want = work.to_arrow(progress=False, device="cpu")
    monkeypatch.setattr(unfinished, "SECONDS_APART", 0)
    monkeypatch.setattr(Ram, "chunk_size", 20_000)
    monkeypatch.setattr(shuffling, "passes_for", lambda *_: 3)
    from gpuprep.formats.parquet.writer import ParquetWriter

    write, left = ParquetWriter.write, [2]

    def stop(self, batch):
        left[0] -= 1
        if left[0] < 0:
            raise KeyboardInterrupt
        return write(self, batch)

    with monkeypatch.context() as patch:
        patch.setattr(ParquetWriter, "write", stop)
        with pytest.raises(KeyboardInterrupt):
            work.write(out, progress=False, device="cpu")
    asked = []
    monkeypatch.setattr(shuffling, "passes_for", lambda *_: asked.append(1) or 1)
    work.write(out, progress=False, device="cpu")
    assert not asked and pq.read_table(out).equals(want)
    assert not list(tmp_path.glob("*.partial*"))


@pytest.mark.parametrize("size", [7, 1_000, 6_000])
def test_every_epoch_is_a_new_order(data, size):
    got = [batch["id"] for batch in data.select("id").batches(size, shuffle=3, epochs=3)]
    each = -(-ROWS // size)
    assert len(got) == 3 * each
    orders = [np.concatenate(got[i * each : (i + 1) * each]).tolist() for i in range(3)]
    assert all(sorted(order) == list(range(ROWS)) for order in orders)
    assert len(set(map(tuple, orders))) == 3
    first = data.shuffle(3).to_arrow(progress=False)["id"].to_pylist()
    assert orders[0] == first


def test_epochs_without_shuffling_and_with_dropping(data):
    got = list(data.select("id").batches(3_000, epochs=2, drop_last=True))
    assert [batch["id"][0] for batch in got] == [0, 0]
    assert list(data.batches(6_000, epochs=3, drop_last=True)) == []


def test_leaving_midway_cleans_up(data):
    before = set(threading.enumerate())
    batches = data.batches(10, shuffle=0, epochs=1_000_000)
    next(batches)
    next(batches)
    batches.close()
    left = [thread.name for thread in set(threading.enumerate()) - before]
    assert not [name for name in left if not name.startswith("compute")]


def test_errors_in_a_later_epoch_are_raised(data, monkeypatch):
    calls = []
    pieces = type(data)._pieces

    def broken(self, together):
        calls.append(1)
        if len(calls) == 2:
            raise ValueError("두 번째")
        return pieces(self, together)

    monkeypatch.setattr(type(data), "_pieces", broken)
    with pytest.raises(ValueError, match="두 번째"):
        list(data.batches(100, epochs=2))


@pytest.mark.parametrize(
    "wrong", [{"epochs": 0}, {"epochs": 1.5}, {"shuffle": -1}, {"shuffle": "a"}]
)
def test_wrong_settings(data, wrong):
    with pytest.raises(gpp.ExpressionError, match=next(iter(wrong)).replace("shuffle", "seed")):
        data.batches(10, **wrong)
