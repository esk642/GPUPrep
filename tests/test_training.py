"""결과를 파일이 아니라 메모리로 받기: batches(), to_arrow(), show()."""

import datetime
import threading

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col
from gpuprep.formats.parquet.reader import CpuSource


@pytest.fixture
def table():
    rows = 1_003
    return pa.table(
        {
            "id": pa.array(range(rows), pa.int32()),
            "x": pa.array([None if i % 10 == 0 else i / 4 for i in range(rows)]),
            "flag": [i % 2 == 0 for i in range(rows)],
            "text": [None if i % 7 == 0 else f"글{i}" for i in range(rows)],
            "tokens": pa.array([list(range(i % 5)) for i in range(rows)], pa.list_(pa.int16())),
            "at": pa.array([datetime.datetime(2024, 1, 1)] * (rows - 1) + [None]),
        }
    )


@pytest.fixture
def data(table, tmp_path):
    path = tmp_path / "train.parquet"
    pq.write_table(table, path, row_group_size=300)
    return gpp.read(path)


@pytest.mark.parametrize("size", [1, 299, 300, 301, 1_003, 5_000])
def test_batches_hold_every_row_in_order(data, size):
    got = list(data.select("id", "x").batches(size))
    assert [len(batch["id"]) for batch in got[:-1]] == [size] * (len(got) - 1)
    ids = np.concatenate([batch["id"] for batch in got])
    assert ids.dtype == np.int32 and ids.tolist() == list(range(1_003))
    x = np.concatenate([batch["x"] for batch in got])
    assert np.isnan(x[::10]).all() and x[1] == 0.25
    dropped = list(data.batches(size, drop_last=True))
    assert len(dropped) == 1_003 // size
    assert all(batch["id"].flags.writeable for batch in got)


def test_batches_of_other_kinds(data):
    [batch] = data.batches(2_000)
    assert batch["flag"].dtype == bool
    assert batch["text"][:2].tolist() == [None, "글1"]
    assert batch["tokens"][4].dtype == np.int16 and batch["tokens"][4].tolist() == [0, 1, 2, 3]
    assert batch["at"].dtype.kind == "M" and np.isnat(batch["at"][-1])


def test_batches_of_arrays(tmp_path):
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"a": [1.0, 2.0, 3.0], "b": [4.0, 5.0, 6.0]}), path)
    out = tmp_path / "features.parquet"
    gpp.read(path).select(f=gpp.array(col("a"), col("b")).pad(2)).write(out, progress=False)
    first, second = gpp.read(out).batches(2)
    assert first["f"].tolist() == [[1, 4], [2, 5]] and second["f"].shape == (1, 2)


def test_missing_whole_numbers_are_not_made_up(tmp_path):
    path = tmp_path / "a.parquet"
    pq.write_table(pa.table({"n": [1, None]}), path)
    with pytest.raises(gpp.ExpressionError, match="fill_null"):
        list(gpp.read(path).batches(2))
    [batch] = gpp.read(path).with_columns(n=col("n").fill_null(0)).batches(2)
    assert batch["n"].tolist() == [1, 0]


@pytest.mark.parametrize("size", [0, -1, 1.5, "2", True])
def test_wrong_size(data, size):
    with pytest.raises(gpp.ExpressionError, match="size"):
        data.batches(size)


def test_stopping_early_leaves_no_threads(data):
    before = set(threading.enumerate())
    batches = data.batches(10)
    next(batches)
    batches.close()
    # 계산을 나눠 맡는 스레드는 다음에 또 쓰려고 남겨 둔다.
    left = [t.name for t in set(threading.enumerate()) - before]
    assert not [name for name in left if not name.startswith("compute")]


def test_to_arrow_is_what_write_saves(data, tmp_path, device):
    work = data.filter(col("id") > 5).with_columns(y=col("x") * 2).sort("y", descending=True)
    work.write(tmp_path / "out.parquet", progress=False, device=device)
    got = work.to_arrow(progress=False, device=device)
    assert got.equals(pq.read_table(tmp_path / "out.parquet"))


def test_to_arrow_without_rows(data):
    got = data.filter(col("id") < 0).to_arrow(progress=False)
    assert got.num_rows == 0 and got.column_names == data.columns


@pytest.mark.parametrize("rows", [0, 1, 299, 300, 301, 5_000])
def test_head(data, rows, table, device):
    got = data.head(rows).to_arrow(progress=False, device=device)
    assert got.to_pylist() == table.slice(0, rows).to_pylist()


def test_head_stops_reading(table, tmp_path, monkeypatch):
    read = []
    chunks = CpuSource.chunks

    def counted(self, *args, **kwargs):
        for chunk in chunks(self, *args, **kwargs):
            read.append(1)
            yield chunk

    monkeypatch.setattr(CpuSource, "chunks", counted)
    path = tmp_path / "many.parquet"
    pq.write_table(table, path, row_group_size=10)
    gpp.read(path, chunk_size=1).head(3).to_arrow(progress=False, device="cpu")
    # 앞질러 읽어 둔 몇 개는 어쩔 수 없다.
    assert len(read) < 20


def test_show(data, capsys):
    data.select("id", "text", "x").with_columns(long=gpp.when(True, "가" * 100, "")).show(3)
    out = capsys.readouterr().out.splitlines()
    assert out[0].split() == ["id", "text", "x", "long"]
    assert len(out) == 5
    assert "(빈 값)" in out[2] and "글1" in out[3] and "0.25" in out[3]
    assert "가..." in out[3] and "가" * 20 not in out[3]
    data.filter(col("id") < 0).show()
    assert "행이 없습니다" in capsys.readouterr().out
