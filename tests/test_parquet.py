"""Parquet 입력. 정답은 pyarrow로 직접 읽은 표다."""

import os
from contextlib import nullcontext
from datetime import date, datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from conftest import has_gpu

import gpuprep as gpp
from gpuprep import col
from gpuprep.formats.reading import Reading


def table(rows=5000, seed=0):
    random = np.random.default_rng(seed)

    def column(values, kind):
        return pa.array(values, kind, mask=random.random(rows) < 0.1)

    numbers = {
        str(kind): column(random.integers(0, 100, rows), kind)
        for kind in (pa.int8(), pa.int16(), pa.int32(), pa.int64(), pa.uint8(), pa.uint32())
    }
    seconds = random.integers(0, 10**9, rows)
    return pa.table(
        numbers
        | {
            "f32": column(random.normal(size=rows).astype(np.float32), pa.float32()),
            "f64": column(random.normal(size=rows), pa.float64()),
            "ok": column(random.random(rows) < 0.5, pa.bool_()),
            "name": column(random.choice(["a", "나", "", "ccc"], rows).astype(object), pa.string()),
            "raw": column(random.choice([b"\xff\x00", b""], rows).astype(object), pa.binary()),
            "day": column((seconds % 20000).astype(np.int32), pa.date32()),
            "utc_us": column(seconds * 1_000_001, pa.timestamp("us", "UTC")),
            "utc_ns": column(seconds * 1_000_000_001, pa.timestamp("ns", "UTC")),
            "naive_ms": column(seconds, pa.timestamp("ms")),
            "seoul": column(seconds, pa.timestamp("us", "Asia/Seoul")),
        }
    )


@pytest.fixture
def parquet(tmp_path):
    def save(data, *, chunk_size=None, **options):
        path = tmp_path / "input.parquet"
        pq.write_table(data, path, **options)
        return gpp.read(path, chunk_size=chunk_size)

    return save


@pytest.fixture
def result(tmp_path, device):
    def write_and_load(dataset):
        path = tmp_path / "result.parquet"
        dataset.write(path, progress=False, overwrite=True, device=device)
        return pq.read_table(path)

    return write_and_load


@pytest.mark.parametrize("chunk_size", [1, 20_000, None])
def test_every_type_survives(parquet, result, chunk_size):
    rows = 40 if chunk_size == 1 else 5000
    original = table(rows)
    data = parquet(original, chunk_size=chunk_size, row_group_size=700)
    assert result(data).equals(original)
    utc = data.select("utc_us", "utc_ns", "int32", "f32", "day", "raw")
    assert result(utc).equals(original.select(utc.columns))


def test_filter_and_group(parquet, result):
    original = table()
    data = parquet(original, chunk_size=50_000, row_group_size=900)
    kept = result(data.filter((col("int32") > 50) & (col("f32") < 0.5)).select("name", "int32"))
    f32 = pc.cast(original["f32"], pa.float64())
    keep = pc.and_kleene(pc.greater(original["int32"], 50), pc.less(f32, 0.5))
    assert kept.equals(original.select(["name", "int32"]).filter(keep))

    grouped = result(
        data.group_by("name", "day").agg(
            n=gpp.count(), total=col("uint8").sum(), low=col("int16").min(), f=col("f32").max()
        )
    ).sort_by([("name", "ascending"), ("day", "ascending")])
    expected = original.group_by(["name", "day"]).aggregate(
        [([], "count_all"), ("uint8", "sum"), ("int16", "min"), ("f32", "max")]
    )
    expected = expected.sort_by([("name", "ascending"), ("day", "ascending")])
    assert [c.combine_chunks() for c in grouped.columns] == [
        c.combine_chunks() for c in expected.columns
    ]


def test_float32_mean_is_the_same_everywhere(parquet, tmp_path):
    data = parquet(table(), row_group_size=333)
    answers = set()
    for device in ("cpu", "auto"):
        for chunk_size in (3_000, None):
            data = gpp.read(tmp_path / "input.parquet", chunk_size=chunk_size)
            data.group_by("ok").agg(m=col("f32").mean(), s=(col("f32") * 3).sum()).write(
                tmp_path / "mean.parquet", progress=False, overwrite=True, device=device
            )
            answers.add(str(pq.read_table(tmp_path / "mean.parquet").to_pylist()))
    assert len(answers) == 1


def test_times(parquet, result):
    original = table(300)
    data = parquet(original)
    noon = datetime(1970, 1, 6, 12)
    day = date(1980, 1, 1)
    assert (
        result(data.filter(col("naive_ms") > noon)).num_rows
        == pc.sum(pc.greater(original["naive_ms"], pa.scalar(noon))).as_py()
    )
    assert (
        result(data.filter(col("day") < day)).num_rows
        == pc.sum(pc.less(original["day"], pa.scalar(day))).as_py()
    )
    start = datetime(1970, 1, 1, tzinfo=timezone.utc)
    seconds = result(data.select(s=col("utc_us") - start))["s"].to_pylist()
    ticks = original["utc_us"].cast(pa.int64()).to_pylist()
    assert seconds == [None if t is None else t / 1e6 for t in ticks]
    with pytest.raises(gpp.ExpressionError, match="시간대"):
        data.filter(col("naive_ms") > start)


# GPU에서 다루지 못하는 자료형
TAGS = pa.array([[("a", 1)], [], [("b", 2), ("c", 3)]], pa.map_(pa.string(), pa.int64()))


def test_nested_columns_can_be_carried_or_ignored(parquet, result, device):
    original = pa.table({"id": [1, 2, 3], "tags": TAGS, "at": [{"x": 1}] * 3})
    data = parquet(original)
    # GPU를 쓰라고 했는데 CPU로 처리하면 알린다.
    with pytest.warns(UserWarning, match="tags") if device == "gpu" else nullcontext():
        assert result(data.filter(col("id") > 1)).equals(original.slice(1))
    assert result(data.filter(col("id") > 1).select("id")).to_pydict() == {"id": [2, 3]}


def test_unsupported_columns_do_not_wake_the_gpu(parquet, tmp_path, monkeypatch):
    data = parquet(pa.table({"id": [1, 2], "tags": TAGS[:2]}))

    def wake(wanted):
        raise AssertionError("GPU를 켰다")

    monkeypatch.setattr("gpuprep.engine.choose_device", wake)
    monkeypatch.setattr("gpuprep.engine.USAGE.is_worth", lambda size: True)
    # 다른 프로그램이 RAM을 많이 쓰고 있으면 GPU를 고르지 않는다.
    monkeypatch.setattr("gpuprep.ram.Ram.is_enough_for", lambda self, device: True)
    with pytest.warns(UserWarning, match="tags") as warned:
        data.write(tmp_path / "gpu.parquet", device="gpu", progress=False)
    assert warned[0].filename == __file__
    data.write(tmp_path / "auto.parquet", progress=False)
    with pytest.raises(AssertionError, match="켰다"):
        data.select("id").write(tmp_path / "id.parquet", progress=False)


def test_dictionary_and_large_types_become_plain(parquet, result):
    original = pa.table(
        {
            "kind": pa.array(["x", None, "x"]).dictionary_encode(),
            "text": pa.array(["a", "b", None], pa.large_string()),
        }
    )
    loaded = result(parquet(original))
    assert loaded.schema.types == [pa.string(), pa.string()]
    assert loaded.to_pydict() == {"kind": ["x", None, "x"], "text": ["a", "b", None]}


def test_no_rows(parquet, result):
    original = table(10).slice(0, 0)
    assert result(parquet(original)).equals(original)


def test_broken_file(tmp_path):
    (tmp_path / "broken.parquet").write_bytes(b"PAR1 not really")
    with pytest.raises(gpp.FileFormatError, match="Parquet"):
        gpp.read(tmp_path / "broken.parquet")


def test_format_is_found_without_extension(tmp_path):
    pq.write_table(pa.table({"a": [1]}), tmp_path / "data.bin")
    assert gpp.read(tmp_path / "data.bin").columns == ["a"]
    (tmp_path / "notes.txt").write_text("hello")
    with pytest.raises(gpp.FileFormatError, match=r"\.csv"):
        gpp.read(tmp_path / "notes.txt")


def test_reading_keeps_only_a_part_in_ram(parquet):
    numbers = np.random.default_rng(0).integers(0, 2**62, 4_000_000)
    data = parquet(pa.table({"a": numbers}), row_group_size=100_000)
    source = data._reader.open({"a"}, "cpu", Reading(1024 * 1024))
    before = pa.total_allocated_bytes()
    most = 0
    for chunk in source.chunks(lambda _: None):
        del chunk
        most = max(most, pa.total_allocated_bytes() - before)
    assert most < numbers.nbytes / 4


@pytest.mark.skipif(not has_gpu(), reason="GPU 없음")
def test_big_cells_are_read_by_cpu(tmp_path):
    from gpuprep.formats.parquet import reader
    from gpuprep.gpu.reading import Uploaded

    cells = [bytes([i]) * (reader.BIG_CELL * 2 + i) if i % 5 else None for i in range(40)]
    path = tmp_path / "big.parquet"
    table = pa.table({"id": range(40), "content": pa.array(cells, pa.binary())})
    pq.write_table(table, path, row_group_size=15, use_dictionary=False)
    opened = reader.ParquetReader(path)
    assert type(opened.open({"id"}, "gpu", Reading(1 << 20))) is reader.GpuSource
    assert type(opened.open({"id", "content"}, "gpu", Reading(1 << 20))) is Uploaded
    data = gpp.read(path, chunk_size=200_000).filter(col("id") > 3)
    data.write(tmp_path / "out.parquet", device="gpu", progress=False)
    assert pq.read_table(tmp_path / "out.parquet").equals(table.slice(4))


@pytest.mark.skipif(not has_gpu(), reason="GPU 없음")
def test_long_cells_are_written_without_a_dictionary(tmp_path):
    """긴 글을 서로 견주느라 저장이 몇 배 느려진 적이 있다. 짧은 열은 전처럼 한 번만 적는다."""
    from gpuprep.formats.parquet.gpu_writer import LONG_CELL

    long = [str(i % 3) * 2 * LONG_CELL if i % 7 else None for i in range(2000)]
    table = pa.table(
        {
            "kind": [f"kind{i % 3}" for i in range(2000)],
            "text": long,
            "content": pa.array(long).cast(pa.binary()),
            "talk": [[{"role": "a", "content": text}] for text in long],
        }
    )
    pq.write_table(table, tmp_path / "a.parquet")
    out = tmp_path / "out.parquet"
    gpp.read(tmp_path / "a.parquet").write(out, device="gpu", progress=False)
    assert pq.read_table(out).equals(table)
    if os.environ.get("PRETEND_GPU"):
        return  # 저장을 pyarrow로 흉내 내서, 어떻게 적었는지는 볼 것이 없다.
    group = pq.ParquetFile(out).metadata.row_group(0)
    columns = [group.column(i) for i in range(group.num_columns)]
    plain = {c.path_in_schema for c in columns if not any("DICT" in e for e in c.encodings)}
    assert plain == {"text", "content", "talk.list.element.content"}
