"""모든 형식이 똑같이 지켜야 하는 약속. 약속은 gpuprep/formats/__init__.py에 적혀 있다."""

import os
import random
from datetime import date, datetime
from itertools import permutations

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from capture import random_traffic
from special_files import random_fastq, random_las, random_segy, random_warc, zipped

import gpuprep as gpp
from gpuprep import col
from gpuprep.formats import find_reader, find_writer
from gpuprep.formats.reading import Reading
from gpuprep.unfinished import identity

# 마지막 줄에 줄바꿈이 없는 것도 온전한 줄이고, 빈 줄은 행이 아니다.
TEXTS = {
    ".csv": 'a,b\n\n1,x\n2,"두\n줄"\r\n\r\n3,\n4,"q""q"\r5,끝',
    ".jsonl": '\n{"a": 1, "b": "x"}\n\n \t\n{"a": 2, "b": {"k": [1]}}\r\n{}\n{"a": 5, "b": "끝"}',
}


SPECIAL = {
    ".las": random_las,
    ".sgy": random_segy,
    ".fastq": random_fastq,
    ".warc": random_warc,
}


@pytest.fixture(params=[*TEXTS, ".parquet", ".pcap", *SPECIAL, ".fastq.gz", ".warc.gz"])
def path(request, tmp_path):
    path = tmp_path / f"in{request.param}"
    if request.param in TEXTS:
        path.write_bytes(TEXTS[request.param].encode())
    elif request.param in SPECIAL:
        path.write_bytes(SPECIAL[request.param](30, seed=1)[0])
    elif request.param.endswith(".gz"):
        content, _ = SPECIAL[request.param[:-3]](30, seed=2)
        path.write_bytes(zipped(content, random.Random(0)))
    elif request.param == ".parquet":
        table = pa.table({"a": range(20), "b": [None, "가", ""] * 6 + ["x", "y"]})
        pq.write_table(table, path, row_group_size=7)
    else:
        path.write_bytes(random_traffic(50, seed=1))
    return path


def tables(path, device, chunk_size, cut=lambda pieces: [0, pieces]):
    """청크마다 cut(조각의 수)이 정한 자리에서 나눠 해석한 것을 모두 이은 표."""
    reader = find_reader(path)(path)
    source = reader.open(set(reader.schema.names), device, Reading(chunk_size))
    found = []
    for chunk in source.chunks(lambda position: None):
        edges = cut(chunk.pieces)
        for edge in zip(edges, edges[1:], strict=False):
            rows = source.decode(chunk, *edge)
            if device == "gpu":
                columns = [column.to_arrow() for column in rows.columns.values()]
                rows = pa.record_batch(columns, reader.schema)
            assert rows.schema.equals(reader.schema)
            found.append(rows)
    source.close()
    return pa.Table.from_batches(found).combine_chunks()


def test_pieces_join_to_the_whole(path, device):
    """메모리가 모자라면 청크를 조각으로 나눈다. 어떻게 나눠도 행이 빠지거나 겹치면 안 된다."""
    whole = tables(path, "cpu", 10**8)
    assert whole.num_rows > 2
    rng = np.random.default_rng(0)

    def cut(pieces):
        return sorted({0, pieces, *rng.integers(0, pieces + 1, 5).tolist()}) if pieces else [0, 0]

    for _ in range(20):
        assert tables(path, device, 10**8, cut).equals(whole)
    each = tables(path, device, 10**8, lambda pieces: range(pieces + 1) if pieces else [0, 0])
    assert each.equals(whole)


def test_chunks_join_to_the_whole(path, device):
    whole = tables(path, "cpu", 10**8)
    for chunk_size in (1, 3, 10, 50, 1000):
        assert tables(path, device, chunk_size).equals(whole)


# 파일의 종류마다, 같은 열 다섯 개에 든 값. 글로 적힌 파일은 day와 at이 비어 있다.
DAY, AT = date(2024, 2, 3), datetime(2024, 2, 3, 4, 5, 6)
KINDS = {
    "csv": {"i": 5, "f": 1.5, "s": "글", "day": None, "at": None},
    "jsonl": {"i": 6, "f": 2.5, "s": "말", "day": None, "at": None},
    "parquet": {"i": 7, "f": 0.5, "s": "x", "day": DAY, "at": AT},
    "null.parquet": {"i": 8, "f": 4.5, "s": None, "day": None, "at": None},
}


@pytest.mark.parametrize("kinds", list(permutations(KINDS, 2)), ids="+".join)
def test_every_pair_of_formats(tmp_path, kinds, rows):
    """자료형을 정하는 규칙이 파일의 순서나 형식의 짝에 따라 달라지지 않는다."""
    (tmp_path / "a.csv").write_text("i,f,s,day,at\n5,1.5,글,,\n")
    (tmp_path / "a.jsonl").write_text('{"i": 6, "f": 2.5, "s": "말"}\n')
    table = pa.table(
        {
            "at": pa.array([AT], pa.timestamp("ms")),
            "i": pa.array([7], pa.int16()),
            "f": pa.array([0.5], pa.float32()),
            "s": pa.array(["x"], pa.large_string()),
            "day": [DAY],
        }
    )
    pq.write_table(table, tmp_path / "a.parquet")
    empty = {"i": [8], "f": [4.5], "s": pa.nulls(1), "day": pa.nulls(1), "at": pa.nulls(1)}
    pq.write_table(pa.table(empty), tmp_path / "a.null.parquet")
    data = gpp.read([tmp_path / f"a.{kind}" for kind in kinds]).select(*KINDS["csv"])
    expected = [dict(KINDS[kind]) for kind in kinds]
    if "csv" in kinds and "parquet" not in kinds:
        # 자료형을 아는 파일이 없으면 글자로 읽는다. CSV의 글자 열에서는 빈칸이 빈 글자다.
        expected[kinds.index("csv")] |= {"day": "", "at": ""}
    assert rows(data) == expected


def test_a_value_in_a_column_that_looked_blank(tmp_path, rows):
    """글로는 적힌 방법을 알 수 없는 자료형이면 짐작해 바꾸지 않고 멈춘다."""
    pq.write_table(pa.table({"n": [1], "day": [DAY]}), tmp_path / "a.parquet")
    (tmp_path / "b.csv").write_text("n,day\n" + "1,\n" * 700_000 + "1,2024-01-01\n" + "1,\n" * 9)
    line = '{"n": 1}\n' * 200_000 + '{"n": 1, "day": "2024-01-01"}\n' + '{"n": 1}\n' * 200_000
    (tmp_path / "b.jsonl").write_text(line)
    for name in ("b.csv", "b.jsonl"):
        reader = find_reader(tmp_path / name)(tmp_path / name)
        if name == "b.csv":  # 뒤쪽 몇 군데에서 미리 본 것이면 다른 오류다.
            assert reader.schema.field("day").type == pa.string()
        with pytest.raises(gpp.FileFormatError, match="2024-01-01|한 열로 이을 수 없습니다"):
            rows(gpp.read([tmp_path / "a.parquet", tmp_path / name]))


# ---------------------------------------------------------------- 쓰기


TABLE = pa.table(
    {
        "i": pa.array([1, None, -3], pa.int64()),
        "f": pa.array([1.0, 0.1, None]),
        "s": pa.array(['say "hi",\n', "", "가"]),
        "t": pa.array([0, None, 1], pa.timestamp("us")),
    }
)


@pytest.mark.parametrize("kind", [".csv", ".jsonl", ".parquet"])
def test_writers_can_go_on_after_a_save_point(tmp_path, kind):
    """save_point()에서 꺼졌다가 이어 쓴 파일은 한 번에 쓴 것과 같은 표다."""
    [batch] = TABLE.to_batches()
    empty = batch.slice(0, 0)
    make = find_writer(tmp_path / f"a{kind}")
    whole, pieces = tmp_path / f"whole{kind}", tmp_path / f"pieces{kind}"
    writer = make(whole, batch.schema)
    for one in (batch, empty, batch.slice(1), batch):
        assert writer.write(one) in (True, False)
    writer.close()

    ends = ()
    for one in (batch, empty, batch.slice(1), batch):
        writer = make(pieces, batch.schema, ends)
        writer.write(one)
        ends = list(writer.save_point())
        assert ends[-1] <= pieces.stat().st_size
        # 그 뒤에 쓴 것은 꺼지면 사라진다고 봐야 한다.
        writer.write(batch)
        writer.abort()
        os.truncate(pieces, ends[-1])
    make(pieces, batch.schema, ends).close()
    if kind == ".parquet":
        assert pq.read_table(pieces).equals(pq.read_table(whole))
    else:
        assert pieces.read_bytes() == whole.read_bytes()


@pytest.mark.parametrize(
    "kind, column",
    [
        (".csv", [[1]]),
        (".csv", [b"x"]),
        (".jsonl", [b"x"]),
        (".parquet", pa.array([{}], pa.struct([]))),
    ],
)
def test_unsavable_columns_are_found_before_any_work(tmp_path, monkeypatch, kind, column):
    """다 처리한 뒤에야 저장할 수 없다고 알리면 그동안의 시간을 버린다."""
    schema = pa.table({"x": column}).schema
    with pytest.raises(gpp.FileFormatError, match="저장|담을"):
        find_writer(tmp_path / f"a{kind}").check(schema)
    if kind == ".parquet":  # 이런 열이 든 Parquet은 만들 수 없어서 읽어 볼 수도 없다.
        return
    pq.write_table(pa.table({"x": column}), tmp_path / "in.parquet")
    data = gpp.read(tmp_path / "in.parquet")

    def wake(*_, **__):
        raise AssertionError("저장할 수 없는데 일을 시작했다")

    monkeypatch.setattr("gpuprep.dataset.open_engine", wake)
    with pytest.raises(gpp.FileFormatError):
        data.write(tmp_path / f"out{kind}", progress=False)
    assert not list(tmp_path.glob("out*"))


def test_settings_make_it_a_different_job(tmp_path):
    """자료형이 같아도 결과가 달라지는 설정이면, 하다 만 일을 이어 하지 않는다."""
    (tmp_path / "a.jsonl").write_text('{"v": 1}\n{"v": true}\n')
    (tmp_path / "b.jsonl").write_text('{"v": 1}\n{"v": true}\n')
    (tmp_path / "a.csv").write_text("v\nx\n")
    (tmp_path / "b.csv").write_text("v\nx\n")

    def job(names, **options):
        data = gpp.read([tmp_path / name for name in names], **options)
        return identity(data, tmp_path / "out.jsonl")

    for names in (["a.jsonl"], ["a.jsonl", "b.jsonl"]):
        # 앞의 것은 숫자와 참/거짓으로, 뒤의 것은 글자로 저장한다.
        assert job(names) == job(names)
        assert job(names) != job(names, types={"v": str})
    for names in (["a.csv"], ["a.csv", "b.csv"]):
        assert job(names) != job(names, separator=";")


def test_names_that_cannot_be_used(tmp_path):
    pq.write_table(pa.table([[1], [2]], names=["a", "a"]), tmp_path / "a.parquet")
    with pytest.raises(gpp.FileFormatError, match="같은 이름.*'a'"):
        gpp.read(tmp_path / "a.parquet")
    pq.write_table(pa.table({"a": [1]}).select([]), tmp_path / "b.parquet")
    with pytest.raises(gpp.FileFormatError, match="하나도 없습니다"):
        gpp.read(tmp_path / "b.parquet")


def test_formats_that_cannot_go_together(tmp_path):
    (tmp_path / "a.csv").write_text("path\nx\n")
    (tmp_path / "b.jpg").write_bytes(b"\xff\xd8")
    for names in (["a.csv", "b.jpg"], ["b.jpg", "a.csv"]):
        with pytest.raises(gpp.FileFormatError, match=f"{names[0]}.*{names[1]}.*형식이 달라"):
            gpp.read([tmp_path / name for name in names])


def test_each_format_takes_its_own_options(tmp_path, rows):
    (tmp_path / "a.csv").write_text("a;b\n1;2\n")
    (tmp_path / "b.jsonl").write_text('{"a": 3, "b": 4}\n')
    data = gpp.read([tmp_path / "a.csv", tmp_path / "b.jsonl"], separator=";", types={"b": str})
    assert rows(data) == [{"a": 1, "b": "2"}, {"a": 3, "b": "4"}]
    with pytest.raises(
        gpp.OptionError, match="sheet.*쓸 수 있는 설정: chunk_size, separator, types"
    ):
        gpp.read(tmp_path / "a.csv", sheet=1)
    assert rows(gpp.read(tmp_path.glob("*.jsonl")).filter(col("a") == 3)) == [{"a": 3, "b": 4}]
