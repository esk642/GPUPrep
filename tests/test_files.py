"""나뉘어 있는 파일을 하나의 표로 읽기."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from capture import file_header, random_traffic, record

import gpuprep as gpp
from gpuprep import col


@pytest.fixture(autouse=True, params=["작은 파일은 CPU가", "모두 GPU가"])
def small_on_gpu(request, monkeypatch):
    if request.param == "모두 GPU가":
        monkeypatch.setattr("gpuprep.formats.files.SMALL_ON_GPU", 0)


@pytest.fixture
def folder(tmp_path):
    folder = tmp_path / "parts"
    folder.mkdir()
    return folder


def save(folder, **files):
    for name, text in files.items():
        (folder / f"{name}.csv").write_text(text)


@pytest.fixture
def numbers(folder):
    save(folder, part10="a,b\n5,z\n", part2="a,b\n3,x\n4,y\n", part1="a,b\n1,\n2,w\n")
    return folder


EXPECTED = [{"a": a, "b": b} for a, b in zip(range(1, 6), ["", "w", "x", "y", "z"], strict=True)]


@pytest.mark.parametrize("chunk_size", [1, None])
def test_every_way_to_name_the_files(numbers, rows, chunk_size):
    names = [numbers / f"part{i}.csv" for i in (1, 2, 10)]
    (numbers / "_SUCCESS").touch()
    (numbers / ".hidden.csv").write_text("other\n1\n")
    for where in (names, [str(name) for name in names], f"{numbers}/part*.csv", numbers):
        assert rows(gpp.read(where, chunk_size=chunk_size)) == EXPECTED
    assert rows(gpp.read(names[::-1])) == EXPECTED[4:] + EXPECTED[2:4] + EXPECTED[:2]
    assert rows(gpp.read([names[0]])) == EXPECTED[:2]
    assert "외 2개" in repr(gpp.read(names))


def test_a_name_with_brackets_is_a_file_first(folder, rows):
    save(folder, **{"a[1]": "x\n1\n", "a1": "x\n2\n"})
    assert rows(gpp.read(folder / "a[1].csv")) == [{"x": 1}]


def test_steps_see_one_table(numbers, rows):
    data = gpp.read(numbers)
    before = data.with_columns(k=col("a") * 0).with_columns(p=col("a").previous("k"))
    assert [row["p"] for row in rows(before)] == [None, 1, 2, 3, 4]
    assert rows(data.agg(n=gpp.count(), mean=col("a").mean())) == [{"n": 5, "mean": 3.0}]
    assert rows(data.join(data.select("a"), on="a").select("a")) == [{"a": a} for a in range(1, 6)]


def test_csv_types_fit_every_file(folder, rows):
    save(
        folder,
        a="i,f,t,blank,flag\n1,1,5,,true\n",
        b="flag,blank,t,f,i\nx,7,007,2.5,2\n",
    )
    data = gpp.read(folder)
    assert rows(data) == [
        {"i": 1, "f": 1.0, "t": "5", "blank": None, "flag": "true"},
        {"i": 2, "f": 2.5, "t": "007", "blank": 7, "flag": "x"},
    ]
    chosen = gpp.read(folder, types={"t": int})
    assert [row["t"] for row in rows(chosen)] == [5, 7]


def test_leading_zeros_are_still_found_in_a_blank_column(folder, rows):
    # 미리 본 곳에는 값이 없어서 다른 파일을 보고 정수로 정한 열.
    save(
        folder,
        a="x,y\n" + ",abcdefgh\n" * 125_000 + "007,z\n" + ",abcdefgh\n" * 175_000,
        b="x,y\n1,a\n",
    )
    with pytest.raises(gpp.FileFormatError, match="0으로 시작"):
        rows(gpp.read(folder))


@pytest.mark.parametrize("chunk_size", [1, None])
def test_parquet_types_fit_every_file(folder, rows, chunk_size):
    one = pa.table(
        {
            "whole": pa.array([1, 2], pa.int32()),
            "mixed": pa.array([1, None], pa.int64()),
            "single": pa.array([0.1, 0.2], pa.float32()),
            "empty": pa.nulls(2),
        }
    )
    two = pa.table(
        {
            "empty": ["a", None],
            "single": [0.1, 0.2],
            "mixed": [2.5, 3.0],
            "whole": pa.array([3, 2**40], pa.int64()),
        }
    )
    pq.write_table(one, folder / "1.parquet")
    pq.write_table(two, folder / "2.parquet")
    data = gpp.read(folder, chunk_size=chunk_size)
    single = pa.array([0.1, 0.2], pa.float32()).to_pylist()
    assert rows(data) == [
        {"whole": 1, "mixed": 1.0, "single": single[0], "empty": None},
        {"whole": 2, "mixed": None, "single": single[1], "empty": None},
        {"whole": 3, "mixed": 2.5, "single": 0.1, "empty": "a"},
        {"whole": 2**40, "mixed": 3.0, "single": 0.2, "empty": None},
    ]


def test_integers_that_would_change_are_refused(folder, rows):
    pq.write_table(pa.table({"x": [2**53 + 1]}), folder / "1.parquet")
    pq.write_table(pa.table({"x": [0.5]}), folder / "2.parquet")
    with pytest.raises(gpp.FileFormatError, match="9007199254740993"):
        rows(gpp.read(folder))


def test_captures_and_empty_files(folder, rows):
    packets = random_traffic(500)
    (folder / "1.pcap").write_bytes(packets)
    (folder / "2.pcap").write_bytes(file_header())
    (folder / "3.pcap").write_bytes(packets + record(b"x" * 60))
    one = rows(gpp.read(folder / "1.pcap"))
    both = rows(gpp.read(folder, chunk_size=1000))
    assert len(both) == 1001
    assert both[:1000] == one + one


def test_formats_can_be_mixed_when_named(folder, rows):
    save(folder, a="x\n1\n")
    pq.write_table(pa.table({"x": [2]}), folder / "b.parquet")
    assert rows(gpp.read([folder / "a.csv", folder / "b.parquet"])) == [{"x": 1}, {"x": 2}]
    with pytest.raises(gpp.FileFormatError, match="형식이 여러 가지"):
        gpp.read(folder)


def test_errors(folder, numbers, tmp_path):
    for where, message in [
        ([], "목록이 비어"),
        (tmp_path / "none.csv", "파일이 없습니다"),
        (f"{folder}/x*.csv", "맞는 파일이 없습니다"),
        (tmp_path, "바로 아래에"),
    ]:
        with pytest.raises(gpp.MissingFileError, match=message):
            gpp.read(where)
    save(folder, part3="a,c\n1,2\n")
    with pytest.raises(gpp.FileFormatError, match=r"part1.csv에만 있는 열: b. part3.csv에만.*: c"):
        gpp.read(folder)
    pq.write_table(pa.table({"x": ["a"]}), folder / "1.parquet")
    pq.write_table(pa.table({"x": [1]}), folder / "2.parquet")
    with pytest.raises(gpp.FileFormatError, match="1.parquet은.*string, 2.parquet은.*int64"):
        gpp.read(f"{folder}/*.parquet")


def test_result_cannot_be_one_of_the_inputs(numbers):
    data = gpp.read(numbers)
    with pytest.raises(gpp.GPUPrepError, match="읽는 파일들 사이"):
        data.write(numbers / "part1.csv", overwrite=True, progress=False)
    assert (numbers / "part1.csv").read_text() == "a,b\n1,\n2,w\n"


def test_screen_shows_the_whole_size(numbers, tmp_path, capsys):
    gpp.read(numbers).write(tmp_path / "out.csv", device="cpu")
    assert "out.csv: 5 rows saved" in capsys.readouterr().err
