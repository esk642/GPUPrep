"""CSV 입력. 정답은 직접 적은 값이거나, 파일 전체를 한 번에 읽은 pyarrow의 결과다."""

import random
import struct

import numpy as np
import pyarrow as pa
import pyarrow.csv
import pyarrow.parquet as pq
import pytest
from conftest import has_gpu

import gpuprep as gpp
from gpuprep import col

needs_gpu = pytest.mark.skipif(not has_gpu(), reason="쓸 수 있는 NVIDIA GPU나 CuPy가 없음")


@pytest.fixture
def csv(tmp_path):
    def save(text, **options):
        path = tmp_path / "input.csv"
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
        return gpp.read(path, **options)

    return save


@pytest.fixture
def result(tmp_path, device):
    def write_and_load(dataset):
        path = tmp_path / "result.parquet"
        dataset.write(path, progress=False, overwrite=True, device=device)
        return pq.read_table(path)

    return write_and_load


@pytest.fixture
def fallbacks(monkeypatch):
    """GPU가 CPU에 넘긴 덩어리의 수."""
    from gpuprep.formats.csv.gpu import GpuDecoder

    count = []
    read = GpuDecoder._read

    def watch(self, data):
        table = read(self, data)
        if table is None:
            count.append(len(data))
        return table

    monkeypatch.setattr(GpuDecoder, "_read", watch)
    return count


def test_types_and_missing_values(csv, result):
    loaded = result(csv("i,f,b,s\n1,2.5,true,x\n,NA,,\n-3,1e3,False,NA\n"))
    assert loaded.schema.types == [pa.int64(), pa.float64(), pa.bool_(), pa.string()]
    # 글자 열에서는 빈칸과 NA도 그대로 글자다.
    assert loaded.to_pydict() == {
        "i": [1, None, -3],
        "f": [2.5, None, 1000.0],
        "b": [True, None, False],
        "s": ["x", "", "NA"],
    }


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize("last", [True, False])
@pytest.mark.parametrize("chunk_size", [7, None])
def test_quotes_and_line_endings(csv, result, ending, last, chunk_size):
    lines = ["name,n", '"a,b",1', '"say ""hi""",2', "", f'"two{ending}lines",3', '"",4', '한글,"5"']
    text = ending.join(lines) + (ending if last else "")
    assert result(csv(text, chunk_size=chunk_size)).to_pydict() == {
        "name": ["a,b", 'say "hi"', f"two{ending}lines", "", "한글"],
        "n": [1, 2, 3, 4, 5],
    }


def test_quote_in_the_middle_is_a_letter(csv, result):
    text = 'size,n\n5" pipe,1\n"x"y,2\n6" pipe,3\n'
    for chunk_size in (5, None):
        loaded = result(csv(text, chunk_size=chunk_size))
        assert loaded.to_pydict() == {"size": ['5" pipe', "xy", '6" pipe'], "n": [1, 2, 3]}


def test_options(csv, result):
    data = csv(
        "zip\tcount\n01234\t1\n00001\t2\n", separator="\t", types={"zip": str, "count": float}
    )
    assert result(data).to_pydict() == {"zip": ["01234", "00001"], "count": [1.0, 2.0]}


def random_number(rng):
    kind = rng.randrange(8)
    if kind == 0:
        exponent = rng.randrange(1, 2047) << 52
        bits = rng.getrandbits(64) & ~(0x7FF << 52) | exponent
        return repr(struct.unpack("d", struct.pack("Q", bits))[0])
    if kind == 1:
        return repr(rng.gauss(0, 1))
    if kind == 2:
        return f"{rng.uniform(-1e6, 1e6):.3f}"
    if kind == 3:
        return f"{rng.getrandbits(63)}e{rng.randrange(-300, 280)}"
    if kind == 4:
        return str((2**53 + rng.randrange(1000)) * 2 + 1)  # 두 double의 한가운데
    if kind == 5:
        return f"{rng.getrandbits(rng.randrange(1, 50))}.{rng.randrange(100)}"
    if kind == 6:
        return f"  {rng.randrange(100)}.5E+{rng.randrange(20)} "
    return rng.choice(["", "NA", "nan", "-0", "-0.0", "0e5", ".5", "5.", "1e22", "1e23"])


@needs_gpu
def test_numbers_are_read_on_the_gpu_exactly(csv, tmp_path, fallbacks):
    rng = random.Random(4)
    texts = ["abc", "", '"q,""x""\ny"', "한글"]
    lines = [
        f"{random_number(rng)},{rng.randrange(-(2**63), 2**63)},{rng.choice(texts)}\n"
        for _ in range(60_000)
    ]
    data = csv("f,i,s\n" + "".join(lines), chunk_size=1_000_003)
    data.write(tmp_path / "gpu.parquet", progress=False, device="gpu")
    expected = pa.csv.read_csv(
        tmp_path / "input.csv", parse_options=pa.csv.ParseOptions(newlines_in_values=True)
    )
    loaded = pq.read_table(tmp_path / "gpu.parquet")
    assert loaded.equals(expected.cast(loaded.schema))
    # -0.0과 0.0까지 비트로 비교한다.
    bits = [
        t["f"].combine_chunks().fill_null(1.0).to_numpy().view(np.int64) for t in (loaded, expected)
    ]
    assert np.array_equal(*bits)
    assert not fallbacks


@needs_gpu
@pytest.mark.parametrize("value", ["+5", "0.12345678901234567890", "5e-324", "inf", "1e400"])
def test_rare_numbers_are_left_to_the_cpu(csv, tmp_path, fallbacks, value):
    data = csv(f"f\n1.5\n{value}\n", types={"f": float})
    outcomes = []
    for device in ("cpu", "gpu"):
        try:
            data.write(tmp_path / "x.parquet", progress=False, overwrite=True, device=device)
            outcomes.append(pq.read_table(tmp_path / "x.parquet")["f"].to_pylist())
        except gpp.FileFormatError as error:
            outcomes.append(str(error))
    assert outcomes[0] == outcomes[1]
    assert fallbacks


def test_random_text_gives_the_same_answer_everywhere(csv, tmp_path, device):
    """따옴표와 줄바꿈이 아무 데나 있어도 파일 전체를 한 번에 읽은 것과 같다."""
    rng = random.Random(7)
    for _ in range(60):
        body = "".join(rng.choice('ab1,"\n \r') for _ in range(rng.randrange(5, 60)))
        text = "x,y\n" + "".join(f"{rng.choice(['a', '1', body])},b\n" for _ in range(4))
        outcomes = []
        for chunk_size in (11, None):
            try:
                data = csv(text, chunk_size=chunk_size, types={"x": str, "y": str})
                data.write(tmp_path / "x.parquet", progress=False, overwrite=True, device=device)
                outcomes.append(pq.read_table(tmp_path / "x.parquet").to_pydict())
            except gpp.FileFormatError:
                outcomes.append("error")
        try:
            whole = pa.csv.read_csv(
                tmp_path / "input.csv",
                parse_options=pa.csv.ParseOptions(newlines_in_values=True),
                convert_options=pa.csv.ConvertOptions(column_types={"x": "string", "y": "string"}),
            ).to_pydict()
        except pa.ArrowException:
            whole = "error"
        assert outcomes == [whole, whole], repr(text)


def test_escaped_quotes_and_newlines_across_chunks(csv, result):
    """칸 안의 ""를 칸의 끝으로 보면, 그 뒤의 줄바꿈에서 줄을 자른다."""
    cells = ['q"\n"', '"\nz', 'a""\n,b', '\n"\n']
    quoted = [cell.replace('"', '""') for cell in cells]
    text = "s,n\n" + "".join(f'"{cell}",{n}\n' for n, cell in enumerate(quoted * 3))
    for chunk_size in range(1, 60, 3):
        loaded = result(csv(text, chunk_size=chunk_size))
        assert loaded.to_pydict() == {"s": cells * 3, "n": list(range(12))}


def test_pipeline(csv, result):
    rng = np.random.default_rng(0)
    rows = [(k, p) for k, p in zip(rng.integers(0, 5, 2000), rng.normal(size=2000), strict=True)]
    text = "shop,price,memo\n" + "".join(
        f"s{k},{p!r},x\n" for k, p in ((k, float(p)) for k, p in rows)
    )
    data = csv(text, chunk_size=5000).filter(col("price") > 0)
    grouped = result(data.group_by("shop").agg(n=gpp.count(), top=col("price").max())).to_pylist()
    for row in grouped:
        prices = [p for k, p in rows if f"s{k}" == row["shop"] and p > 0]
        assert (row["n"], row["top"]) == (len(prices), max(prices))
    assert len(grouped) == 5


def hidden(value):
    """열을 열 때 보지 않는 곳에 다른 값이 하나 있는 파일."""
    return "n\n" + "1\n" * 750_000 + f"{value}\n" + "1\n" * 3_250_000


def test_late_values_decide_the_type_too(csv):
    kind = {}
    for value in ("1.5", "abc", "00123", "1"):
        kind[value] = csv("n,m\n" + "1,1\n" * 1_500_000 + f"{value},1\n")._schema.types
    assert kind == {
        "1.5": [pa.float64(), pa.int64()],
        "abc": [pa.string(), pa.int64()],
        "00123": [pa.string(), pa.int64()],
        "1": [pa.int64(), pa.int64()],
    }


def test_numbers_that_would_change_stay_text(csv, result):
    text = 'zip,id,n,f\n00123,12345678901234567890,0,0.5\n"04567",1,-10,007\n,,,\n'
    loaded = result(csv(text))
    assert loaded.to_pydict() == {
        "zip": ["00123", "04567", ""],
        "id": ["12345678901234567890", "1", ""],
        "n": [0, -10, None],
        "f": [0.5, 7.0, None],
    }
    assert result(csv(text, types={"zip": int}).select("zip"))["zip"].to_pylist() == [
        123,
        4567,
        None,
    ]


def test_leading_zeros_are_found_only_in_the_right_column():
    from gpuprep.formats.csv.reader import _find_leading_zero, _may_have_leading_zero

    def find(text, *guessed):
        data = np.frombuffer(text.encode(), np.uint8)
        column, begin, stop = _find_leading_zero(data, ord(","), np.array(guessed), 0, len(data))
        if column >= 0:
            assert _may_have_leading_zero(data, ord(","), 0, len(data))
        return (column, text[begin:stop]) if column >= 0 else None

    assert find("01,1\n1,1\n", True, True) == (0, "01")
    assert find("01,1\n1,1\n", False, True) is None
    assert find('"a,01\n02",1\n1, 05 \r\n', False, True) == (1, "05")
    assert find('1,1\r1,"007"', True, True) == (1, "007")
    assert find("0,0.5\n0,00.5\n-01,01:20\n", True, True) is None


def test_tsv_is_split_by_tabs(tmp_path):
    path = tmp_path / "a.tsv"
    path.write_text("a\tb\n1,5\t2\n")
    assert gpp.read(path).columns == ["a", "b"]
    path.write_text("a;b\n1;2\n")
    assert gpp.read(path, separator=";").columns == ["a", "b"]


def test_errors_are_explained_the_same_way(csv, result, device):
    for value, message in (
        ("abc", r"'abc'.*types=\{'n': str\}"),
        ("1.5", r"'1.5'.*types=\{'n': float\}"),
        ("9" * 20, r"'9+'.*types=\{'n': str\}"),
        ("00123", r"'00123'.*types=\{'n': str\}.*types=\{'n': int\}"),
    ):
        with pytest.raises(gpp.FileFormatError, match=f"'n' 열은 정수인데.*{message}"):
            result(csv(hidden(value)))
    with pytest.raises(gpp.FileFormatError, match="2칸이어야 하는데 1칸입니다"):
        result(csv("a,b\n" + "1,2\n" * 300_000 + "3\n"))


@pytest.mark.parametrize(
    "text, options, error, message",
    [
        ("a,a\n1,2\n", {}, gpp.FileFormatError, "같은 이름"),
        ("", {}, gpp.FileFormatError, "내용이 없습니다"),
        ("a\n" + "가\n", {"encode": "cp949"}, gpp.FileFormatError, "UTF-8"),
        ("a\n1\n", {"types": {"b": int}}, gpp.UnknownColumnError, "b"),
        ("a\n1\n", {"types": {"a": list}}, ValueError, "types"),
        ("a\n1\n", {"separator": "||"}, ValueError, "separator"),
        ("a\n1\n", {"sheet": 1}, gpp.OptionError, "sheet"),
    ],
)
def test_bad_files_and_options(csv, text, options, error, message):
    text = text.encode(options.pop("encode", "utf-8"))
    with pytest.raises(error, match=message):
        csv(text, **options)


@pytest.mark.parametrize("text", ["a,b\n", "a,b", "a,b\n\n\n"])
def test_only_a_header(csv, result, text):
    loaded = result(csv(text))
    assert loaded.column_names == ["a", "b"] and loaded.num_rows == 0


@pytest.mark.parametrize("chunk_size", [None, 1_000_000])
def test_values_longer_than_arrow_reads_at_once(csv, result, chunk_size):
    """Arrow는 1MB씩 나눠 읽어서, 그보다 훨씬 긴 줄은 따로 다뤄야 한다."""
    values = ["짧음", "가" * 1_000_000, "끝", "z" * 20_000_000, ""]
    text = "a,b\n" + "".join(f"{i},{value}\n" for i, value in enumerate(values))
    loaded = result(csv(text, chunk_size=chunk_size))
    assert loaded["b"].to_pylist() == values
    assert loaded["a"].to_pylist() == list(range(5))


@pytest.mark.parametrize("chunk_size", [1, 12, None])
def test_byte_order_mark_inside_is_a_letter(csv, result, chunk_size):
    mark = "\ufeff"
    text = f"{mark}a,b\n{mark}x,1\ny,2\n{mark},3\n{mark}{mark}z,4\n"
    loaded = result(csv(text, chunk_size=chunk_size))
    assert loaded.column_names == ["a", "b"]
    assert loaded["a"].to_pylist() == [f"{mark}x", "y", mark, f"{mark}{mark}z"]


@pytest.mark.parametrize("chunk_size", [1, None])
def test_spaces_beside_true_and_false(csv, result, chunk_size):
    options = {"types": {"a": bool}, "chunk_size": chunk_size}
    loaded = result(csv('a,b\n true,1\nFALSE\t,2\nNA,3\n,4\n" 1 ",5\n', **options))
    assert loaded["a"].to_pylist() == [True, False, None, None, True]
    assert loaded["b"].to_pylist() == [1, 2, 3, 4, 5]
    # 빈칸이 붙은 멀쩡한 값이 아니라 정말 잘못된 값을 알려준다.
    with pytest.raises(gpp.FileFormatError, match=r"'a' 열은 참/거짓인데.*' yes'"):
        result(csv("a,b\n true,1\n yes,2\n", **options))
    with pytest.raises(gpp.FileFormatError, match="'a' 열은 참/거짓인데"):
        result(csv(b"a,b\n true,1\n\xff,2\n", **options))


@needs_gpu
def test_screen_says_when_the_cpu_helped(csv, tmp_path, capsys):
    """따옴표가 칸 중간에 있으면 CPU가 읽는다. 붙일 표만 그래도 알려준다."""
    clean = csv("k,b\n1,x\n2,y\n")
    path = tmp_path / "inch.csv"
    path.write_text('k,c\n1,5" pipe\n')
    inch = gpp.read(path)
    for dataset, device in (
        (clean, "GPU"),
        (inch, "GPU + CPU"),
        (clean.join(inch, on="k"), "GPU + CPU"),
    ):
        dataset.write(tmp_path / "out.parquet", device="gpu", overwrite=True)
        assert capsys.readouterr().err.strip().endswith(f"{device})")


def test_wrong_files_explain_the_fix(tmp_path):
    path = tmp_path / "a.csv"
    for content, message in (
        (b"", "내용이 없습니다. 첫 줄에 열 이름"),
        ("a,b\n1,2\n".encode("utf-16"), "iconv -f UTF-16"),
        (b"a;b,c\n1;2\n", "2칸이어야 하는데 1칸입니다.*separator"),
    ):
        path.write_bytes(content)
        with pytest.raises(gpp.FileFormatError, match=message):
            gpp.read(path).to_arrow(device="cpu", progress=False)
