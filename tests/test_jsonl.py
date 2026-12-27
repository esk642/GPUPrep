"""JSONL 입력. 문법과 값의 기준은 파이썬의 json이다."""

import json
import random

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import has_gpu

import gpuprep as gpp
from gpuprep import col, count

needs_gpu = pytest.mark.skipif(not has_gpu(), reason="쓸 수 있는 NVIDIA GPU나 CuPy가 없음")


@pytest.fixture
def jsonl(tmp_path):
    def save(text, name="input.jsonl", **options):
        path = tmp_path / name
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


def test_types_and_missing_values(jsonl, result):
    loaded = result(
        jsonl(
            '{"i": 1, "f": 1, "b": true, "s": "00123"}\n'
            '{"f": 2.5, "s": null, "b": null}\n'
            "{}\n"
            '{"s": "", "i": -9223372036854775808, "f": NaN, "b": false}'
        )
    )
    assert loaded.schema.names == ["i", "f", "b", "s"]
    assert loaded.schema.types == [pa.int64(), pa.float64(), pa.bool_(), pa.string()]
    columns = loaded.to_pydict()
    assert columns["i"] == [1, None, None, -(2**63)]
    assert columns["f"][:3] == [1.0, 2.5, None] and columns["f"][3] != columns["f"][3]
    assert columns["b"] == [True, None, None, False]
    assert columns["s"] == ["00123", None, None, ""]


@pytest.mark.parametrize("chunk_size", [30, None])
def test_letters(jsonl, result, chunk_size):
    texts = ['say "hi"', "두\n줄", "\\n", "🙂 이모지", "\x00\x1f\x7f", "a/b", "\u2028", ""]
    lines = [json.dumps({"글": text, "n": i}) for i, text in enumerate(texts)]
    lines += [json.dumps({"글": text, "n": 0}, ensure_ascii=False) for text in texts]
    lines += ['{"\\uae00": "\\/\\ud83d\\ude42\\u00e9"}', '{"글": "잘린 \\ud83d 이모지"}']
    loaded = result(jsonl("\r\n".join(lines) + "\n", chunk_size=chunk_size))
    assert loaded["글"].to_pylist() == texts * 2 + ["/🙂é", "잘린 \ufffd 이모지"]


def test_values_that_do_not_fit_a_column_stay_as_written(jsonl, result):
    lines = [
        '{"messages": [{"role": "user", "content": "a\\nb"}, {}], "id": 1, '
        '"n": 12345678901234567890}',
        '{"messages": { "x" : [1, 2.50] }, "id": "1", "n": 1}',
        '{"messages": null, "id": true, "n": 2}',
    ]
    loaded = result(jsonl("\n".join(lines))).to_pydict()
    assert loaded == {
        "messages": ['[{"role": "user", "content": "a\\nb"}, {}]', '{ "x" : [1, 2.50] }', None],
        "id": ["1", "1", "true"],
        "n": ["12345678901234567890", "1", "2"],
    }


def test_the_last_of_repeated_keys_wins(jsonl, result):
    data = jsonl('{"a": 1, "a": 2}\n{"a": 1, "a": null}\n')
    assert result(data)["a"].to_pylist() == [2, None]


def test_blank_lines_and_bom(jsonl, result):
    data = jsonl(b'\xef\xbb\xbf{"a": 1}\n\n  \r\n {"a" : 2} \r\n\n')
    assert result(data)["a"].to_pylist() == [1, 2]


@pytest.mark.parametrize("name", ["a.jsonl", "a.ndjson", "a.json"])
def test_extensions(jsonl, name):
    assert jsonl('{"a": 1}\n', name).columns == ["a"]


LATE = '{"a": 1}\n' * 300_000 + '{"a": 2, "late": "x"}\n' + '{"a": 1}\n' * 300_000


def test_keys_that_appear_late(jsonl, result):
    data = jsonl(LATE)
    assert data.columns == ["a"]
    with pytest.raises(gpp.FileFormatError, match="'late': str"):
        result(data)
    # 적은 열만 읽을 때는 다른 열이 있어도 된다.
    chosen = jsonl(LATE, types={"late": str})
    assert result(chosen.select("a").agg(a=col("a").sum()))["a"].to_pylist() == [600_002]
    assert result(chosen.filter(~col("late").is_null())).to_pylist() == [{"a": 2, "late": "x"}]


def test_types_are_seen_beyond_the_first_part(jsonl):
    assert jsonl('{"a": 1}\n' * 300_000 + '{"a": 1.5}\n').columns == ["a"]
    data = jsonl('{"a": 1}\n' * 300_000 + '{"a": 1.5, "b": 1}\n{"a": 1}\n')
    assert data.columns == ["a", "b"]


@pytest.mark.parametrize(
    "line, options, message",
    [
        ('{"a": 1.5}', {}, "'a': float"),
        ('{"a": "x"}', {}, "'a': str"),
        ('{"a": 9223372036854775808}', {}, "'a': str"),
        ('{"a": "1"}', {"types": {"a": float}}, "소수인데"),
        ('{"a": 1}', {"types": {"a": bool}}, "참/거짓인데"),
        ('{"a": 1,}', {}, "바이트 위치에서 시작하는 줄"),
        ('{"a": 1', {}, "바이트 위치에서 시작하는 줄"),
        ('{"a": 01}', {}, "읽을 수 없습니다"),
        ("[1, 2]", {}, "한 줄에"),
        ('{"a": ' + "[" * 2000 + "]" * 2000 + "}", {}, "깊습니다"),
        ('{"b": "\\u00e9"}', {}, "'b': str"),
    ],
)
def test_bad_lines(jsonl, tmp_path, line, options, message):
    """첫 표본을 지난 곳의 잘못된 줄. CPU와 GPU가 같은 말로 알린다."""
    good = '{"a": null}\n' if options else '{"a": 1}\n'
    # 자료형을 정할 때 뒤쪽에서 미리 보는 자리들의 사이다.
    data = jsonl(good * 230_000 + line + "\n" + good * 170_000, **options)
    said = []
    for device in ["cpu", "gpu"] if has_gpu() else ["cpu"]:
        with pytest.raises(gpp.FileFormatError, match=message) as error:
            data.write(tmp_path / "x.parquet", progress=False, device=device)
        said.append(str(error.value))
        assert not list(tmp_path.glob("x.parquet*"))
    assert len(set(said)) == 1


def test_position_of_a_bad_line_does_not_depend_on_chunks(jsonl, tmp_path, device):
    text = '{"a": 1}\n' * 200_000 + "{oops}\n" + '{"a": 1}\n' * 200_000
    for chunk_size in (None, 300_000):
        with pytest.raises(gpp.FileFormatError, match=f"{9 * 200_000:,}바이트"):
            data = jsonl(text, chunk_size=chunk_size)
            data.write(tmp_path / "x.parquet", progress=False, device=device)


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "데이터가 없어"),
        ("{}\n", "데이터가 없어"),
        ('[\n  {"a": 1},\n  {"a": 2}\n]\n', r"jq -c '.\[\]'"),
        ('{\n  "a": 1\n}\n', "jq -c ."),
        ('{"a": 1} {"a": 2}\n', "한 줄에"),
    ],
)
def test_not_json_lines(jsonl, text, message):
    with pytest.raises(gpp.FileFormatError, match=message):
        jsonl(text)


def test_not_utf8(jsonl, tmp_path, device):
    data = jsonl('{"a": "한글", "b": 1}\n'.encode("cp949"))
    with pytest.raises(gpp.FileFormatError, match="iconv"):
        data.write(tmp_path / "x.parquet", progress=False, device=device)
    # 읽지 않는 열은 상관없다.
    data.select("b").write(tmp_path / "x.parquet", progress=False, device=device)


def test_files_with_different_keys(tmp_path, result):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "1.jsonl").write_text('{"a": 1}\n')
    (tmp_path / "in" / "2.jsonl").write_text('{"b": "x", "a": 2.5}\n')
    (tmp_path / "in" / "3.jsonl").write_text('{"b": null}\n')
    assert result(gpp.read(tmp_path / "in")).to_pylist() == [
        {"a": 1.0, "b": None},
        {"a": 2.5, "b": "x"},
        {"a": None, "b": None},
    ]


def test_count_only(jsonl, result):
    assert result(jsonl('{"a": 1}\n{"a": 2}\n').agg(n=count())).to_pylist() == [{"n": 2}]


def random_row(rng):
    makers = {
        "text": lambda: "".join(rng.choices(["a", "가", '"', "\\", "\n", "🙂", " "], k=9)),
        "n": lambda: rng.randrange(-(2**63), 2**63),
        "x": lambda: rng.choice([rng.gauss(0, 1), 10 ** rng.uniform(-300, 300), 0.1, -0.0]),
        "ok": lambda: rng.random() < 0.5,
        "tags": lambda: json.dumps([rng.random(), "가"]),
    }
    names = rng.sample(list(makers), len(makers)) if rng.random() < 0.1 else list(makers)
    return {name: makers[name]() for name in names if rng.random() < 0.9}


def as_line(rng, row):
    tags = row.get("tags")
    plain = {name: value for name, value in row.items() if name != "tags"}
    line = json.dumps(plain, ensure_ascii=rng.random() < 0.5)
    if tags is None:
        return line
    return f'{line[:-1]}{", " if plain else ""}"tags": {tags}}}'


@pytest.mark.parametrize("chunk_size", [None, 700_001])
def test_many_rows(jsonl, result, chunk_size, monkeypatch):
    rng = random.Random(3)
    rows = [random_row(rng) for _ in range(30_000)]
    text = "".join(as_line(rng, row) + "\n" for row in rows)
    if has_gpu():
        # 흔한 모양은 모두 GPU가 직접 읽어야 한다.
        from gpuprep.formats.jsonl.gpu import GpuDecoder

        read = GpuDecoder._read

        def watch(self, data):
            table = read(self, data)
            assert table is not None
            return table

        monkeypatch.setattr(GpuDecoder, "_read", watch)
    loaded = result(jsonl(text, chunk_size=chunk_size))
    names = loaded.schema.names
    assert sorted(names) == ["n", "ok", "tags", "text", "x"]
    for row in rows:  # 종류가 섞인 목록이라 숫자도 적힌 그대로 글자가 된다.
        if row.get("tags"):
            number, text = json.loads(row["tags"])
            row["tags"] = [repr(number), text]
    assert loaded.to_pylist() == [{name: row.get(name) for name in names} for row in rows]


@needs_gpu
def test_runs_out_of_gpu_memory(jsonl, tmp_path):
    rng = random.Random(5)
    text = "".join(as_line(rng, random_row(rng)) + "\n" for _ in range(60_000))
    data = jsonl(text)
    for name, options in {
        "cpu": {"device": "cpu"},
        "gpu": {"device": "gpu", "vram": "1GB"},
    }.items():
        data.write(tmp_path / f"{name}.parquet", progress=False, **options)
    a, b = (pq.read_table(tmp_path / f"{name}.parquet") for name in ("cpu", "gpu"))
    assert a.equals(b)
