"""처음 일치한 글자를 독립적인 파이썬 re와 비교한다."""

import random
import re

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col, text
from gpuprep.patterns import Pattern


@pytest.mark.parametrize(
    "pattern",
    [
        "",
        "a",
        "a*",
        "a*?",
        "a+",
        "a+?",
        "a|ab",
        "ab|a",
        "^",
        "$",
        r"\d+",
        r"[가-힣]+",
        "[ab]*b",
        "(ab|a)b?",
        r"^\s*$",
    ],
)
def test_first_match_matches_python(device, pattern):
    rng = random.Random(23)
    values = ["", None, "a\n", "abc", "가나다🙂1a"]
    values += ["".join(rng.choices("aab1가나다🙂 \n", k=rng.randrange(30))) for _ in range(100)]
    array = pa.array(["skip", *values], pa.string()).slice(1)
    rules = Pattern(pattern)
    rules.check_findable()
    if device == "gpu":
        from gpuprep.gpu import text as gpu_text
        from gpuprep.gpu.table import GpuColumn

        found = gpu_text.find(GpuColumn.from_arrow(array), rules).to_arrow().to_pylist()
    else:
        found = text.find(array, rules).to_pylist()

    def search(value):
        if value is None:
            return None
        result = re.search(pattern, value)
        return None if result is None else result.group()

    assert found == [search(value) for value in values]


def test_literal_find_uses_existing_pipeline(tmp_path):
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"t": ["ab.a", None, ".", "문자", ""]}), path)
    data = gpp.read(path, chunk_size=2)
    result = data.select(match=col("t").find(".")).to_arrow(progress=False, device="cpu")
    assert result.column("match").to_pylist() == [".", None, ".", None, None]
    empty = data.select(match=col("t").find("")).to_arrow(progress=False, device="cpu")
    assert empty.column("match").to_pylist() == ["", None, "", "", ""]


def test_nested_strings_and_errors(tmp_path):
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"t": [["abc", None, "12"], None, []]}), path)
    data = gpp.read(path)
    result = data.select(x=col("t").find(r"\d+", regex=True))
    assert result.to_arrow(progress=False, device="cpu").column("x").to_pylist() == [
        [None, None, "12"],
        None,
        [],
    ]
    with pytest.raises(gpp.ExpressionError, match="글자"):
        col("t").find(4)
    with pytest.raises(gpp.ExpressionError, match="한 글자는 꼭"):
        col("t").find("(a*)+b", regex=True)
    with pytest.raises(gpp.ExpressionError, match="미리 보기"):
        col("t").find("a(?=b)", regex=True)


@pytest.mark.parametrize("seed", range(3))
def test_random_patterns_match_python(device, seed):
    from test_text import random_pattern

    rng = random.Random(seed + 812)
    checked = 0
    for _ in range(120):
        source = random_pattern(rng)
        values = ["".join(rng.choices("ab1 <>/가é🙂\n.", k=rng.randrange(20))) for _ in range(80)]
        try:
            pattern = Pattern(source)
            pattern.check_findable()
        except gpp.ExpressionError:
            continue
        if device == "gpu":
            from gpuprep.gpu import text as gpu_text
            from gpuprep.gpu.table import GpuColumn

            result = gpu_text.find(GpuColumn.from_arrow(pa.array(values)), pattern).to_arrow()
        else:
            result = text.find(pa.array(values), pattern)
        reference = [re.search(source, value) for value in values]
        assert result.to_pylist() == [match.group() if match else None for match in reference], (
            source
        )
        checked += 1
    assert checked >= 100
