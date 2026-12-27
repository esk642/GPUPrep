"""표 전체의 통계와 표준편차. 정답은 분수로 정확히 계산한 값이다."""

import math
from fractions import Fraction

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col, steps
from gpuprep.ram import Ram

ROWS = 3000


def exact_std(values):
    values = [Fraction(v) for v in values if v is not None]
    n = len(values)
    if n < 2:
        return None
    variance = (n * sum(v * v for v in values) - sum(values) ** 2) / (n * (n - 1))
    if not variance:
        return 0.0
    # 넘치거나 0이 되지 않게 크기를 맞춘 뒤에 제곱근을 구한다.
    scale = (variance.numerator.bit_length() - variance.denominator.bit_length()) // 2
    root = Fraction(math.sqrt(variance / Fraction(4) ** scale)) * Fraction(2) ** scale
    return float(root) if root < Fraction(2) ** 1024 else math.inf


def content():
    random = np.random.default_rng(3)

    def column(values, kind=None):
        return pa.array(values, kind, mask=random.random(ROWS) < 0.1)

    return pa.table(
        {
            "g": random.integers(0, 7, ROWS),
            "each": np.arange(ROWS) // 2,  # 두 행씩이고, 빈 값이 있으면 하나만 남는다.
            "usual": column(random.normal(5, 2, ROWS)),
            "time": column(1.7e18 + random.integers(0, 9, ROWS) * 256.0),
            "wide": column(random.normal(size=ROWS) * 10.0 ** random.integers(-160, 160, ROWS)),
            "huge": column(random.choice([1.7e308, -1.7e308, 1e308], ROWS)),
            "tiny": column(random.integers(0, 9, ROWS) * 5e-324),
            "same": np.full(ROWS, 0.1),
            "single": column(random.normal(size=ROWS).astype(np.float32), pa.float32()),
            "whole": column(2**52 + random.integers(0, 2, ROWS), pa.int64()),
            "small": column(random.integers(0, 255, ROWS), pa.uint8()),
            "yes": column(random.random(ROWS) < 0.3, pa.bool_()),
        }
    )


NUMBERS = content().column_names[2:]


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "in.parquet"
    pq.write_table(content(), path, row_group_size=400)
    return gpp.read(path)


@pytest.fixture
def write(tmp_path, device):
    def run(dataset, **options):
        path = tmp_path / "out.parquet"
        dataset.write(path, progress=False, overwrite=True, device=device, **options)
        return pq.read_table(path)

    return run


@pytest.mark.parametrize("key", ["g", "each"])
def test_std_is_exact(data, write, key):
    got = write(data.group_by(key).agg(**{name: col(name).std() for name in NUMBERS}))
    rows = content().to_pylist()
    for line in got.to_pylist():
        for name in NUMBERS:
            want = exact_std([row[name] for row in rows if row[key] == line[key]])
            if want is None or want == 0:
                assert line[name] == want, (name, line)
            else:
                assert math.isclose(line[name], want, rel_tol=4e-16, abs_tol=5e-324), (name, line)


@pytest.mark.parametrize("small", [False, True])
def test_the_same_bits_everywhere(tmp_path, data, write, monkeypatch, small):
    """청크 크기, 장치, 디스크로 나눠 두었는지와 상관없이 비트까지 같다."""
    aggs = {f"{kind}_{n}": getattr(col(n), kind)() for n in NUMBERS for kind in ("std", "min")}
    grouped = data.group_by("each").agg(**aggs)
    grouped.write(tmp_path / "want.parquet", progress=False, device="cpu")
    if small:
        monkeypatch.setattr(Ram, "room", 100_000)
        monkeypatch.setattr(steps.GroupBy, "MIN_ROWS_TO_MERGE", 500)
    pieces = gpp.read(tmp_path / "in.parquet", chunk_size=20_000)
    got = write(pieces.group_by("each").agg(**aggs))
    assert got.equals(pq.read_table(tmp_path / "want.parquet"))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_std_of_values_that_are_not_finite(tmp_path, write, bad):
    path = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"g": [1, 1, 2, 2, 3], "x": [1.0, bad, 1.0, 3.0, bad]}), path)
    first, second, alone = write(gpp.read(path).group_by("g").agg(s=col("x").std()))[
        "s"
    ].to_pylist()
    assert math.isnan(first) and second == math.sqrt(2) and alone is None


@pytest.mark.parametrize("kind", [pa.float32(), pa.float64()])
@pytest.mark.parametrize("chunk_size", [1, 10**6])
def test_smallest_and_largest_do_not_depend_on_order(tmp_path, write, kind, chunk_size):
    nan, inf = math.nan, math.inf
    groups = [
        ([0.0, -0.0], -0.0, 0.0),
        ([-0.0, 0.0], -0.0, 0.0),
        ([0.0, None], 0.0, 0.0),
        ([-0.0, nan], -0.0, -0.0),
        ([nan, nan], nan, nan),
        ([None, None], None, None),
        ([nan, None], nan, nan),
        ([inf, nan], inf, inf),
        ([-inf, 2.5], -inf, 2.5),
        ([1e-45, -1e-45], -1e-45, 1e-45),
    ]
    path = tmp_path / "zero.parquet"
    keys = [number for number in range(len(groups)) for _ in range(2)]
    values = pa.array([value for pair, _, _ in groups for value in pair], pa.float64())
    pq.write_table(pa.table({"g": keys, "x": values.cast(kind)}), path, row_group_size=1)
    dataset = gpp.read(path, chunk_size=chunk_size).group_by("g")
    got = write(dataset.agg(low=col("x").min(), high=col("x").max()))
    want = [pa.array(side, pa.float64()).cast(kind) for side in list(zip(*groups, strict=True))[1:]]
    assert got.schema.types[1:] == [kind, kind]
    assert repr(got["low"].to_pylist()) == repr(want[0].to_pylist())
    assert repr(got["high"].to_pylist()) == repr(want[1].to_pylist())


# ------------------------------------------------------------------ 표 전체


def test_whole_table_in_one_row(data, write):
    got = write(
        data.agg(
            rows=gpp.count(),
            mean=col("usual").mean(),
            gap=col("small").max() - 1,
            one=col("g").std(),
        )
    )
    values = content()["usual"].drop_null().to_pylist()
    assert got["one"][0].as_py() == exact_std(content()["g"].to_pylist())
    [line] = got.to_pylist()
    assert got.column_names == ["rows", "mean", "gap", "one"]
    assert line["rows"] == ROWS and line["gap"] == 253
    assert line["mean"] == float(sum(map(Fraction, values)) / len(values))


def test_nothing_left_is_still_one_row(data, write):
    nothing = data.filter(col("usual") > 1000)
    aggs = {
        f"{n}_{k}": getattr(col(n), k)()
        for n in ("usual", "small", "single")
        for k in ("sum", "mean", "std", "min", "max")
    }
    [line] = write(nothing.agg(rows=gpp.count(), **aggs)).to_pylist()
    assert line.pop("rows") == 0
    assert set(line.values()) == {None}
    assert write(nothing.with_columns(z=col("usual") - col("usual").mean())).num_rows == 0


def test_standardizing(data, write):
    x = col("usual")
    got = write(data.with_columns(z=(x - x.mean()) / x.std(), share=col("g") / gpp.count()))
    assert got.column_names == [*content().column_names, "z", "share"]
    assert got.drop_columns(["z", "share"]).equals(content())
    z = got["z"].drop_null().to_numpy()
    assert abs(z.mean()) < 1e-12 and abs(z.std(ddof=1) - 1) < 1e-12
    assert got["z"].is_null().equals(content()["usual"].is_null())
    assert write(data.select(z=(x - x.mean()) / x.std()))["z"].equals(got["z"])


def test_totals_with_other_steps(data, write):
    x = col("usual")
    big = data.filter(x > x.mean())
    mean = np.mean(content()["usual"].drop_null().to_numpy())
    want = [
        row for row in content().to_pylist() if row["usual"] is not None and row["usual"] > mean
    ]
    assert write(big).to_pylist() == want
    # 거른 뒤의 평균은 남은 행으로만 구한다. 앞 행의 값과 함께 써도 된다.
    result = write(big.with_columns(d=x - x.mean(), p=x.previous("g") / x.max()).sort("d"))
    left = [row["usual"] for row in want]
    assert math.isclose(result["d"][0].as_py(), min(left) - np.mean(left), rel_tol=1e-9)
    assert result.column_names == [*content().column_names, "d", "p"]
    # 그룹의 값을 다시 표 전체의 값과 견준다.
    groups = data.group_by("g").agg(m=x.mean()).with_columns(over=col("m") - col("m").mean())
    assert abs(sum(write(groups)["over"].to_pylist())) < 1e-12


def test_mistakes(data):
    with pytest.raises(gpp.ExpressionError, match="agg"):
        data.group_by()
    with pytest.raises(gpp.ExpressionError, match="하나 이상"):
        data.agg()
    with pytest.raises(gpp.ExpressionError, match="mean"):
        data.agg(x=col("usual"))
    with pytest.raises(gpp.UnknownColumnError):
        data.with_columns(z=col("nothing").mean())
    text = data.with_columns(t=gpp.when(col("yes"), "a", "b"))
    with pytest.raises(gpp.ExpressionError, match="글자로는 합계"):
        text.agg(x=col("t").std())
    with pytest.raises(gpp.ExpressionError, match=r"col\("):
        text.with_columns(z=col("t") - col("usual").mean())
