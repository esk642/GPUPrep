"""값을 골라 두거나 모아 두는 집계: first, last, list, n_unique, median, quantile, 그리고 var."""

import math
import random

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import reference

import gpuprep as gpp
from gpuprep import col
from gpuprep.ram import Ram


@pytest.fixture
def save(tmp_path):
    def write(columns, **options):
        path = tmp_path / "x.parquet"
        pq.write_table(pa.table(columns), path, row_group_size=options.pop("rows_each", 700))
        return gpp.read(path, **options)

    return write


def table(rows=5_000, groups=40):
    rng = random.Random(3)
    some = [0.0, -0.0, math.nan, math.inf, -math.inf, None, 1.5]
    return pa.table(
        {
            "k": [rng.choice([None, *range(groups)]) for _ in range(rows)],
            "x": [rng.gauss(0, 100) if rng.random() < 0.9 else None for _ in range(rows)],
            "odd": pa.array([rng.choice(some) for _ in range(rows)], pa.float64()),
            "n": [rng.randrange(-50, 50) for _ in range(rows)],
            "t": [rng.choice([None, "", "a", "가나", "b" * 40]) for _ in range(rows)],
            "o": [{"i": i, "s": str(i)} for i in range(rows)],
            "l": [[i] * (i % 3) if i % 5 else None for i in range(rows)],
        }
    )


def everything():
    return {
        "first": col("t").first(),
        "last": col("x").last(),
        "object": col("o").last(),
        "list_first": col("l").first(),
        "all": col("t").list(),
        "objects": col("o").list(),
        "kinds": col("t").n_unique(),
        "numbers": col("odd").n_unique(),
        "median": col("x").median(),
        "top": col("n").quantile(0.99),
        "odd_low": col("odd").quantile(0.1),
        "var": col("x").var(),
        "whole_var": col("n").var(),
        "mixed": col("x").median() / col("x").std() + col("n").n_unique(),
        "rows": gpp.count(),
    }


def answers(source, rows):
    def of(name, kind, *at):
        return reference.aggregate(kind, [source[name][row] for row in rows], *at)

    middle, spread = of("x", "quantile", 0.5), of("x", "std")
    return {
        "first": of("t", "first"),
        "last": of("x", "last"),
        "object": of("o", "last"),
        "list_first": of("l", "first"),
        "all": of("t", "list"),
        "objects": of("o", "list"),
        "kinds": of("t", "n_unique"),
        "numbers": of("odd", "n_unique"),
        "median": middle,
        "top": of("n", "quantile", 0.99),
        "odd_low": of("odd", "quantile", 0.1),
        "var": of("x", "var"),
        "whole_var": of("n", "var"),
        "mixed": None if spread is None else middle / spread + of("n", "n_unique"),
        "rows": len(rows),
    }


def same(got, want):
    return repr(got) == repr(want)


@pytest.mark.parametrize("room", [None, 200_000, 20_000])
@pytest.mark.parametrize("chunk_size", [None, 20_000])
def test_by_group(save, rows, monkeypatch, room, chunk_size):
    whole = table()
    if room:
        monkeypatch.setattr(Ram, "room", room)
    got = rows(save(whole, chunk_size=chunk_size).group_by("k").agg(**everything()))
    source = whole.to_pydict()
    keys = list(dict.fromkeys(source["k"]))
    assert [row.pop("k") for row in got] == keys
    for key, row in zip(keys, got, strict=True):
        want = answers(source, [i for i, k in enumerate(source["k"]) if k == key])
        for name in want:
            assert same(row[name], want[name]), name


def test_whole_table(save, rows):
    whole = table(3_000)
    [got] = rows(save(whole).agg(**everything()))
    want = answers(whole.to_pydict(), range(3_000))
    assert {name for name in want if not same(got[name], want[name])} == set()


def test_no_rows(save, rows):
    data = save(table(100)).filter(col("n") > 1000)
    [got] = rows(data.agg(**everything()))
    assert got["all"] == [] and got["objects"] == []
    assert got["kinds"] == 0 and got["rows"] == 0
    assert got["first"] is None and got["object"] is None and got["median"] is None
    assert rows(data.group_by("k").agg(**everything())) == []


def test_quantile_is_numpys(save, rows):
    values = np.random.default_rng(0).normal(size=1_001)
    for at in (0, 0.1, 0.25, 1 / 3, 0.5, 0.9, 0.999, 1):
        [got] = rows(save({"x": values}).agg(y=col("x").quantile(at)))
        assert got["y"] == np.quantile(values, at)


def test_list_is_the_opposite_of_explode(save, rows):
    data = save({"id": [1, 1, 2, 3, 3, 3], "x": ["a", None, "b", "c", "d", "e"]})
    listed = data.group_by("id").agg(x=col("x").list())
    assert [row["x"] for row in rows(listed)] == [["a", None], ["b"], ["c", "d", "e"]]
    assert rows(listed.explode("x")) == rows(data)


def test_latest_row_of_each(save, rows):
    data = save({"user": ["a", "b", "a"], "at": [3, 1, 2], "city": ["서울", "부산", "대구"]})
    got = rows(data.sort("at").group_by("user").agg(city=col("city").last()))
    assert got == [{"user": "b", "city": "부산"}, {"user": "a", "city": "서울"}]


def test_beside_the_rows(save, rows):
    data = save({"x": [1.0, 2.0, 9.0]}).with_columns(y=col("x") - col("x").median())
    assert [row["y"] for row in rows(data)] == [-1, 0, 7]


def test_json_objects_stay_objects(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text('{"k":1,"o":{"a":1}}\n{"k":1,"o":{"b":[2]}}\n')
    data = gpp.read(path).group_by("k").agg(o=col("o").list(), last=col("o").last())
    data.write(tmp_path / "b.jsonl", progress=False)
    want = '{"k":1,"o":[{"a":1},{"b":[2]}],"last":{"b":[2]}}\n'
    assert (tmp_path / "b.jsonl").read_text() == want


def test_mistakes(save):
    data = save(table(20))
    for wrong in (-0.1, 1.1, "0.5", True, math.nan):
        with pytest.raises(gpp.ExpressionError, match="0부터 1까지"):
            col("x").quantile(wrong)
    for expr in (col("t").median(), col("l").quantile(0.5), col("l").n_unique(), col("t").var()):
        with pytest.raises(gpp.ExpressionError):
            data.agg(y=expr)
