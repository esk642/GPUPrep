"""무작위로 섞은 작업이 정답 계산과 같은지. 많이 돌리는 방법은 random_work.py에 있다.

아래의 나머지 테스트는 그렇게 찾은 버그다.
"""

import datetime
import math
import statistics

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import random_work

import gpuprep as gpp
from gpuprep import col, count, when
from gpuprep.evaluate import evaluate


@pytest.mark.parametrize("seed", range(60))
def test_random_work(tmp_path, device, seed):
    problem = random_work.check(seed, tmp_path, [device])
    assert problem is None, problem


@pytest.fixture
def save(tmp_path):
    def write(name="data", **columns):
        path = tmp_path / f"{name}.parquet"
        pq.write_table(pa.table(columns), path, row_group_size=2)
        return gpp.read(path, chunk_size=1)

    return write


def test_steps_after_a_join_without_pairs(save, rows):
    """짝이 하나도 없으면 다음 단계가 열의 구성을 몰라 멈췄다."""
    left, right = save(k=[1, 2, 3]), save("right", k=[7, 8], v=["a", "b"])
    joined = left.join(right, on="k")
    assert rows(joined.sort("v")) == []
    assert rows(joined.group_by("v").agg(n=count())) == []
    assert rows(joined.agg(n=count())) == [{"n": 0}]
    others = joined.select("k", w=col("v"))
    assert rows(left.join(others, on="k", how="left"))[0] == {"k": 1, "w": None}


BIG = 1_700_000_000_123_456_789


@pytest.mark.parametrize("kind", [pa.int64(), pa.uint64()])
def test_std_of_large_integers(save, rows, kind):
    """소수로 바꾸면 끝자리가 사라져서, 값에 비해 편차가 작으면 엉뚱한 답이 나왔다."""
    values = [BIG, BIG + 3, None, BIG + 5, 0, 1, 5]
    if kind == pa.int64():
        values += [-(2**63), 2**63 - 1, -BIG]
    keys = ["a"] * 4 + ["b"] * (len(values) - 4)
    data = save(k=keys, x=pa.array(values, kind))
    found = {row["k"]: row["s"] for row in rows(data.group_by("k").agg(s=col("x").std()))}
    assert found["a"] == pytest.approx(statistics.stdev([0, 3, 5]), rel=1e-15)
    assert found["b"] == pytest.approx(statistics.stdev(values[4:]), rel=1e-15)


def test_large_integers_with_floats(save, rows):
    """큰 정수를 소수와 견주거나 더하면 멈췄다. 표준화하는 식도 그래서 못 썼다."""
    data = save(x=[BIG, BIG + 10**9, None], f=[0.5, float(BIG), 1.0])
    result = data.select(
        more=col("x") > 0.5, same=col("x") == col("f"), sum=col("x") + col("f"), at=col("x") / 2
    )
    assert rows(result)[:2] == [
        {"more": True, "same": False, "sum": float(BIG) + 0.5, "at": BIG / 2},
        {"more": True, "same": False, "sum": float(BIG + 10**9) + BIG, "at": (BIG + 10**9) / 2},
    ]
    scaled = rows(data.select(z=(col("x") - col("x").mean()) / col("x").std()))
    assert [row["z"] for row in scaled] == [
        pytest.approx(-(0.5**0.5)),
        pytest.approx(0.5**0.5),
        None,
    ]


def test_expressions_that_turn_out_constant(save, rows):
    """열이 있어도 조건이 상수면 상수가 되는 식에서 GPU가 멈췄다."""
    never = gpp.expr.as_expr(False)
    text = when(never, col("t"), "가a")
    result = save(t=["x", None]).select(
        a=text.size(), b=text.uint(0), c=text == "가a", d=~when(never, col("t") == "x", False)
    )
    assert rows(result) == [{"a": 4, "b": 0xEA, "c": True, "d": True}] * 2


def test_missing_times_can_hold_anything():
    """빈 값 자리에 남은 쓰레기 값을 계산하다가 넘쳤다며 멈췄다."""
    hidden = pa.Array.from_buffers(
        pa.timestamp("us"),
        2,
        [pa.py_buffer(b"\2"), pa.py_buffer(np.array([2**62 + 1, 5], np.int64))],
    )
    early = pa.array(
        [datetime.datetime(1, 1, 1), datetime.datetime(1970, 1, 1)], pa.timestamp("us")
    )
    batch = pa.record_batch({"a": hidden, "b": early})
    assert evaluate(col("a") - col("b"), batch).to_pylist() == [None, 5e-6]


def test_every_nan_is_the_same_key(tmp_path, device):
    """0/0으로 생긴 NaN과 파일에 있던 NaN은 부호가 다르다."""
    path = tmp_path / "in.parquet"
    pq.write_table(pa.table({"x": [math.nan, 0.0, math.nan, 0.0]}), path)
    data = gpp.read(path).with_columns(k=when(col("x") == 0, col("x") / 0.0, col("x")))
    for made, rows in ((data.group_by("k").agg(n=count()), 1), (data.drop_duplicates("k"), 1)):
        made.write(tmp_path / "out.parquet", device=device, progress=False, overwrite=True)
        assert pq.read_table(tmp_path / "out.parquet").num_rows == rows


def test_totals_of_unsigned_integers_in_an_expression(tmp_path, device):
    path = tmp_path / "in.parquet"
    pq.write_table(pa.table({"k": pa.array([1, 3], pa.uint64()), "h": [2.0, 8.0]}), path)
    data = gpp.read(path).agg(x=col("h").min() / col("k").sum())
    data.write(tmp_path / "out.parquet", device=device, progress=False)
    assert pq.read_table(tmp_path / "out.parquet")["x"].to_pylist() == [0.5]


@pytest.mark.parametrize("seed", [178, 194, 306, 579, 689, 830, 909, 963])
def test_previously_failed_work(tmp_path, device, seed):
    problem = random_work.check(seed, tmp_path, [device])
    assert problem is None, problem
