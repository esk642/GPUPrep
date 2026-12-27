"""무작위로 고르고, 섞고, 나누기. 수를 만드는 규칙은 파이썬으로 따로 적어 견준다."""

import datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from reference import fraction, scrambled

import gpuprep as gpp
from gpuprep import col


@pytest.fixture
def people(tmp_path):
    rows = 5_000
    rng = np.random.default_rng(1)
    users = [None if i % 50 == 0 else f"사용자{i}" for i in rng.integers(0, 300, rows)]
    table = pa.table({"id": np.arange(rows), "user": users, "x": rng.normal(size=rows)})
    path = tmp_path / "people.parquet"
    pq.write_table(table, path, row_group_size=700)
    return lambda **options: gpp.read(path, **options)


TEXTS = ["", "a", "1234567", "12345678", "123456789", "가나다라마", None, "x" * 100, "\0"]
NUMBERS = [0, 1, -1, 2**63 - 1, -(2**63), None, 255]


@pytest.mark.parametrize(
    "values, kind",
    [
        (TEXTS, pa.string()),
        ([None if t is None else t.encode() for t in TEXTS], pa.binary()),
        (NUMBERS, pa.int64()),
        ([0, 127, -128, None], pa.int8()),
        ([0, 2**64 - 1, 2**63, None], pa.uint64()),
        ([True, False, None], pa.bool_()),
    ],
    ids=str,
)
def test_numbers_follow_the_rule(tmp_path, rows, values, kind):
    path = tmp_path / "x.parquet"
    pq.write_table(pa.table({"x": pa.array(values, kind)}), path)
    data = gpp.read(path).with_columns(
        h=col("x").hash(1000, 7), r=gpp.random(3, "x"), n=gpp.random(5)
    )
    got = rows(data)
    assert [row["h"] for row in got] == [
        None if value is None else scrambled([value], 7) % 1000 for value in values
    ]
    assert [row["r"] for row in got] == [fraction([value], 3, 0) for value in values]
    assert [row["n"] for row in got] == [fraction([i], 5, 0) for i in range(len(values))]


def test_same_moment_gives_the_same_number(tmp_path, rows):
    moments = [datetime.datetime(2024, 5, 1, 12), datetime.datetime(1960, 1, 1), None]
    columns = {unit: pa.array(moments, pa.timestamp(unit)) for unit in ("s", "ms", "us", "ns")}
    path = tmp_path / "x.parquet"
    pq.write_table(pa.table(columns), path)
    for row in rows(gpp.read(path).select(**{u: col(u).hash(2**40) for u in columns})):
        assert len(set(row.values())) == 1


def test_decimals_are_refused(people):
    with pytest.raises(gpp.ExpressionError, match="끝자리"):
        people().with_columns(h=col("x").hash(10))
    with pytest.raises(gpp.ExpressionError, match="buckets"):
        col("id").hash(0)


def test_shuffle_moves_every_row_once(people, rows):
    got = rows(people().shuffle(4))
    want = sorted(rows(people()), key=lambda row: fraction([row["id"]], 4, 0))
    assert got == want
    assert got == rows(people(chunk_size=5_000).shuffle(4))
    assert got != rows(people().shuffle(5))


def test_sample(people, rows):
    got = [row["id"] for row in rows(people().sample(0.2, seed=9))]
    assert got == [i for i in range(5_000) if fraction([i], 9, 0) < 0.2]
    assert 850 < len(got) < 1150
    assert len(rows(people().sample(1))) == 5_000


def test_split_covers_every_row_once(people, rows):
    parts = [[row["id"] for row in rows(part)] for part in people().split(0.7, 0.2, seed=2)]
    assert sorted(sum(parts, [])) == list(range(5_000))
    assert all(part == sorted(part) for part in parts)
    assert [round(len(part) / 5_000, 1) for part in parts] == [0.7, 0.2, 0.1]


def test_split_by_a_column_keeps_its_rows_together(people, rows):
    train, test = people().split(0.5, by="user")
    train, test = rows(train), rows(test)
    assert len(train) + len(test) == 5_000
    assert not {row["user"] for row in train} & {row["user"] for row in test}
    assert min(len(train), len(test)) > 1_000


def test_splitting_again_is_not_the_same_choice(people, rows):
    """같은 수를 또 쓰면 앞에서 고른 쪽이 통째로 한쪽에 몰린다."""
    train, _ = people().split(0.5)
    first, second = (len(rows(part)) for part in train.split(0.5))
    assert 0.4 < first / (first + second) < 0.6
    half = len(rows(people().sample(0.5).sample(0.5)))
    assert 1_100 < half < 1_400


@pytest.mark.parametrize("fractions", [(), (0,), (-0.1,), (0.6, 0.6), (1,), (True,), ("0.5",)])
def test_wrong_fractions(people, fractions):
    with pytest.raises(gpp.ExpressionError, match="비율"):
        people().split(*fractions)


def test_fractions_that_already_make_one(people):
    assert len(people().split(0.8, 0.1, 0.1)) == 3
    assert len(people().split(0.7, 0.2, 0.1)) == 3


def test_row_number_counts_what_is_left(people, rows):
    got = rows(people(chunk_size=5_000).filter(col("id") % 3 == 0).with_columns(n=gpp.row_number()))
    assert [row["n"] for row in got] == list(range(len(got)))
    third = rows(people().filter(gpp.row_number() % 1000 == 1).select("id"))
    assert [row["id"] for row in third] == [1, 1001, 2001, 3001, 4001]
