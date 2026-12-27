"""자료형 바꾸기, 빈 값 채우기, 여러 값과 견주기, 열과 표를 다듬는 일."""

import datetime
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col


@pytest.fixture
def save(tmp_path):
    def write(columns, name="x"):
        path = tmp_path / f"{name}.parquet"
        pq.write_table(pa.table(columns), path)
        return gpp.read(path)

    return write


@pytest.fixture
def compute(save, rows):
    """x열로 식을 계산한 결과."""

    def results(expr, values, kind=None):
        return [row["y"] for row in rows(save({"x": pa.array(values, kind)}).select(y=expr))]

    return results


def test_to_int_drops_the_fraction(compute):
    values = [1.9, -1.9, 0.5, -0.0, None, 2.0**62, -(2.0**63)]
    want = [None if v is None else math.trunc(v) for v in values]
    assert compute(col("x").to_int(), values) == want
    assert compute(col("x").to_int(), [True, False, None]) == [1, 0, None]
    assert compute(col("x").to_int(8), [-128, 127, None], pa.int64()) == [-128, 127, None]
    assert compute(col("x").to_int(8), ["-128", " 127 ", ""]) == [-128, 127, None]


@pytest.mark.parametrize(
    "values, kind, bits",
    [
        ([math.nan], pa.float64(), 64),
        ([math.inf], pa.float64(), 64),
        ([2.0**63], pa.float64(), 64),
        ([-1.1 * 2.0**63], pa.float64(), 64),
        ([128], pa.int64(), 8),
        ([-129], pa.int16(), 8),
        ([128.0], pa.float32(), 8),
        ([2**63], pa.uint64(), 64),
        ([2**31], pa.uint32(), 32),
    ],
)
def test_to_int_does_not_wrap_around(compute, values, kind, bits):
    with pytest.raises(gpp.ExpressionError, match="담을 수 없는 값"):
        compute(col("x").to_int(bits), values, kind)


def test_edges_that_fit(compute):
    assert compute(col("x").to_int(8), [127.9, -128.9]) == [127, -128]
    assert compute(col("x").to_int(32), [2**31 - 1, 0], pa.uint32()) == [2**31 - 1, 0]


def test_to_float_32_rounds(compute):
    values = [0.1, 1e300, -1e300, math.nan, None, 16777217.0]
    got = compute(col("x").to_float(32), values)
    assert got[0] == pa.scalar(0.1, pa.float32()).as_py()
    assert got[1:3] == [math.inf, -math.inf] and math.isnan(got[3])
    assert got[4:] == [None, 16777216.0]
    assert compute(col("x").to_float(), [2**53 + 1, None]) == [float(2**53 + 1), None]


def test_casts_reach_into_lists_and_arrays(save, rows):
    data = save({"x": [[1.5, None], [], None], "a": [1.0, 2.0, 3.0]})
    got = rows(data.select(x=col("x").to_int(16)))
    assert [row["x"] for row in got] == [[1, None], [], None]
    small = data.select(y=gpp.array(col("a"), col("a")).to_float(32), z=gpp.array(col("a")).pad(1))
    assert small._schema.field("y").type == pa.list_(pa.float32())
    whole = small.select(z=col("z").to_int(8))
    assert str(whole._schema.field("z").type) == "1 int8 배열"
    assert [row["z"].tolist() for row in rows(whole)] == [[1], [2], [3]]


def test_wrong_casts(save):
    data = save({"t": [datetime.datetime(2024, 1, 1)], "s": [{"a": 1}]})
    with pytest.raises(gpp.ExpressionError, match="두 시각을 빼면"):
        data.select(y=col("t").to_int())
    with pytest.raises(gpp.ExpressionError, match="바꿀 수 없"):
        data.select(y=col("s").to_float())
    with pytest.raises(gpp.ExpressionError, match="비트 수"):
        col("x").to_int(7)


def test_to_text(compute):
    assert compute(col("x").to_text(), [1, -5, None]) == ["1", "-5", None]
    assert compute(col("x").to_text(), [True, False, None]) == ["true", "false", None]
    numbers = [1.0, 0.1, -0.0, 1e-7, 1e300, 1.5e-10, 123456789.0, math.inf, -math.inf, None]
    texts = compute(col("x").to_text(), numbers)
    assert [None if t is None else float(t) for t in texts] == numbers
    assert texts[:2] == ["1.0", "0.1"] and all("." in t for t in texts[:2])
    assert compute(col("x").to_text(), [datetime.date(2024, 2, 29)]) == ["2024-02-29"]
    moments = [datetime.datetime(2024, 1, 1, 9), datetime.datetime(2024, 1, 1, 9, 0, 0, 1500)]
    assert compute(col("x").to_text(), moments) == list(map(str, moments))
    assert compute("id-" + col("x").to_text(), [7]) == ["id-7"]


def test_text_numbers_come_back(compute):
    values = [0.1, 1 / 3, 1e22, 5e-324, 1.7976931348623157e308, -2.5]
    assert compute(col("x").to_text().to_float(), values) == values


@pytest.mark.parametrize("edges", [(None, 2), (1, None), (-2, None), (None, -1), (1, 3), (5, 2)])
def test_part_of_text(compute, edges):
    values = ["", "가나다라", "a🙂b", None, "x"]
    want = [None if v is None else v[slice(*edges)] for v in values]
    assert compute(col("x")[slice(*edges)], values) == want


def test_one_letter_is_a_mistake(save):
    with pytest.raises(gpp.ExpressionError, match="범위로만"):
        save({"x": ["a"]}).select(y=col("x")[0])


@pytest.mark.parametrize("kind", [pa.int64(), pa.int8(), pa.float32(), pa.uint64()], ids=str)
@pytest.mark.parametrize("length", [1, 3, 50])
def test_pad(save, rows, kind, length):
    rng = np.random.default_rng(length)
    values = [
        None if i % 7 == 3 else rng.integers(0, 100, rng.integers(0, 6)).tolist()
        for i in range(400)
    ]
    data = save({"x": pa.array(values, pa.list_(kind))}).filter(gpp.row_number() > 2)
    padded = data.select(y=col("x").pad(length, 7), n=col("x").length())
    assert [None if row["y"] is None else row["y"].tolist() for row in rows(padded)] == [
        None if v is None else (v + [7] * length)[:length] for v in values[3:]
    ]
    again = padded.select(y=col("y").pad(2)[:1])
    assert [row["y"] and None for row in rows(again) if row["y"] is None]


def test_pad_with_missing_items(save, rows):
    data = save({"x": [[1, None, 3], [2]]})
    with pytest.raises(gpp.ExpressionError, match="빈 값이 있어"):
        rows(data.select(y=col("x").pad(3)))
    # 버리는 자리의 빈 값은 상관없다.
    assert [r["y"].tolist() for r in rows(data.select(y=col("x").pad(1)))] == [[1], [2]]
    first = rows(data.select(y=col("x").to_float().pad(3)))[0]["y"]
    assert first[0] == 1 and math.isnan(first[1]) and first[2] == 3
    for wrong in (0.5, -1000, math.nan):
        with pytest.raises(gpp.ExpressionError, match="담을 수 없"):
            data.select(y=col("x").to_int(8).pad(3, wrong))
    with pytest.raises(gpp.ExpressionError, match="목록이 아닙니다"):
        data.select(y=col("x")[0].pad(3))


def test_missing_and_not_a_number(compute):
    values = [1.0, math.nan, None]
    assert compute(col("x").is_nan(), values) == [False, True, None]
    assert compute(col("x").fill_null(0), values)[2] == 0
    assert math.isnan(compute(col("x").fill_null(0), values)[1])
    assert compute(col("x").fill_null("없음"), ["a", None]) == ["a", "없음"]
    assert compute(col("x").fill_null(col("x").mean()), [1.0, 3.0, None]) == [1, 3, 2]
    assert compute(col("x").between(1, 2), [0, 1, 2, 3, None]) == [False, True, True, False, None]


@pytest.mark.parametrize(
    "values, wanted",
    [
        ([1, 2, None, -1], [1, 5]),
        ([1, 2, None], [1.0, 1.5]),
        ([1, 2, None], [2**70 // 2**8, 1]),
        ([0.0, -0.0, math.nan, None, 0.1], [0, math.nan]),
        ([-0.0, 1.0], [-0.0]),
        (["a", "", None, "가"], ["가", ""]),
        ([True, False, None], [True]),
        ([datetime.date(2024, 1, 1), None], [datetime.date(2024, 1, 1)]),
        ([datetime.datetime(2024, 1, 1), None], [datetime.date(2024, 1, 1)]),
    ],
    ids=str,
)
def test_is_in_agrees_with_equals(compute, values, wanted):
    one_by_one = col("x") == wanted[0]
    for value in wanted[1:]:
        one_by_one = one_by_one | (col("x") == value)
    assert compute(col("x").is_in(wanted), values) == compute(one_by_one, values)


def test_is_in_with_small_columns(compute):
    assert compute(col("x").is_in([1, 300, -1]), [1, 44, None], pa.uint8()) == [True, False, None]


@pytest.mark.parametrize("wanted", [[], "ab", [None], 3, [1, "a"], {"a": 1}])
def test_wrong_lists(wanted):
    with pytest.raises(gpp.ExpressionError, match="견줄"):
        col("x").is_in(wanted)


def test_is_in_of_another_kind(save):
    with pytest.raises(gpp.ExpressionError):
        save({"x": [1]}).filter(col("x").is_in(["1"]))


def test_drop_rename_and_drop_nulls(save, rows):
    data = save({"a": [1, None, 3], "b": ["x", "y", None], "c": [1, 2, 3]})
    assert data.drop("a", "c").columns == ["b"]
    assert data.drop(["a"]).columns == ["b", "c"]
    swapped = data.rename({"a": "b", "b": "a"})
    assert swapped.columns == ["b", "a", "c"]
    assert rows(swapped)[0] == {"b": 1, "a": "x", "c": 1}
    assert [row["c"] for row in rows(data.drop_nulls())] == [1]
    assert [row["c"] for row in rows(data.drop_nulls("a"))] == [1, 3]
    with pytest.raises(gpp.ExpressionError, match="둘이"):
        data.rename({"a": "b"})
    with pytest.raises(gpp.ExpressionError, match="모든 열"):
        data.drop("a", "b", "c")
    with pytest.raises(gpp.UnknownColumnError):
        data.rename({"z": "y"})
    with pytest.raises(gpp.UnknownColumnError):
        data.drop("z")


def test_concat(save, rows):
    first = save({"id": [1, 2], "x": [1, 2]}, "first")
    second = save({"x": [0.5, None], "id": [3, 4]}, "second")
    third = first.filter(col("id") == 2)
    got = rows(first.concat(second, third))
    assert [(row["id"], row["x"]) for row in got] == [(1, 1), (2, 2), (3, 0.5), (4, None), (2, 2)]
    totals = rows(first.concat(second).group_by("x").agg(rows=gpp.count()).sort("x"))
    assert [row["x"] for row in totals] == [0.5, 1.0, 2.0, None]
    ordered = rows(second.concat(first).with_columns(n=gpp.row_number()).sort("id"))
    assert [row["n"] for row in ordered] == [2, 3, 0, 1]


def test_wrong_concat(save):
    data = save({"a": [1]}, "a")
    with pytest.raises(gpp.ExpressionError, match="열 이름이 다릅니다"):
        data.concat(save({"b": [1]}, "b"))
    with pytest.raises(gpp.ExpressionError, match="자료형"):
        data.concat(save({"a": ["1"]}, "c"))
    with pytest.raises(gpp.ExpressionError, match="read"):
        data.concat(3)


def test_expressions_without_a_name(save):
    data = save({"a": [1]})
    for call in (data.with_columns, data.agg, data.group_by("a").agg):
        with pytest.raises(gpp.ExpressionError, match="이름을 함께"):
            call(col("a") + 1)
    with pytest.raises(gpp.ExpressionError, match="join"):
        data.with_columns(b=pa.array([1]))
    with pytest.raises(gpp.ExpressionError, match="집계"):
        data.agg(a="mean")
