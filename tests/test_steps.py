"""단계들이 함께 쓰는 것: 모아서 하기, 나눠서 내보내기, 언제 디스크로 보낼지."""

import uuid

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col, exact_sum, identity, steps
from gpuprep.previous_rows import line_up, number_keys
from gpuprep.ram import MB, Held, Ram, Scratch
from gpuprep.scattered import row_hash
from gpuprep.sorted_runs import SortedRuns
from gpuprep.steps.holder import gathered, one_batch, to_batches
from gpuprep.steps.step import in_parts
from gpuprep.unfinished import Mark


@pytest.fixture
def save(tmp_path):
    def save(columns, name="in.parquet", **options):
        path = tmp_path / name
        pq.write_table(pa.table(columns), path)
        return gpp.read(path, **options)

    return save


@pytest.fixture
def rows(tmp_path):
    def rows(dataset, **options):
        path = tmp_path / "out.parquet"
        dataset.write(path, progress=False, overwrite=True, device="cpu", **options)
        return pq.read_table(path).to_pylist()

    return rows


# ------------------------------------------------------------------ 모으기와 나누기


def test_small_chunks_are_gathered_and_marks_keep_their_place():
    batches = [pa.record_batch({"x": [i] * 3}) for i in range(7)]
    mark = Mark(None, 0, 0)
    given = [*batches[:3], mark, *batches[3:]]
    got = list(gathered(given, lambda size, rows: rows >= 6))
    assert [item if item is mark else item["x"].to_pylist()[::3] for item in got] == [
        [0, 1],
        [2],
        mark,
        [3, 4],
        [5, 6],
    ]


@pytest.mark.parametrize("fits", [1, 3, 100])
def test_what_does_not_fit_is_halved(fits):
    """긴 글이 되풀이되어 Arrow의 글자 열이 넘칠 때. 진짜로 넘치려면 2GB가 든다."""

    def work(first, last):
        if last - first > fits:
            raise pa.ArrowInvalid("offset overflow while concatenating arrays")
        return list(range(first, last))

    got = list(in_parts(20, 8, work))
    assert sum(got, []) == list(range(20)) and max(map(len, got)) <= min(fits, 8)
    assert list(in_parts(0, 8, work)) == [[]]


def test_an_error_in_one_row_is_not_hidden():
    def work(first, last):
        raise pa.ArrowInvalid("진짜 오류")

    with pytest.raises(pa.ArrowInvalid, match="진짜 오류"):
        list(in_parts(5, 5, work))


def test_batches_of_a_table_are_never_lost():
    empty = pa.table({"x": pa.array([], pa.int64())})
    assert [b.num_rows for b in to_batches(empty)] == [0]
    assert one_batch(pa.concat_tables([empty, pa.table({"x": [1, 2]})])).num_rows == 2


def test_text_counts_even_when_there_is_ram():
    """RAM이 아무리 많아도 글자 열 하나가 Arrow에 담기는 2GB를 넘기 전에 디스크로 보낸다."""
    table = pa.table({"t": ["가" * 1000] * 10, "l": [["나" * 2000]] * 10})
    held = Held(1 << 60)
    for _ in range(3):
        held.add(table)
    assert (held.count, held.rows) == (3, 30)
    assert 3 * 60_000 <= held.text < 3 * 61_000
    assert not held.is_too_big()
    held.text = Held.MOST_TEXT + 1
    assert held.is_too_big()
    assert Held(1000, [table]).is_too_big() and not Held(10 * MB, [table]).is_too_big()


# ------------------------------------------------------------------ 같은 Dataset을 여러 번 쓰기


def test_making_a_dataset_leaves_nothing_in_its_steps(save):
    """단계가 돌며 기억하는 것이 남으면, 이어 할 때 다른 일로 보인다."""
    data = save({"k": ["a", "b", "a"], "x": [1.0, 2.0, 3.0]})
    for make in (
        lambda: data.with_columns(before=col("x").previous("k")),
        lambda: data.group_by("k").agg(m=col("x").mean()),
        lambda: data.encode("k"),
        lambda: data.sort("x"),
    ):
        assert identity.digest(make()) == identity.digest(make())


def test_the_same_dataset_can_be_saved_and_joined_again(save, rows):
    data = save({"k": ["b", "a", "b", "c"], "x": [1, 2, 3, 4]}, chunk_size=1)
    kinds = data.categories("k")
    first = rows(kinds)
    assert rows(kinds) == first
    joined = rows(data.join(kinds, on="k"))
    number = {row["k"]: row for row in first}
    assert [{**row, "x": None} for row in joined] == [
        {"x": None, **number[k]} for k in ("b", "a", "b", "c")
    ]


# ------------------------------------------------------------------ 키


def test_numbers_of_keys_follow_their_first_row():
    keys = [pa.array(["b", None, "a", "b", None]), pa.array([1, 1, 1, 1, 2])]
    ids, count = number_keys(keys)
    assert (ids.tolist(), count) == ([0, 1, 2, 0, 3], 4)


def test_many_keys_do_not_overflow_their_numbers():
    """키가 두 열이면 번호끼리 곱한다. 32비트로 곱하면 첫 행과 마지막 행이 같은 번호가 된다."""
    left = np.arange(2**16 + 1)
    ids, count = number_keys([pa.array(left), pa.array(left % 2**16)])
    assert count == len(left) and (ids == left).all()


def test_line_up_keeps_the_order_inside_a_key():
    random = np.random.default_rng(0)
    keys = random.integers(0, 40, 3000)
    order, first = line_up([pa.array(keys)])
    order = np.asarray(order)
    assert sorted(order.tolist()) == list(range(3000))
    lined = keys[order]
    assert (lined[1:] != lined[:-1]).sum() == 39 and np.asarray(first).sum() == 40
    inside = lined[1:] == lined[:-1]
    assert (np.diff(order)[inside] > 0).all()


def test_both_zeros_are_one_key(save, rows):
    """파이썬, pandas, SQL과 같다. 반올림한 값으로 묶으면 -0.0이 흔하다."""
    data = save({"x": [-0.4, 0.3, -0.2, 1.2], "n": [1, 2, 3, 4]}, chunk_size=1)
    data = data.with_columns(r=col("x").round())
    assert rows(data.group_by("r").agg(n=gpp.count())) == [{"r": 0.0, "n": 3}, {"r": 1.0, "n": 1}]
    assert [row["n"] for row in rows(data.drop_duplicates("r"))] == [1, 4]
    assert [row["p"] for row in rows(data.with_columns(p=col("n").previous("r")))] == [
        None,
        1,
        2,
        None,
    ]


def test_every_nan_is_one_key(save, rows):
    """0/0으로 생긴 NaN과 파일에서 읽은 NaN은 부호 비트가 다를 수 있다."""
    nan = np.array([0x7FF8000000000000, 0xFFF8000000000000, 0x7FF8000000000001], np.uint64)
    data = save({"x": np.append(nan.view(np.float64), 1.0)}, chunk_size=1)
    assert [row["n"] for row in rows(data.group_by("x").agg(n=gpp.count()))] == [3, 1]
    assert len(rows(data.drop_duplicates("x"))) == 2


def test_every_kind_of_key_is_spread():
    """한 조각에 몰리면 RAM 상한이 소용없다."""
    ids = [uuid.UUID(int=i * 7) for i in range(4000)]
    column = pa.array([i.bytes for i in ids], pa.binary(16))
    kinds = [column, pa.ExtensionArray.from_storage(pa.uuid(), column)] if _has_uuid() else [column]
    kinds.append(pa.array([str(i) for i in ids]).dictionary_encode())
    for keys in kinds:
        found = row_hash([keys], len(keys))
        assert len(set(found.tolist())) == 4000
        assert (row_hash([keys.slice(9, 50)], 50) == found[9:59]).all()


def _has_uuid():
    return hasattr(pa, "uuid")


# ------------------------------------------------------------------ 정렬


def test_parts_are_cut_by_bytes_not_rows():
    """글의 길이로 정렬하면 긴 글이 한곳에 모인다. 행의 수로 나누면 그 구간만 아주 커진다."""
    text = ["짧은 글"] * 5000 + ["긴 글" * 2000] * 100
    table = pa.table({"n": [len(t) for t in text], "text": text})
    with Scratch() as scratch:
        runs = SortedRuns(scratch, 10**9)
        for first in range(0, len(table), 1700):
            runs.add(table.slice(first, 1700))
        at_once = 200_000
        sizes, rows = [], 0
        for _, part in runs.merged([("n", "ascending")], at_once):
            sizes.append(part.nbytes)
            rows += part.num_rows
    assert rows == len(table) and len(sizes) > 5
    # 한 줄이 약 14KB라서 구간마다 몇 줄은 넘칠 수 있다.
    assert max(sizes) < 3 * at_once


# ------------------------------------------------------------------ 묶기


def test_partial_results_do_not_pile_up(save, rows, monkeypatch):
    """작은 파일이 많을 때 중간 결과를 청크마다 다시 세면 시간이 청크 수의 제곱으로 는다."""
    monkeypatch.setattr(steps.GroupBy, "ROWS_AT_ONCE", 1)
    monkeypatch.setattr(steps.GroupBy, "MOST_PARTIALS", 10)
    counted, usual = [], Held.add
    monkeypatch.setattr(Held, "add", lambda self, table: counted.append(1) or usual(self, table))
    data = save({"k": list(range(5)) * 80, "x": [0.5] * 400}, chunk_size=1)
    got = rows(data.group_by("k").agg(s=col("x").sum()))
    assert got == [{"k": k, "s": 40.0} for k in range(5)]
    assert len(counted) < 1200


def test_sums_of_very_different_sizes_use_little_memory(save, rows, monkeypatch):
    """크기가 제각각인 소수는 자리가 많아서 행을 나눠 더한다. 답은 나누지 않은 것과 같다."""
    random = np.random.default_rng(1)
    values = random.normal(size=5000) * 10.0 ** random.integers(-300, 300, 5000)
    data = save({"k": random.integers(0, 60, 5000), "x": values})
    x = col("x")
    job = data.group_by("k").agg(s=x.sum(), m=x.mean(), d=x.std(), low=x.min())
    want = rows(job)
    pieces, usual = [], steps.GroupBy._aggregate

    def aggregate(self, keys, parts, exact=None):
        found = usual(self, keys, parts, exact)
        pieces.append(exact is not None)
        return found

    monkeypatch.setattr(steps.GroupBy, "_aggregate", aggregate)
    monkeypatch.setattr(steps.GroupBy, "MOST_FOR_SUMS", 40_000)
    assert repr(rows(job)) == repr(want)
    assert sum(pieces) > 4


@pytest.mark.parametrize("kind", [pa.int8(), pa.int32(), pa.uint32(), pa.int64()])
def test_integers_in_parts_whatever_their_width(kind):
    """32비트 정수를 52비트 밀면 0이 아니라 원래 값이 나온다. 행이 21억 개를 넘어야 쓰는 길이다."""
    values = pa.array([100, 5, None, 7], kind)
    parts = exact_sum.split_integers(values)
    parts = {name: pa.array([sum(p.drop_null().to_pylist())]) for name, p in parts.items()}
    whole, number, fits = exact_sum.join_integers(parts)
    assert (whole[0], number[0], bool(fits[0])) == (112, 112.0, True)


def test_one_value_is_evaluated_once(save, rows, monkeypatch):
    """합계, 평균, 표준편차, 가장 큰 값을 함께 구해도 재료는 한 번만 계산한다."""
    from gpuprep.steps import group_by

    asked, usual = [], group_by.evaluate_all

    def evaluate_all(exprs, batch):
        exprs = list(exprs)
        if "k" in batch.schema.names and "x" in batch.schema.names:
            asked.append(len(exprs))
        return usual(exprs, batch)

    data = save({"k": [1, 1, 2], "x": [1.0, 2.0, 5.0]})
    y = col("x") * 2 + 1
    job = data.group_by("k").agg(s=y.sum(), m=y.mean(), d=y.std(), top=y.max(), n=gpp.count())
    monkeypatch.setattr(group_by, "evaluate_all", evaluate_all)
    assert rows(job) == [
        {"k": 1, "s": 8.0, "m": 4.0, "d": 2**0.5, "top": 5.0, "n": 2},
        {"k": 2, "s": 11.0, "m": 11.0, "d": None, "top": 11.0, "n": 1},
    ]
    assert asked and set(asked) == {1}


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda d: d.group_by("k").agg(s=col("t").sum()), "to_int"),
        (lambda d: d.group_by("k").agg(s=col("t").mean()), "to_float"),
        (lambda d: d.agg(s=col("l").max()), "explode"),
        (lambda d: d.sort("o"), "꺼내서"),
        (lambda d: d.sort("l"), "꺼내서"),
    ],
)
def test_mistakes_say_how_to_fix(save, make, message):
    data = save({"k": [1], "t": ["3"], "l": [[1]], "o": [{"a": 1}]})
    with pytest.raises(gpp.ExpressionError, match=message):
        make(data)


def test_ram_never_promises_more_than_there_is(monkeypatch):
    monkeypatch.setattr("gpuprep.ram.available_ram", lambda: 1000 * MB)
    assert Ram(64_000 * MB).room == Ram(900 * MB).room
