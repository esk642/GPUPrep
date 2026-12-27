"""정렬과 표 합치기. 정답은 파이썬으로 한 행씩 따로 구한다."""

import functools
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col, sorted_runs, steps
from gpuprep.ram import Ram, Scratch


def table(rows, seed, kinds=30):
    random = np.random.default_rng(seed)

    def column(values, kind):
        return pa.array(values, kind, mask=random.random(rows) < 0.1)

    decimals = random.choice([1.5, -2.0, 0.0, -0.0, np.nan, np.inf, -np.inf, 1e-300], rows)
    words = np.array(["", "a", "ab", "나", "가", "zz" * 20], object)
    return pa.table(
        {
            "row": np.arange(rows),
            "number": column(random.integers(-kinds, kinds, rows), pa.int64()),
            "small": column(random.integers(0, 5, rows), pa.uint8()),
            "decimal": column(decimals, pa.float64()),
            "text": column(random.choice(words, rows), pa.string()),
            "flag": column(random.random(rows) < 0.5, pa.bool_()),
            "time": column(random.integers(0, 9, rows) * 10**15, pa.timestamp("ns", "UTC")),
        }
    )


@pytest.fixture
def save(tmp_path):
    def write(content, name="in"):
        path = tmp_path / f"{name}.parquet"
        pq.write_table(content, path, row_group_size=700)
        return path

    return write


# ------------------------------------------------------------------ 정렬


def compare(keys, descending):
    """값, NaN, 빈 값 순서. 같으면 0이라서 파이썬의 정렬이 원래 순서를 지킨다."""

    def place(value):
        if value is None:
            return 2
        return int(isinstance(value, float) and math.isnan(value))

    def by(left, right):
        for key in keys:
            a, b = left[key], right[key]
            if place(a) != place(b):
                return place(a) - place(b)
            if place(a) or a == b:
                continue
            if isinstance(a, str):
                a, b = a.encode(), b.encode()
            return -1 if (a < b) != (key in descending) else 1
        return 0

    return functools.cmp_to_key(by)


@pytest.mark.parametrize(
    ("keys", "descending"),
    [
        (["number"], []),
        (["number"], ["number"]),
        (["decimal"], []),
        (["decimal"], ["decimal"]),
        (["text", "small"], ["small"]),
        (["flag", "time", "text"], ["time"]),
        (["small", "decimal", "number"], ["small", "number"]),
    ],
)
@pytest.mark.parametrize("small_memory", [False, True])
def test_sort(save, rows, monkeypatch, keys, descending, small_memory):
    content = table(5000, seed=len(keys))
    if small_memory:
        make_runs_small(monkeypatch)
    data = gpp.read(save(content), chunk_size=20_000).sort(*keys, descending=descending)
    got = [row["row"] for row in rows(data)]
    want = sorted(content.to_pylist(), key=compare(keys, descending))
    assert got == [row["row"] for row in want]


def make_runs_small(monkeypatch):
    """묶음을 여럿 만들어 디스크에 쓰고 합치게 한다."""
    monkeypatch.setattr(steps.Sort, "RUN_BYTES", 30_000)
    monkeypatch.setattr(steps.Sort, "PART_BYTES", 10_000)
    monkeypatch.setattr(Ram, "room", 100_000)
    try:
        from gpuprep.gpu.sort import Sort
    except ImportError:
        return
    monkeypatch.setattr(Sort, "SHARE", 10**12)
    monkeypatch.setattr(Sort, "RUN_BYTES", 30_000)
    monkeypatch.setattr(Sort, "PART_BYTES", 10_000)


@pytest.mark.parametrize("number", [0, 1, 2, 77])
@pytest.mark.parametrize("rows_at_once", [1, 3, 10, 1000])
def test_parts_cover_every_row_once(number, rows_at_once):
    random = np.random.default_rng(number)
    step = steps.Sort(["x"])
    rows = pa.table({"x": random.integers(0, 6, number * 5), "row": np.arange(number * 5)})
    with Scratch() as scratch:
        runs = sorted_runs.SortedRuns(scratch, 10**9)
        first = 0
        for size in random.multinomial(len(rows), [0.05, 0.05, 0.6, 0.3]):
            runs.add(step._sorted(rows.slice(first, size)))
            first += size
        if not len(rows):
            return
        merged = [step._merged(part) for part in runs.parts(17 * rows_at_once, step.sort_keys)]
    assert pa.concat_tables(merged).equals(step._sorted(rows))
    assert max(map(len, merged)) <= 3 * rows_at_once + 8


def test_sort_leaves_nothing_behind(save, tmp_path, monkeypatch, device):
    make_runs_small(monkeypatch)
    used = []
    store = Scratch.store

    def watched(self, tables):
        used.append(self)
        return store(self, tables)

    monkeypatch.setattr(Scratch, "store", watched)
    path = save(table(5000, seed=1))
    gpp.read(path, chunk_size=20_000).sort("text").write(
        tmp_path / "out.parquet", progress=False, device=device
    )
    assert used
    assert sorted(p.name for p in tmp_path.iterdir()) == ["in.parquet", "out.parquet"]


def test_disk_problem_is_explained(save, tmp_path, monkeypatch, device):
    make_runs_small(monkeypatch)
    monkeypatch.setattr(
        pa.ipc, "new_file", lambda *_: (_ for _ in ()).throw(OSError("No space left"))
    )
    data = gpp.read(save(table(5000, seed=1)), chunk_size=20_000).sort("text")
    with pytest.raises(gpp.GPUPrepError, match="디스크를 비우거나"):
        data.write(tmp_path / "out.parquet", progress=False, device=device)
    assert [p.name for p in tmp_path.iterdir()] == ["in.parquet"]


def test_sort_an_empty_result(save, rows):
    data = gpp.read(save(table(50, seed=1)))
    assert rows(data.filter(col("row") < 0).sort("text")) == []


def test_steps_after_a_sort(save, rows):
    content = table(3000, seed=4)
    data = gpp.read(save(content), chunk_size=20_000).sort("number", descending=True)
    data = data.filter(col("number") > 0).with_columns(before=col("row").previous("small"))
    got = rows(data.select("row", "before"))
    want = sorted(content.to_pylist(), key=compare(["number"], ["number"]))
    last, expected = {}, []
    for row in want:
        if row["number"] is not None and row["number"] > 0:
            expected.append({"row": row["row"], "before": last.get(row["small"])})
            last[row["small"]] = row["row"]
    assert got == expected


def test_sort_mistakes(save):
    lists = pa.table({"a": [[1], [2]], "b": [1, 2]})
    data = gpp.read(save(lists))
    with pytest.raises(gpp.UnknownColumnError):
        data.sort("c")
    with pytest.raises(gpp.ExpressionError, match="descending"):
        data.sort("b", descending=["a"])
    with pytest.raises(gpp.ExpressionError, match="목록이나 객체"):
        data.sort("a")
    with pytest.raises(gpp.ExpressionError, match="하나 이상"):
        data.sort()


# ------------------------------------------------------------------ 합치기


def pairs(left, right, on, how):
    found = {}
    for row in right:
        key = tuple(row[name] for name in on)
        if None not in key:
            found.setdefault(key, []).append(row)
    nothing = [dict.fromkeys(right[0])] if how == "left" and right else []
    for row in left:
        for other in found.get(tuple(row[name] for name in on), nothing):
            yield {**other, **row}


def right_table(rows, seed, kinds=30):
    content = table(rows, seed, kinds).select(["row", "number", "small", "text", "time", "decimal"])
    content = content.set_column(1, "number", content["number"].cast(pa.int16()))
    return content.rename_columns(["at", "number", "small", "text", "time", "value"])


def plain(rows):
    """NaN은 자신과도 다르므로 글자로 바꿔 견준다."""
    return [{key: repr(value) for key, value in sorted(row.items())} for row in rows]


@pytest.mark.parametrize("on", [["number"], ["text", "small"], ["time", "number"]])
@pytest.mark.parametrize("how", ["inner", "left"])
@pytest.mark.parametrize("where", ["together", "right_in_ram", "little_by_little"])
def test_join(save, rows, monkeypatch, device, on, how, where):
    if where == "little_by_little":
        monkeypatch.setattr(steps.Join, "ROWS_AT_ONCE", 100)
        monkeypatch.setattr(steps.Join, "BYTES_AT_ONCE", 1)
    if device == "gpu":
        from gpuprep.gpu import join

        if where == "right_in_ram":
            monkeypatch.setattr(join.Join, "SHARE", 10**12)
        if where == "little_by_little":
            monkeypatch.setattr(join, "MOST_ROWS", 300)
    left, right = table(1500, seed=2).drop(["decimal"]), right_table(200, seed=3)
    others = [name for name in ("number", "small", "text", "time") if name not in on]
    right = right.drop(others)
    data = gpp.read(save(left), chunk_size=20_000).join(gpp.read(save(right, "right")), on, how)
    want = list(pairs(left.to_pylist(), right.to_pylist(), on, how))
    assert len(want) > 100
    assert plain(rows(data)) == plain(want)


@pytest.mark.parametrize("how", ["inner", "left"])
def test_join_with_an_empty_side(save, rows, how):
    left, right = table(40, seed=1), right_table(20, seed=1).select(["number", "at"])
    a, b = gpp.read(save(left)), gpp.read(save(right, "right"))
    got = rows(a.join(b.filter(col("at") < 0), "number", how))
    assert [row["row"] for row in got] == (list(range(40)) if how == "left" else [])
    assert all(row["at"] is None for row in got)
    assert rows(a.filter(col("row") < 0).join(b, "number", how)) == []


def test_join_reads_only_what_it_needs(save, rows):
    left, right = table(300, seed=1), right_table(50, seed=2).select(["number", "at", "value"])
    joined = gpp.read(save(left)).join(gpp.read(save(right, "right")), "number").select("at")
    [step] = [s for s in joined._plan.steps if isinstance(s, steps.Join)]
    assert step.other._plan.columns == {"number", "at"}
    assert joined._plan.columns == {"number"}
    want = [row["at"] for row in pairs(left.to_pylist(), right.to_pylist(), ["number"], "inner")]
    assert [row["at"] for row in rows(joined)] == want


def test_join_a_processed_table_twice(save, rows):
    left = table(500, seed=1)
    data = gpp.read(save(left), chunk_size=20_000)
    totals = data.group_by("small").agg(total=gpp.count()).sort("total")
    names = data.group_by("text").agg(first=col("row").min())
    got = rows(data.join(totals, "small").join(names, on="text").select("row", "total", "first"))
    content = left.to_pylist()
    want = []
    for row in content:
        if row["small"] is None or row["text"] is None:
            continue
        same = [other["row"] for other in content if other["text"] == row["text"]]
        total = sum(other["small"] == row["small"] for other in content)
        want.append({"row": row["row"], "total": total, "first": min(same)})
    assert got == want


def test_join_mistakes(save):
    left = gpp.read(save(table(10, seed=1)))
    right = gpp.read(save(right_table(10, seed=1), "right"))
    with pytest.raises(gpp.ExpressionError, match=r"other_small=col\(\"small\"\)"):
        left.join(right, "number")
    with pytest.raises(gpp.UnknownColumnError):
        left.join(right, "numbr")
    with pytest.raises(gpp.UnknownColumnError):
        left.join(right, "at")
    with pytest.raises(gpp.ExpressionError, match="소수"):
        left.join(right.select("number", decimal="value"), "decimal")
    with pytest.raises(gpp.ExpressionError, match="자료형"):
        left.join(right.select("at", number=col("text")), "number")
    with pytest.raises(gpp.ExpressionError, match="inner"):
        left.join(right, "number", how="outer")
    with pytest.raises(gpp.ExpressionError, match="read"):
        left.join("right.parquet", "number")


@pytest.mark.parametrize("chunk_size", [1, 3000, 10**6])
def test_chunk_size_does_not_change_the_result(save, tmp_path, device, chunk_size):
    left, right = save(table(2100, seed=1)), save(right_table(90, seed=2), "right")

    def run(size, where):
        other = gpp.read(right, chunk_size=size).select("number", "at")
        data = gpp.read(left, chunk_size=size).join(other, "number", "left").sort("text", "at")
        data.write(tmp_path / "out.parquet", progress=False, overwrite=True, device=where)
        return pq.read_table(tmp_path / "out.parquet")

    got, want = run(chunk_size, device), run(None, "cpu")
    assert str(got.to_pydict()) == str(want.to_pydict())
