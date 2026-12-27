"""RAM 상한. 자기 몫을 넘은 단계가 디스크를 빌려 써도 결과가 같은지."""

import decimal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import has_gpu
from test_sort_and_join import table

import gpuprep as gpp
from gpuprep import col, ram, sorted_runs, steps
from gpuprep.ram import Ram, Scratch, _free_in_groups, cost
from gpuprep.scattered import BITS, Scattered, parts, row_hash

MB = 1024 * 1024


@pytest.fixture
def files(tmp_path):
    left = table(6000, seed=1, kinds=700).drop(["decimal"])
    left = left.append_column("price", pa.array(np.random.default_rng(0).normal(size=6000) * 1e6))
    right = table(900, seed=2, kinds=700).select(["row", "number", "text"])
    right = right.rename_columns(["at", "number", "word"])
    folder = tmp_path / "files"
    folder.mkdir()
    for name, content in (("left", left), ("right", right)):
        pq.write_table(content, folder / f"{name}.parquet", row_group_size=500)
    return folder


@pytest.fixture
def stored(monkeypatch):
    """디스크에 표를 적은 횟수."""
    calls = []
    store = Scratch.store

    def watched(self, tables):
        calls.append(len(tables))
        return store(self, tables)

    monkeypatch.setattr(Scratch, "store", watched)
    return calls


def jobs(folder):
    data = gpp.read(folder / "left.parquet", chunk_size=20_000)
    other = gpp.read(folder / "right.parquet", chunk_size=5_000)
    # 소수 합계는 자리마다 열이 따로 있어서 청크마다 중간 결과의 열이 다르다.
    totals = {"n": gpp.count(), "mean": col("price").mean(), "last": col("text").max()}
    yield data.group_by("number", "text").agg(**totals)
    yield data.group_by("number").agg(**totals).filter(col("n") > 2).select("mean", "number")
    yield data.with_columns(
        a=col("price").previous("number"),
        b=col("text").latest("number"),
        c=col("row").previous("text", "small") - col("row"),
    )
    yield data.join(other, on="number")
    yield data.join(other, on="number", how="left").select("row", "at")
    yield data.join(other.filter(col("at") < 0), on="number", how="left")
    yield (
        data.join(other.group_by("number").agg(at=col("at").max()), on="number", how="left")
        .with_columns(before=col("at").previous("text"))
        .group_by("number", "before")
        .agg(n=gpp.count())
        .sort("n", descending=True)
    )


@pytest.mark.parametrize("number", range(7))
@pytest.mark.parametrize("room", [30_000, 100_000, 400_000])
def test_disk_gives_the_same_result(files, tmp_path, monkeypatch, stored, device, number, room):
    dataset = list(jobs(files))[number]
    dataset.write(tmp_path / "want.parquet", progress=False, device="cpu")
    assert not stored
    monkeypatch.setattr(Ram, "room", room)
    if device == "gpu":
        run_out_of_vram(monkeypatch)
    dataset.write(tmp_path / "got.parquet", progress=False, device=device)
    # 5번은 붙일 표가 비어 있어서 디스크를 쓸 일이 없다.
    assert stored or room > 30_000 or number == 5
    want, got = (pq.read_table(tmp_path / f"{name}.parquet") for name in ("want", "got"))
    assert got.schema == want.schema
    assert got.equals(want)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["files", "got.parquet", "want.parquet"]


def run_out_of_vram(monkeypatch):
    """GPU 단계가 곧바로 CPU에 넘기게 한다."""
    from gpuprep.gpu import join
    from gpuprep.gpu import steps as gpu_steps

    monkeypatch.setattr(join.Join, "SHARE", 10**12)
    monkeypatch.setattr(gpu_steps.Remember, "SHARE", 10**12)
    monkeypatch.setattr(steps.GroupBy, "MIN_ROWS_TO_MERGE", 1000)
    merge = gpu_steps.GroupBy._merge

    def full(self, partials):
        if len(partials) > 1:
            raise MemoryError
        return merge(self, partials)

    monkeypatch.setattr(gpu_steps.GroupBy, "_merge", full)


@pytest.mark.skipif(not has_gpu(), reason="쓸 수 있는 NVIDIA GPU나 CuPy가 없음")
@pytest.mark.parametrize("works", [0, 1, 4])
def test_remembering_goes_on_when_vram_runs_out(files, tmp_path, monkeypatch, works):
    from gpuprep.gpu import steps as gpu_steps

    dataset = list(jobs(files))[2]
    dataset.write(tmp_path / "want.parquet", progress=False, device="cpu")
    add, done = gpu_steps.Remember._add, []

    def full(self, table, memory):
        # 처음 몇 번은 되고, 그 뒤로는 큰 표만 실패해 나누다가 결국 하나도 안 된다.
        if table.num_rows and len(done) >= works and (table.num_rows > 100 or len(done) > works):
            raise MemoryError
        done.extend([1] * bool(table.num_rows))
        return add(self, table, memory)

    monkeypatch.setattr(gpu_steps.Remember, "_add", full)
    dataset.write(tmp_path / "got.parquet", progress=False, device="gpu")
    assert pq.read_table(tmp_path / "got.parquet").equals(pq.read_table(tmp_path / "want.parquet"))


@pytest.mark.parametrize("number", [0, 2, 3])
def test_an_error_while_saving_stops_the_rest(files, tmp_path, monkeypatch, number):
    """입력을 다 읽은 뒤라도 남은 조각을 끝까지 처리하고 나서야 멈추면 안 된다."""
    from gpuprep.formats.parquet.writer import ParquetWriter

    monkeypatch.setattr(Ram, "room", 30_000)
    parts = []
    merge = sorted_runs.merge
    monkeypatch.setattr(sorted_runs, "merge", lambda *a: parts.append(1) or merge(*a))
    dataset = list(jobs(files))[number]
    dataset.write(tmp_path / "whole.parquet", progress=False, device="cpu")
    whole, parts[:] = len(parts), []

    def broken(self, batch):
        if parts:
            raise RuntimeError("일부러 낸 오류")

    monkeypatch.setattr(ParquetWriter, "write", broken)
    with pytest.raises(RuntimeError, match="일부러"):
        dataset.write(tmp_path / "a.parquet", progress=False, device="cpu")
    assert len(parts) < whole / 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["files", "whole.parquet"]


def test_a_limit_too_small_to_start(files, tmp_path, device):
    data = gpp.read(files / "left.parquet")
    with pytest.raises(gpp.GPUPrepError, match='ram="[0-9]+MB"'):
        data.write(tmp_path / "a.parquet", progress=False, device=device, ram="100MB")
    with pytest.raises(ValueError, match="ram은"):
        data.write(tmp_path / "a.parquet", progress=False, device=device, ram="많이")
    assert not list(tmp_path.glob("a*"))


def test_the_smallest_limit_in_the_message_works(files, tmp_path, device):
    data = gpp.read(files / "left.parquet")
    with pytest.raises(gpp.GPUPrepError) as error:
        data.write(tmp_path / "a.parquet", progress=False, device=device, ram=1)
    smallest = str(error.value).split('ram="')[1].split('"')[0]
    data.write(tmp_path / "a.parquet", progress=False, device=device, ram=smallest)


def test_auto_uses_cpu_when_ram_is_too_small_for_gpu(files, tmp_path, monkeypatch, capfd):
    monkeypatch.setattr("gpuprep.engine.USAGE.is_worth", lambda size: True)
    gpp.read(files / "left.parquet").write(tmp_path / "a.parquet", ram="700MB")
    assert "CPU)" in "".join(capfd.readouterr())


def test_shares(monkeypatch):
    monkeypatch.setattr(ram, "available_ram", lambda: 16384 * MB)
    whole, half = Ram(8192 * MB), Ram(8192 * MB, holders=2)
    assert whole.chunk_size == 64 * MB and whole.room == 2 * half.room
    assert Ram(960 * MB).chunk_size == 20 * MB
    assert Ram(960 * MB, chunk_size=5).chunk_size == 5
    # 실제로 비어 있는 것보다 큰 상한은 그대로 믿지 않는다.
    monkeypatch.setattr(ram, "available_ram", lambda: 1000 * MB)
    assert Ram(64_000 * MB).chunk_size == Ram(900 * MB).chunk_size


# ------------------------------------------------------------------ 조각으로 나누기


def test_hash_does_not_depend_on_where_the_row_is():
    content = table(3000, seed=3)
    numbers = [None if i % 7 == 0 else decimal.Decimal(i % 50) for i in range(3000)]
    content = content.append_column("exact", pa.array(numbers, pa.decimal128(30, 2)))
    for name in content.column_names:
        column = content[name].combine_chunks()
        whole = row_hash([column], 3000)
        for first, last in ((0, 1), (1, 40), (993, 3000), (5, 5)):
            piece = column.slice(first, last - first)
            assert (row_hash([piece], last - first) == whole[first:last]).all()
        # 빈 값 자리에 남아 있는 값에 영향을 받지 않고, 다른 값은 다른 해시가 된다.
        # 0.0과 -0.0은 같은 키다.
        shown = [repr(v).replace("-0.0", "0.0") for v in column.to_pylist()]
        by_hash = dict(zip(whole.tolist(), shown, strict=True))
        assert len(by_hash) == len(set(shown))
        assert [by_hash[h] for h in whole.tolist()] == shown


def test_keys_are_spread_evenly():
    for step in (1, 64, 1 << 32):
        numbers = pa.array(np.arange(100_000) * step)
        parts = np.bincount(
            (row_hash([numbers], 100_000) >> np.uint64(64 - BITS)).astype(np.int64), minlength=64
        )
        assert parts.min() > 1200 and parts.max() < 1950


@pytest.mark.parametrize("limit", [0, 5_000, 10**9])
def test_parts_keep_the_order(limit):
    content = table(4000, seed=5)
    with Scratch() as scratch:
        scattered = Scattered(scratch, limit, lambda t: [t["number"], t["text"]])
        for first in range(0, 4000, 333):
            scattered.add(content.slice(first, 333))
        found = parts([scattered], 10**9, scratch)
        found = [pa.concat_tables(tables) for _, [tables] in found if tables]
        rows = [part["row"].to_numpy() for part in found]
        keys = [{(r["number"], r["text"]) for r in part.to_pylist()} for part in found]
    assert all((np.diff(part) > 0).all() for part in rows)
    assert sorted(np.concatenate(rows)) == list(range(4000))
    assert sum(map(len, keys)) == len(set().union(*keys))


@pytest.mark.parametrize("limit", [5_000, 10**9])
def test_large_parts_are_split_again(limit):
    """키가 많은 조각은 다시 나누고, 키 하나에 몰린 조각은 나눠도 소용없으니 그대로 둔다."""
    keys = np.random.default_rng(0).permutation(np.r_[np.arange(40_000), np.full(60_000, -1)])
    left = pa.table({"key": keys, "row": np.arange(100_000)})
    right = pa.table({"key": np.arange(39_999, -1, -1)})
    room = cost(right) // 500
    with Scratch() as scratch:
        stores = [Scattered(scratch, limit, lambda t: [t["key"]]) for _ in range(2)]
        for store, content in zip(stores, (left, right), strict=True):
            for first in range(0, len(content), 7001):
                store.add(content.slice(first, 7001))
        seen = []
        for _, (mine, theirs) in parts(stores, room, scratch):
            assert sum(map(cost, theirs)) <= room
            if theirs:
                rows = pa.concat_tables(mine)
                assert (np.diff(rows["row"].to_numpy()) > 0).all()
                wanted = set(pa.concat_tables(theirs)["key"].to_pylist())
                assert wanted == set(rows["key"].to_pylist()) - {-1}
                seen += wanted
        assert sorted(seen) == list(range(40_000))

        lopsided = Scattered(scratch, limit, lambda t: [t["key"]])
        lopsided.add(left)
        sizes = [sum(map(len, tables)) for _, [tables] in parts([lopsided], room, scratch)]
        assert sum(sizes) == 100_000 and max(sizes) >= 60_000


def test_limits_of_containers(tmp_path):
    """도커 등이 정해 둔 상한 안에서 남은 양을 안다. cgroup v1과 v2를 흉내 낸다."""

    def write(folder, **files):
        folder.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (folder / f"memory.{name}").write_text(text)

    def free(place):
        (tmp_path / "own").write_text(place)
        return list(_free_in_groups(tmp_path, tmp_path / "own"))

    stat = "anon 5\ninactive_file 200\nactive_file 100\n"
    write(tmp_path / "a", max="1000\n", current="700\n", stat=stat)
    write(tmp_path / "a/b", max="max\n", current="700\n", stat=stat)
    write(tmp_path / "a/c", max="500\n", current="650\n", stat=stat)
    assert free("0::/a/b\n") == [600]
    assert free("0::/a/c\n") == [150, 600]
    assert free("0::/elsewhere\n") == []
    old = {"limit_in_bytes": "900", "usage_in_bytes": "400", "stat": "total_inactive_file 50\n"}
    write(tmp_path / "memory", **old)
    # 컨테이너 안에서는 바깥 이름이 보이지만 그 폴더는 없다.
    assert free("5:cpu:/x\n4:memory:/docker/abc\n") == [550]


def test_no_limit_is_never_too_small(monkeypatch):
    monkeypatch.setattr("gpuprep.ram.available_ram", lambda: 700 * MB)
    ram = Ram()
    assert not ram.is_enough_for("gpu")
    ram.use("gpu")
    assert ram.chunk_size == 8 * MB


def test_remembered_text_never_outgrows_arrow(files, tmp_path, monkeypatch):
    """RAM이 넉넉해도 글자 열 하나가 2GB를 넘기 전에 키마다 나눈다."""
    dataset = list(jobs(files))[2]
    dataset.write(tmp_path / "want.parquet", progress=False, device="cpu")
    split = []
    by_parts = steps.Remember._on_disk
    monkeypatch.setattr(ram.Held, "MOST_TEXT", 1000)
    monkeypatch.setattr(
        steps.Remember, "_on_disk", lambda *args: split.append(1) or by_parts(*args)
    )
    dataset.write(tmp_path / "got.parquet", progress=False, device="cpu")
    assert split
    assert pq.read_table(tmp_path / "got.parquet").equals(pq.read_table(tmp_path / "want.parquet"))
