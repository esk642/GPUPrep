"""무작위 데이터에서 GPU 단계가 CPU 단계와 같은 값을 내는지."""

from datetime import datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from capture import random_traffic
from conftest import has_gpu

import gpuprep as gpp
from gpuprep import steps
from gpuprep.expr import as_expr
from gpuprep.ram import Ram

pytestmark = pytest.mark.skipif(not has_gpu(), reason="쓸 수 있는 NVIDIA GPU나 CuPy가 없음")

col = gpp.col


def random_batch(rows, seed, nulls=0.2):
    random = np.random.default_rng(seed)

    def column(values, kind):
        return pa.array(values, kind, mask=random.random(rows) < nulls)

    texts = np.array(["", "a", "TCP", "UDP", "한글", "zz" * 40], object)
    blobs = np.array([b"", b"\x00", b"\xff\xfe", b"abc", b"\x80" * 30], object)
    special = np.array([np.nan, np.inf, -np.inf, 0.0, 5e-324, 1e308], float)
    decimals = random.normal(size=rows) * 10.0 ** random.integers(-20, 20, rows)
    odd = random.random(rows) < 0.05
    decimals[odd] = random.choice(special, odd.sum())
    return pa.record_batch(
        {
            "i": column(random.integers(-1000, 1000, rows), pa.int64()),
            "big": column(random.integers(-(2**62), 2**62, rows), pa.int64()),
            "small": column(random.integers(0, 65536, rows), pa.uint16()),
            "key": column(random.integers(0, 40, rows), pa.uint16()),
            "f": column(decimals, pa.float64()),
            "ok": column(random.random(rows) < 0.5, pa.bool_()),
            "s": column(random.choice(texts, rows), pa.string()),
            "b": column(random.choice(blobs, rows), pa.binary()),
            "t": column(random.integers(0, 2 * 10**18, rows), pa.timestamp("ns", "UTC")),
            "t2": column(random.integers(0, 2 * 10**18, rows), pa.timestamp("ns", "UTC")),
        }
    )


@pytest.fixture
def memory():
    from gpuprep.gpu.memory import GpuMemory

    with GpuMemory() as memory:
        yield memory


def run_both(step, batches, memory):
    from gpuprep.gpu.steps import ON_GPU
    from gpuprep.gpu.table import GpuTable

    cpu = pa.Table.from_batches(step.run(iter(batches)))
    on_gpu = ON_GPU[type(step)](step, memory)
    tables = on_gpu.run(GpuTable.from_arrow(batch) for batch in batches)
    gpu = pa.Table.from_batches([batch for table in tables for batch in table.to_batches()])
    return cpu, gpu


def assert_same(cpu, gpu):
    assert gpu.schema == cpu.schema
    assert len(gpu) == len(cpu)
    for name in cpu.column_names:
        left, right = cpu[name].combine_chunks(), gpu[name].combine_chunks()
        assert left.is_null().equals(right.is_null()), name
        if pa.types.is_floating(left.type):
            left, right = (x.drop_null().to_numpy() for x in (left, right))
            assert np.array_equal(left, right, equal_nan=True), name
        else:
            assert left.equals(right), name


NOW = datetime(2001, 9, 9, tzinfo=timezone.utc)
EXPRESSIONS = {
    "integer": (col("i") + col("small")) * 3 - col("key"),
    "divide": col("i") / col("key"),
    "divide_float": col("f") / col("f"),
    "float": col("f") * col("i") - 0.5,
    "bool_number": col("ok") + col("i"),
    "seconds": col("t") - col("t2"),
    "seconds_constant": col("t") - NOW,
    "time": (col("t") > col("t2")) | (col("t") <= NOW),
    "text": (col("s") == "한글") | (col("s") > "TCP"),
    "text_columns": col("s") != col("s"),
    "blob": (col("b") == b"\xff\xfe") | (col("b") < b"\x80"),
    "blob_text": col("b") == "abc",
    "mixed_compare": (col("small") > -1) & (col("i") < col("f")),
    "integer_float_constant": col("small") >= 1000.5,
    "logic": ~(col("ok") & (col("i") > 0)) | (col("f") < 0),
    "logic_constant": col("ok") | True,
    "bool_compare": col("ok") == True,  # noqa: E712
    "null": col("f").is_null() | ~col("b").is_null(),
    "bits": (col("i") & 12) | col("small"),
    "size": col("b").size() + col("s").size(),
    "bytes": col("b").uint(0, 2) - col("s").uint(1, 3, order="little"),
    "when": gpp.when(col("ok"), col("i"), col("small")),
    "when_null": gpp.when(col("i") > 0, col("s")),
    "when_text": gpp.when(col("ok"), col("s"), "없음"),
    "when_blob": gpp.when(col("ok"), col("b")),
    "when_mixed": gpp.when(col("ok"), col("i"), col("f")),
    "when_time": gpp.when(col("ok"), col("t"), NOW),
    "when_constant": gpp.when(col("i") > 5, 1, 0),
    "constant": as_expr(7) + 1,
    "constant_text": as_expr("같은 값"),
    "constant_blob": as_expr(b"\xff"),
}


@pytest.mark.parametrize("rows", [0, 1, 3000])
def test_expressions(memory, rows):
    batches = [random_batch(rows, seed=rows), random_batch(rows // 2, seed=5)]
    assert_same(*run_both(steps.Select(EXPRESSIONS), batches, memory))
    assert_same(*run_both(steps.WithColumns({"i": col("i") * 2, "new": col("s")}), batches, memory))


@pytest.mark.parametrize(
    "name", ["time", "text", "blob", "mixed_compare", "logic", "null", "logic_constant"]
)
def test_filter(memory, name):
    batches = [random_batch(3000, seed=3), random_batch(0, seed=0), random_batch(100, seed=4)]
    assert_same(*run_both(steps.Filter(EXPRESSIONS[name]), batches, memory))


@pytest.mark.parametrize("keys", [("key",), ("s", "key"), ("b", "ok"), ("t",)])
def test_remember(memory, keys):
    windows = [
        getattr(col(name), kind)(*keys) for name in "ifstb" for kind in ("previous", "latest")
    ]
    windows.append(col("small").latest("key"))
    step = steps.Remember({repr(window): window for window in windows})
    batches = [random_batch(n, seed=n) for n in (0, 2000, 1, 0, 900)]
    cpu, gpu = run_both(step, batches, memory)
    assert_same(cpu, gpu)
    whole = pa.Table.from_batches(batches).combine_chunks().to_batches()
    assert_same(pa.Table.from_batches(step.run(iter(whole))), gpu)


AGGREGATES = {
    "n": gpp.count(),
    "total": col("i").sum(),
    "ports": col("small").sum(),
    "yes": col("ok").sum(),
    "average": col("small").mean(),
    "float_total": col("f").sum(),
    "scaled": (col("i") / 1500).mean(),
    "float_average": col("f").mean(),
    "low": col("f").min(),
    "high": col("f").max(),
    "first": col("t").min(),
    "duration": col("t").max() - col("t").min(),
    "smallest_port": col("small").min(),
    "last_text": col("s").max(),
    "first_blob": col("b").min(),
    "any": col("ok").max(),
    "spread": col("i").max() - col("i").min(),
}


@pytest.mark.parametrize("keys", [["key"], ["s", "key"], ["b", "ok"], ["t"]])
@pytest.mark.parametrize("merge_at", [1, 10**9])
def test_group_by(memory, monkeypatch, keys, merge_at):
    monkeypatch.setattr(steps.GroupBy, "MIN_ROWS_TO_MERGE", merge_at)
    batches = [random_batch(n, seed=n) for n in (2000, 0, 1, 700)]
    # NaN만 있는 그룹과 빈 값만 있는 그룹
    batches.append(
        batches[0].slice(0, 5).set_column(4, "f", pa.array([np.nan, np.nan, None, None, None]))
    )
    exprs = {name: expr for name, expr in AGGREGATES.items()}
    assert_same(*run_both(steps.GroupBy(keys, exprs), batches, memory))


def test_group_by_an_empty_table(memory):
    assert_same(*run_both(steps.GroupBy(["s"], AGGREGATES), [random_batch(0, seed=0)], memory))


@pytest.mark.parametrize(
    "expr",
    [col("big") * 4, col("big") + col("big") + col("big"), 0 - col("big") * 3],
)
def test_same_errors(memory, expr):
    from gpuprep.gpu.steps import ON_GPU
    from gpuprep.gpu.table import GpuTable

    step, batch = steps.Select({"x": expr}), random_batch(500, seed=1)
    with pytest.raises(gpp.ExpressionError) as cpu:
        list(step.run(iter([batch])))
    with pytest.raises(gpp.ExpressionError) as gpu:
        list(ON_GPU[steps.Select](step, memory).run(iter([GpuTable.from_arrow(batch)])))
    # 여러 행이 넘칠 때 어느 행을 먼저 말하는지는 다를 수 있다.
    assert str(gpu.value)[:60] == str(cpu.value)[:60]


def test_overflow_under_an_empty_value_is_not_an_error(memory):
    values = pa.array([2**62, 1, 5], mask=np.array([True, False, False]))
    batch = pa.record_batch({"x": values})
    assert_same(*run_both(steps.Select({"x": col("x") * 4}), [batch], memory))


# ------------------------------------------------------------------ 파일에서 파일까지


@pytest.fixture
def both(tmp_path):
    def write(dataset):
        tables = []
        for device in ("cpu", "gpu"):
            path = tmp_path / f"{device}.parquet"
            dataset.write(path, progress=False, overwrite=True, device=device)
            tables.append(pq.read_table(path))
        return tables

    return write


def engine_for(dataset):
    from gpuprep.engine import open_engine

    ram = Ram(chunk_size=dataset._chunk_size)
    return open_engine("gpu", dataset._reader, dataset._plan.columns, dataset._plan.steps, ram)


FLOW = ("src_ip", "dst_ip", "src_port", "dst_port", "protocol")


def pipelines(data):
    yield data, True
    yield data.filter(col("protocol") == "TCP").select("timestamp", "src_ip", "payload"), True
    yield data.filter(col("length") < 0), True
    yield data.select("payload", x=col("length") / 1500, ok=col("src_port") > 100), True
    flows = data.group_by(*FLOW).agg(
        n=gpp.count(), mean=(col("length") / 1500).mean(), time=col("timestamp").max()
    )
    yield flows, True
    yield flows.filter(col("n") > 1).group_by("protocol").agg(m=col("mean").mean()), True
    # 부호 없는 64비트 정수의 계산과 소수로 묶기는 CPU가 이어받는다.
    ports = data.group_by("protocol").agg(p=col("src_port").sum())
    yield ports.with_columns(p=col("p") + 1), False
    yield data.with_columns(x=col("length") / 7).group_by("x").agg(n=gpp.count()), False


@pytest.mark.parametrize("number", range(8))
def test_whole_pipeline(pcap, both, number):
    dataset, stays_on_gpu = list(pipelines(pcap(random_traffic(3000), chunk_size=100_000)))[number]
    assert_same(*both(dataset))
    with engine_for(dataset) as engine:
        assert engine.device == ("GPU" if stays_on_gpu else "GPU + CPU")


def test_csv_is_the_same(pcap, tmp_path):
    data = pcap(random_traffic(3000)).select("src_ip", x=col("length") / 7)
    for device in ("cpu", "gpu"):
        data.write(tmp_path / f"{device}.csv", progress=False, device=device)
    assert (tmp_path / "cpu.csv").read_bytes() == (tmp_path / "gpu.csv").read_bytes()


# ------------------------------------------------------------------ VRAM이 모자랄 때


@pytest.fixture
def limit_memory(monkeypatch):
    """비어 있는 VRAM이 이것뿐인 것처럼 만든다. 실제로 그 이상 쓰면 할당이 실패한다."""
    from gpuprep.gpu import memory

    def limit(size):
        monkeypatch.setattr(memory, "free_bytes", lambda: size)

    return limit


@pytest.mark.parametrize("number", [0, 1, 4, 5])
@pytest.mark.parametrize("size", [1_500_000, 3_000_000])
def test_too_little_memory_gives_the_same_result(pcap, tmp_path, limit_memory, number, size):
    dataset = list(pipelines(pcap(random_traffic(12_000), chunk_size=1_000_000)))[number][0]
    dataset.write(tmp_path / "cpu.parquet", progress=False, device="cpu")
    limit_memory(size)
    dataset.write(tmp_path / "gpu.parquet", progress=False, device="gpu")
    assert_same(pq.read_table(tmp_path / "cpu.parquet"), pq.read_table(tmp_path / "gpu.parquet"))


@pytest.mark.parametrize("number", range(6))
def test_gathering_does_not_change_the_result(pcap, tmp_path, monkeypatch, number):
    """chunk_size를 정하지 않으면 GPU 안에서 여러 청크를 모아 계산한다."""
    from gpuprep.gpu import engine

    monkeypatch.setattr(Ram, "chunk_size", 100_000)
    joined = []
    concat = engine.GpuTable.concat.__func__
    monkeypatch.setattr(
        engine.GpuTable,
        "concat",
        classmethod(lambda cls, tables: joined.append(len(tables)) or concat(cls, tables)),
    )
    dataset = list(pipelines(pcap(random_traffic(6000))))[number][0]
    for device in ("cpu", "gpu"):
        dataset.write(tmp_path / f"{device}.parquet", progress=False, device=device)
    assert max(joined) > 1
    assert_same(pq.read_table(tmp_path / "cpu.parquet"), pq.read_table(tmp_path / "gpu.parquet"))


def test_every_kind_of_memory_error_splits_the_work(memory):
    """libcudf는 메모리 부족을 RuntimeError로 알릴 때가 있다. 다른 오류는 그대로 나가야 한다."""

    def work(first, last):
        if last - first > 30:
            raise RuntimeError("CUDA error at: gather.cuh:314: 2 cudaErrorMemoryAllocation")
        return first, last

    pieces = list(memory.job().fit(100, work, 100))
    assert pieces == [(0, 25), (25, 50), (50, 75), (75, 100)]

    def broken(first, last):
        raise RuntimeError("다른 문제")

    with pytest.raises(RuntimeError, match="다른 문제"):
        list(memory.job().fit(100, broken, 100))


def test_far_too_little_memory(pcap, tmp_path, limit_memory):
    data = pcap(random_traffic(1000))
    limit_memory(20_000)
    with pytest.raises(gpp.GpuError, match='device="cpu"'):
        data.write(tmp_path / "out.parquet", progress=False, device="gpu")
    assert not list(tmp_path.glob("out*"))


def test_memory_settings_are_restored(pcap, tmp_path):
    import cupy
    import rmm

    before = rmm.mr.get_current_device_resource(), cupy.cuda.get_allocator()
    data = pcap(random_traffic(1000))
    data.write(tmp_path / "out.parquet", progress=False, device="gpu")
    with pytest.raises(gpp.ExpressionError):
        data.select(x=col("length") * 2**62).write(
            tmp_path / "bad.parquet", progress=False, device="gpu"
        )
    assert rmm.mr.get_current_device_resource() is before[0]
    assert cupy.cuda.get_allocator() == before[1]


def test_different_keys_with_the_same_hash_are_not_mixed(monkeypatch):
    """해시가 모두 같아져도 틀린 답 대신 느린 방법으로 돌아가야 한다."""
    import cupy as cp

    from gpuprep.gpu import fused
    from gpuprep.gpu.table import GpuColumn

    keys = [GpuColumn.from_arrow(pa.array(["a", "b", "a", None, "b"]))]
    order, first = fused.line_up(keys)
    assert int(first.sum()) == 3 and sorted(order.tolist()) == [0, 1, 2, 3, 4]

    run = fused.launch
    calls = []

    def collide(kernel, threads, *args):
        run(kernel, threads, *args)
        if not calls:  # 첫 번째가 해시를 구하는 호출이다.
            args[-1][...] = cp.uint64(7)
        calls.append(kernel)

    monkeypatch.setattr(fused, "launch", collide)
    assert fused.line_up(keys) is None


def test_tiny_float32_is_not_flushed_to_zero(tmp_path):
    values = np.array([1e-45, -1e-40, 1.5, 0.0, -0.0, 3e-39, 1.1754942e-38], np.float32)
    table = pa.table({"k": [1, 1, 2, 2, 3, 3, 3], "v": values})
    pq.write_table(table, tmp_path / "in.parquet")
    data = gpp.read(tmp_path / "in.parquet")
    for made in (
        data.with_columns(
            twice=col("v") * 2, same=gpp.when(col("k") > 1, col("v"), 0), more=col("v") > 0
        ),
        data.group_by("k").agg(total=col("v").sum(), least=col("v").min()),
    ):
        results = []
        for device in ("cpu", "gpu"):
            path = tmp_path / f"{device}.parquet"
            made.write(path, progress=False, overwrite=True, device=device)
            results.append(pq.read_table(path))
        # 문자열로 견줘야 0.0과 -0.0도 구별한다.
        assert str(results[0].to_pydict()) == str(results[1].to_pydict())


@pytest.mark.parametrize("values", [[True, False, None], [1, 2, None], ["a", "나", None]])
def test_upload_a_slice(values):
    from gpuprep.gpu.table import GpuColumn

    values = pa.array(np.random.default_rng(0).choice(values, 60_000).tolist())
    for first in (1, 8, 50, 30_001):
        for size in (31, 32, 64, 100, 1024, 25_087, 25_088):
            piece = values.slice(first, size)
            assert GpuColumn.from_arrow(piece).data.to_arrow().equals(piece)


@pytest.mark.parametrize("first, last", [(0, 5000), (0, 33), (7, 4001), (4999, 5000), (9, 9)])
def test_download_a_part(first, last):
    from gpuprep.gpu.table import GpuTable

    random = np.random.default_rng(1)

    def column(values, kind, missing=0.1):
        return pa.array(values, kind, mask=random.random(5000) < missing)

    words = random.choice(np.array(["", "a", "가나다", "x" * 40], object), 5000)
    batch = pa.record_batch(
        {
            "int": column(random.integers(0, 99, 5000), pa.int16()),
            "full": column(random.random(5000), pa.float64(), 0),
            "flag": column(random.random(5000) < 0.5, pa.bool_()),
            "all flags": column(random.random(5000) < 0.5, pa.bool_(), 0),
            "text": column(words, pa.string()),
            "bytes": column([word.encode() for word in words], pa.binary(), 0),
            "nothing": column(words, pa.string(), 2),
            "day": column(random.integers(0, 99, 5000).astype("int32"), pa.date32()),
            "time": column(random.integers(0, 99, 5000), pa.timestamp("us", "UTC")),
        }
    )
    [got] = GpuTable.from_arrow(batch).rows(first, last).to_batches()
    got.validate(full=True)
    assert got.equals(batch.slice(first, last - first))


def test_long_text_comes_down_in_pieces(monkeypatch):
    """글자 열은 RAM에서 2GB를 넘을 수 없다. 넘기 전에 행을 나눈다."""
    from gpuprep.gpu import table as module
    from gpuprep.gpu.table import GpuTable

    monkeypatch.setattr(module, "MOST_TEXT", 1000)
    text = [None if i % 7 == 0 else "가" * (i % 90) for i in range(500)] + ["x" * 5000]
    batch = pa.record_batch(
        {
            "t": text,
            "b": pa.array([t and t.encode() for t in text], pa.binary()),
            "n": pa.array(range(501)),
            "f": [i % 3 == 0 for i in range(501)],
        }
    )
    pieces = GpuTable.from_arrow(batch).to_batches()
    assert pa.Table.from_batches(pieces).equals(pa.Table.from_batches([batch]))
    assert len(pieces) > 20
    assert all(
        p.num_rows == 1 or len("".join(filter(None, p["t"].to_pylist())).encode()) <= 1000
        for p in pieces
    )
