"""여러 행과 청크를 이어 만드는 토큰 블록."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_resume import stop as resume_stop  # noqa: F401

import gpuprep as gpp
from gpuprep.arrays import from_rows


@pytest.mark.parametrize("chunk_size", [1, 7, 1000])
@pytest.mark.parametrize("between", [None, 9])
def test_blocks_span_rows_and_chunks(tmp_path, device, chunk_size, between):
    values = [[1, 2], [], [3, 4, 5, 6], [7], [], [8, 10]]
    path = tmp_path / "tokens.parquet"
    pq.write_table(
        pa.table({"tokens": pa.array(values, pa.list_(pa.int32())), "other": range(6)}),
        path,
        row_group_size=1,
    )
    result = gpp.read(path, chunk_size=chunk_size).blocks("tokens", 3, between=between)
    flat = []
    for row, value in enumerate(values):
        if row and between is not None:
            flat.append(between)
        flat.extend(value)
    expected = [flat[i : i + 3] for i in range(0, len(flat) - 2, 3)]
    table = result.to_arrow(progress=False, device=device)
    assert table.column_names == ["tokens"]
    assert table.column("tokens").combine_chunks().to_numpy().tolist() == expected


def test_blocks_accept_arrays_and_discard_tail(tmp_path, device):
    values = np.array([[1, 2], [3, 4], [5, 6]], dtype="int32")
    arrays = from_rows(values, (2,), np.ones(3, bool))
    path = tmp_path / "arrays.parquet"
    pq.write_table(pa.table({"x": arrays}), path, row_group_size=1)
    data = gpp.read(path, chunk_size=1).blocks("x", 4, between=0)
    result = data.to_arrow(progress=False, device=device).column("x").combine_chunks().to_numpy()
    assert result.tolist() == [[1, 2, 0, 3], [4, 0, 5, 6]]


@pytest.mark.parametrize("values", [[None, [1]], [[1, None]], [[1], None, []]])
def test_blocks_refuse_unknown_tokens(tmp_path, values):
    path = tmp_path / "tokens.parquet"
    pq.write_table(pa.table({"x": pa.array(values, pa.list_(pa.int32()))}), path)
    with pytest.raises(gpp.ExpressionError, match="빈"):
        gpp.read(path).blocks("x", 3).to_arrow(progress=False, device="cpu")


def test_blocks_validate_input(tmp_path):
    path = tmp_path / "tokens.parquet"
    pq.write_table(pa.table({"x": pa.array([[1]], pa.list_(pa.int8())), "not_list": [1]}), path)
    data = gpp.read(path)
    for length in [0, -1, True]:
        with pytest.raises(gpp.ExpressionError):
            data.blocks("x", length)
    with pytest.raises(gpp.ExpressionError, match="정수 목록"):
        data.blocks("not_list", 2)
    with pytest.raises(gpp.ExpressionError, match="들어가지"):
        data.blocks("x", 2, between=200)


def test_blocks_empty_input(tmp_path, device):
    path = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"x": pa.array([], pa.list_(pa.int32()))}), path)
    result = gpp.read(path).blocks("x", 4).to_arrow(progress=False, device=device)
    assert result.num_rows == 0
    assert result.column("x").combine_chunks().to_numpy().shape == (0, 4)


def test_blocks_resume_keeps_unfinished_tokens(tmp_path, resume_stop, device):  # noqa: F811
    from test_resume import finish_in_pieces

    source = tmp_path / "tokens.parquet"
    values = [[i, i + 1, i + 2] for i in range(500)]
    pq.write_table(
        pa.table({"x": pa.array(values, pa.list_(pa.int32()))}), source, row_group_size=5
    )

    def make():
        return gpp.read(source, chunk_size=50).blocks("x", 17, between=9)

    expected = make().to_arrow(progress=False, device="cpu").column("x").combine_chunks().to_numpy()
    target = tmp_path / "result.parquet"
    count = finish_in_pieces(make, target, resume_stop, ["cpu", device], seed=5, checks=(3, 6))
    assert count > 0
    result = pq.read_table(target).column("x").combine_chunks().to_numpy()
    assert result.tolist() == expected.tolist()


@pytest.mark.parametrize("kind", [pa.int8(), pa.int32(), pa.int64(), pa.uint16()])
@pytest.mark.parametrize("seed", range(3))
def test_blocks_random_rows(tmp_path, device, kind, seed):
    rng = np.random.default_rng(seed)
    values = [rng.integers(0, 100, size=n).tolist() for n in rng.integers(0, 20, size=300)]
    path = tmp_path / "random.parquet"
    pq.write_table(pa.table({"x": pa.array(values, pa.list_(kind))}), path, row_group_size=11)
    flat = [item for row, value in enumerate(values) for item in ([99] if row else []) + value]
    expected = [flat[i : i + 13] for i in range(0, len(flat) - 12, 13)]
    result = gpp.read(path, chunk_size=47).blocks("x", 13, between=99)
    got = result.to_arrow(progress=False, device=device).column("x").combine_chunks().to_numpy()
    assert got.tolist() == expected


def test_gpu_blocks_fall_back_after_partial_work(tmp_path, monkeypatch):
    import pretend_gpu

    if not pretend_gpu.ON:
        pytest.skip("CPU에서 GPU를 흉내 내는 검사")
    from gpuprep.errors import GpuError
    from gpuprep.gpu import blocks
    from gpuprep.gpu.memory import FULL

    original = blocks.Blocks.__init__
    fallback = []

    def with_small_room(self, step, memory):
        original(self, step, memory)

        def fit(rows, work, size):
            if rows > 1:
                yield work(0, 1)
                fallback.append(True)
                raise GpuError(FULL)
            yield work(0, rows)

        self._job.fit = fit

    monkeypatch.setattr(blocks.Blocks, "__init__", with_small_room)
    values = [[1, 2], [3], [], [4, 5, 6], [7]]
    path = tmp_path / "tokens.parquet"
    pq.write_table(pa.table({"x": pa.array(values, pa.list_(pa.int32()))}), path)
    dataset = gpp.read(path).blocks("x", 3, between=9)
    cpu = dataset.to_arrow(progress=False, device="cpu").column("x").combine_chunks().to_numpy()
    gpu = dataset.to_arrow(progress=False, device="gpu").column("x").combine_chunks().to_numpy()
    assert fallback
    assert gpu.tolist() == cpu.tolist()


def test_gpu_blocks_use_device_when_there_is_room(tmp_path, monkeypatch):
    import pretend_gpu

    if not pretend_gpu.ON:
        pytest.skip("CPU에서 GPU를 흉내 내는 검사")
    from gpuprep.steps.blocks import Blocks

    original = Blocks.run
    calls = []

    def watch(self, batches):
        def checked():
            for batch in batches:
                if isinstance(batch, pa.RecordBatch) and batch.num_rows:
                    calls.append(batch.num_rows)
                yield batch

        yield from original(self, checked())

    monkeypatch.setattr(Blocks, "run", watch)
    path = tmp_path / "tokens.parquet"
    pq.write_table(pa.table({"x": pa.array([[1, 2], [], [3, 4]], pa.list_(pa.int32()))}), path)
    result = gpp.read(path).blocks("x", 2, between=9).to_arrow(progress=False, device="gpu")
    assert result.column("x").combine_chunks().to_numpy().tolist() == [[1, 2], [9, 9], [3, 4]]
    assert not calls


def test_blocks_unsigned_64_bit_separator(tmp_path, device):
    values = [[1], [], [2]]
    path = tmp_path / "unsigned.parquet"
    pq.write_table(pa.table({"x": pa.array(values, pa.list_(pa.uint64()))}), path)
    separator = 2**63 + 7
    result = gpp.read(path, chunk_size=2).blocks("x", 2, between=separator)
    assert result.to_arrow(progress=False, device=device).column(
        "x"
    ).combine_chunks().to_numpy().tolist() == [[1, separator], [separator, 2]]


def test_blocks_explain_when_one_block_exceeds_ram(tmp_path, device):
    path = tmp_path / "small.parquet"
    pq.write_table(pa.table({"x": pa.array([[1]], pa.list_(pa.int32()))}), path)
    data = gpp.read(path).blocks("x", 2**27)
    with pytest.raises(gpp.ExpressionError, match="RAM.*length"):
        data.to_arrow(progress=False, device=device, ram="600MB" if device == "cpu" else "1200MB")
