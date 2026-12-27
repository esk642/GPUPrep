"""외부 라이브러리 오류에도 고칠 방법을 함께 알린다."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import dataset
from gpuprep.engine import CpuEngine


def test_arrow_error_while_opening_explains_what_to_check(monkeypatch):
    def fail(*args, **kwargs):
        raise pa.ArrowInvalid("invalid source")

    monkeypatch.setattr(dataset, "open_files", fail)
    with pytest.raises(gpp.GPUPrepError, match="입력 파일 열기.*자료형.*invalid source"):
        gpp.read("input.parquet")


@pytest.mark.parametrize("method", ["write", "to_arrow", "batches"])
def test_arrow_error_while_processing_explains_and_preserves_target(tmp_path, monkeypatch, method):
    path = tmp_path / "input.parquet"
    target = tmp_path / "output.parquet"
    pq.write_table(pa.table({"x": [1, 2]}), path)
    data = gpp.read(path)

    def fail(*args, **kwargs):
        raise pa.ArrowInvalid("broken data")

    monkeypatch.setattr(CpuEngine, "_decode", fail)
    with pytest.raises(gpp.GPUPrepError, match="자료형.*broken data"):
        if method == "write":
            data.write(target, progress=False, device="cpu")
        elif method == "to_arrow":
            data.to_arrow(progress=False, device="cpu")
        else:
            list(data.batches(2))
    assert not target.exists()
