import pretend_gpu
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep.engine import choose_device


@pytest.fixture
def pcap(tmp_path):
    """바이트로 PCAP 파일을 만들어 연다."""

    def open_capture(content, **options):
        path = tmp_path / "capture.pcap"
        path.write_bytes(content)
        return gpp.read(path, **options)

    return open_capture


def has_gpu():
    try:
        return choose_device("gpu") == "gpu"
    except gpp.GpuError:
        return False


@pytest.fixture(autouse=True)
def gpu_problems():
    """가짜 GPU가 찾은 문제가 있으면, CPU로 넘어가 답이 맞았더라도 실패로 본다."""
    before = len(pretend_gpu.PROBLEMS)
    yield
    assert not pretend_gpu.PROBLEMS[before:]


@pytest.fixture(params=["cpu", "gpu"])
def device(request):
    """이 fixture를 쓰는 테스트는 CPU와 GPU에서 한 번씩 돈다."""
    if request.param == "gpu" and not has_gpu():
        pytest.skip("쓸 수 있는 NVIDIA GPU나 CuPy가 없음")
    return request.param


@pytest.fixture
def rows(tmp_path, device):
    """저장까지 실제로 거친 결과를 행의 목록으로 돌려준다."""

    def write_and_load(dataset):
        path = tmp_path / "result.parquet"
        dataset.write(path, progress=False, overwrite=True, device=device)
        return pq.read_table(path).to_pylist()

    return write_and_load
