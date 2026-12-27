"""GPU 결과가 CPU와 똑같은지, GPU를 못 쓸 때 어떻게 되는지."""

import sys

import numpy as np
import pyarrow as pa
import pytest
from capture import random_traffic
from conftest import has_gpu

import gpuprep as gpp
from gpuprep.conveyor import Ahead
from gpuprep.engine import WORTH_USING, WORTH_WAKING, Usage, choose_device, open_engine
from gpuprep.formats.pcap import cpu as formats
from gpuprep.formats.pcap.reader import PcapReader
from gpuprep.ram import Ram

needs_gpu = pytest.mark.skipif(not has_gpu(), reason="쓸 수 있는 NVIDIA GPU나 CuPy가 없음")


def decode_all(path, device, link_type=None, change=None):
    """단계 없이 해석만 한 결과."""
    reader = PcapReader(path)
    reader._link_type = link_type or reader._link_type
    batches = []
    ram = Ram(chunk_size=1 << 20)
    with open_engine(device, reader, set(reader.schema.names), (), ram) as engine:
        for chunk in engine.chunks(None):
            if change:
                change(chunk.data, chunk.headers)
            for batch, _ in engine._decode(chunk):
                batches += batch.to_batches() if device == "gpu" else [batch]
                del batch
    return pa.Table.from_batches(batches).combine_chunks()


@needs_gpu
@pytest.mark.parametrize("link_type", formats.LINK_TYPES)
def test_damaged_packets_give_the_same_answer(tmp_path, link_type):
    """헤더를 마구 바꿔도 CPU와 GPU가 같은 값을 내거나 똑같이 비워 둔다."""
    path = tmp_path / "capture.pcap"
    path.write_bytes(random_traffic(20_000, seed=link_type))

    def damage(data, headers):
        random = np.random.default_rng(link_type)
        starts = headers + 16
        ends = np.append(headers[1:], len(data))
        # 해석이 갈리는 앞쪽 80바이트에서 패킷마다 여섯 곳을 바꾼다.
        for _ in range(6):
            at = starts + random.integers(0, 80, len(starts))
            inside = at < ends
            data[at[inside]] = random.integers(0, 256, inside.sum())
        # 무작위 값만으로는 거의 안 나오는 종류를 섞는다.
        size = formats.LINK_HEADERS.get(link_type, (0, 0))[1]
        kinds = np.array([0x0800, 0x86DD, 0x8100, 0x88A8], ">u2").view(np.uint8).reshape(-1, 2)
        chosen = kinds[random.integers(0, len(kinds), len(starts))]
        if size:
            at = starts + formats.LINK_HEADERS[link_type][0]
            inside = at + 2 <= ends
            data[at[inside]], data[at[inside] + 1] = chosen[inside].T
        ip = starts + size
        inside = ip + 7 < ends
        v6 = chosen[inside, 0] == 0x86
        data[ip[inside]] = np.where(v6, 0x60, 0x45 + random.integers(0, 3, inside.sum()))
        extensions = np.array([*formats.IPV6_EXTENSIONS, 6, 17], np.uint8)
        data[ip[inside][v6] + 6] = random.choice(extensions, v6.sum())

    cpu = decode_all(path, "cpu", link_type, damage)
    gpu = decode_all(path, "gpu", link_type, damage)
    for name in cpu.column_names:
        assert gpu[name].equals(cpu[name]), name
    # 모두 빈 값이라서 같은 것이 아니어야 한다.
    for name in ("protocol", "src_port", "payload"):
        assert 0 < cpu[name].null_count < len(cpu), name


def test_without_cupy(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    assert choose_device("auto") == "cpu"
    with pytest.raises(gpp.GpuError, match="uv sync --extra gpu"):
        choose_device("gpu")
    with pytest.raises(ValueError, match="cuda"):
        choose_device("cuda")


def test_broken_gpu_packages(monkeypatch, tmp_path):
    """설치는 됐지만 CUDA 라이브러리를 찾지 못하면 RuntimeError가 난다. 그대로 멈추면 안 된다."""
    (tmp_path / "cupy.py").write_text('raise RuntimeError("libnvJitLink를 찾을 수 없음")')
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    with pytest.warns(UserWarning, match="libnvJitLink.*uv sync --extra gpu.*CPU로 처리"):
        assert choose_device("auto") == "cpu"
    with pytest.raises(gpp.GpuError, match="libnvJitLink.*uv sync --extra gpu"):
        choose_device("gpu")


def test_small_work_stays_on_cpu_until_it_adds_up():
    usage = Usage()
    assert not usage.is_worth(WORTH_WAKING // 3)
    assert not usage.is_worth(WORTH_WAKING // 3)
    assert usage.is_worth(WORTH_WAKING // 2)
    assert Usage().is_worth(WORTH_WAKING)
    usage.awake = True
    assert usage.is_worth(WORTH_USING)
    assert not usage.is_worth(WORTH_USING - 1)


def test_ahead_keeps_order_and_limit():
    made = []

    def numbers():
        for number in range(50):
            made.append(number)
            yield number

    with Ahead(numbers(), limit=2) as ahead:
        for expected, number in enumerate(ahead):
            assert number == expected
            # 꺼낸 것 + 쌓인 것 2개 + 만드는 중인 것 1개보다 앞서가지 않는다.
            assert len(made) <= number + 1 + 2 + 1


def test_ahead_passes_errors_and_stops_early():
    closed = []

    def failing():
        try:
            yield 1
            raise OSError("디스크 오류")
        finally:
            closed.append(True)

    with pytest.raises(OSError, match="디스크 오류"), Ahead(failing()) as ahead:
        list(ahead)

    def endless():
        try:
            while True:
                yield 0
        finally:
            closed.append(True)

    with Ahead(endless()) as ahead:
        next(iter(ahead))
    assert not ahead._thread.is_alive()
    assert closed == [True, True]
