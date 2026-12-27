"""멜 스펙트로그램. 기준은 librosa의 melspectrogram에 log10을 씌운 것이다."""

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import has_gpu
from test_audio import packed, sound

import gpuprep as gpp
from gpuprep import arrays, col, guide, spectrum

needs_gpu = pytest.mark.skipif(not has_gpu(), reason="GPU 없음")
DEVICES = ["cpu", pytest.param("gpu", marks=needs_gpu)]


def on(device, values, target):
    if device == "cpu":
        return spectrum.mel(values, target)
    from gpuprep.gpu import spectrum as on_gpu
    from gpuprep.gpu.table import GpuColumn

    return on_gpu.mel(GpuColumn.from_arrow(values), target).to_arrow()


def column(rows, valid=None):
    rows = np.asarray(rows, np.float32)
    valid = np.ones(len(rows), np.bool_) if valid is None else np.array(valid)
    return arrays.from_rows(rows, rows.shape[1:], valid)


def expected(samples, target):
    """NumPy의 푸리에 변환으로 구한 답."""
    size = target.window
    padded = np.pad(samples.astype(float), size, mode="reflect")
    frames, _ = target.shape(len(samples))
    begins = np.arange(frames) * target.step + size - size // 2
    fade = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size)
    power = np.abs(np.fft.rfft(padded[begins[:, None] + np.arange(size)] * fade)) ** 2
    return np.log10(np.maximum(power @ spectrum._filters(target).T, 1e-10))


SHAPES = [
    *(
        (16000, 80, 400, 160),
        (16000, 128, 400, 160),
        (22050, 80, 1024, 256),
        (44100, 64, 1102, 441),
    ),
    *((8000, 5, 25, 7), (8000, 4, 49, 11), (8000, 3, 13, 5), (8000, 1, 2, 1), (8000, 1, 3, 4)),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("shape", SHAPES)
def test_matches_reference(device, shape):
    rate, bands, window, step = shape
    target = spectrum.Target(bands, rate, window, step)
    samples = np.stack([sound(rate, 0.2, seed=seed)[:, 0] for seed in range(3)]).astype(np.float32)
    found = on(device, column(samples), target).to_numpy()
    for one, answer in zip(found, samples, strict=True):
        answer = expected(answer, target)
        assert one.shape == answer.shape
        assert np.abs(one - answer).max() < 2e-3


def test_filters():
    """librosa.filters.mel(sr=8000, n_fft=16, n_mels=4)의 값."""
    answer = np.zeros((4, 9))
    answer[0, 1] = 1.9911719e-03
    answer[1, 1:4] = 1.2631023e-04, 1.6980426e-03, 6.7957510e-05
    answer[2, 2:5] = 1.3976659e-04, 1.2614938e-03, 6.4534059e-04
    answer[3, 4:8] = 4.0878254e-04, 7.8907778e-04, 5.2605185e-04, 2.6302593e-04
    found = spectrum._filters(spectrum.Target(4, 8000, 16, 4))
    assert np.abs(found - answer).max() < 1e-8


def test_log():
    values = np.concatenate([10.0 ** np.linspace(-9.9, 38, 5000), [1, 10, 1000]]).astype(np.float32)
    found = np.array([spectrum._log10(value) for value in values])
    assert (found == np.log10(values.astype(float)).astype(np.float32)).all()
    assert spectrum._log10(np.float32(0)) == -10


@needs_gpu
def test_devices_agree():
    random = np.random.default_rng(0)
    for _ in range(40):
        window = int(random.integers(2, 700))
        target = spectrum.Target(
            *(int(random.integers(1, window // 2 + 1)), int(random.integers(1000, 48000)), window),
            int(random.integers(1, 300)),
        )
        length = int(random.integers(max(window // 2 + 1, target.step), 3000))
        rows = random.normal(0, 1, (12, length)) * 10.0 ** random.integers(-30, 25, (12, 1))
        rows[3, length // 2] = np.nan
        rows[4, 0] = np.inf
        rows[5] = 0
        rows[6] *= random.random(length) < 0.01
        values = column(rows, random.random(12) > 0.2).slice(2)
        on_cpu, on_gpu = (on(device, values, target) for device in ("cpu", "gpu"))
        assert on_cpu.is_valid().equals(values.is_valid())
        assert on_cpu.storage.equals(on_gpu.storage), target


@needs_gpu
def test_small_batches(monkeypatch):
    from gpuprep.gpu import spectrum as on_gpu

    target = spectrum.Target(20, 8000, 200, 80)
    values = column(
        np.random.default_rng(0).normal(0, 0.1, (30, 900)), [i % 7 != 2 for i in range(30)]
    )
    answer = on("cpu", values, target)
    for size in (1, 100_000):
        monkeypatch.setattr(on_gpu, "WORK_BYTES", size)
        assert on("gpu", values, target).storage.equals(answer.storage)


@pytest.mark.parametrize("device", DEVICES)
def test_write(tmp_path, device):
    contents = [packed(sound(8000, 0.5, seed=1), 8000), None, b"broken", packed(sound())]
    pq.write_table(pa.table({"audio": pa.array(contents, pa.binary())}), tmp_path / "in.parquet")
    x = col("audio").resample(16000, seconds=0.5, skip_broken=True)
    data = gpp.read(tmp_path / "in.parquet", chunk_size=9000)
    options = dict(device=device, progress=False)
    data.select(x=x, m=x.mel()).write(tmp_path / "out.parquet", **options)
    found = pq.read_table(tmp_path / "out.parquet")
    assert str(found["m"].type) == "50x80 float32 배열"
    assert found["m"].is_valid().to_pylist() == [True, False, False, True]
    # 저장해 둔 소리로 다시 만들어도 같다.
    assert ".mel(80, rate=16000)" in str(guide.column_examples(found.schema, "x"))
    again = gpp.read(tmp_path / "out.parquet").select(m=col("x").mel(80, rate=16000))
    again.write(tmp_path / "again.parquet", **options)
    again = pq.read_table(tmp_path / "again.parquet")["m"].combine_chunks()
    assert again.storage.equals(found["m"].combine_chunks().storage)


def test_wrong_use(tmp_path):
    sounds = col("audio").resample(16000, seconds=1)
    for wrong in (
        lambda: col("x").mel(80),
        lambda: sounds.mel(80, rate=8000),
        lambda: sounds.mel(300),
        lambda: sounds.mel(80, step=0),
        lambda: col("audio").resample(16000, seconds=0.01).mel(80),
    ):
        with pytest.raises(gpp.ExpressionError):
            wrong()
    pq.write_table(pa.table({"audio": pa.array([b""])}), tmp_path / "in.parquet")
    with pytest.raises(gpp.GPUPrepError, match="소리가 아닙니다"):
        gpp.read(tmp_path / "in.parquet").select(x=col("audio").mel(80, rate=16000))


def test_sounds_of_different_lengths():
    """길이가 제각각이어도 소리마다 따로 구한 것과 같다. 창보다 짧으면 여러 번 뒤집어 잇는다."""
    target = spectrum.Target(80, 16000, 400, 160)
    rng = np.random.default_rng(3)
    lengths = 5000, 0, 100, 160, 201, 7777, 480
    made = [rng.normal(0, 0.1, count).astype(np.float32) for count in lengths]
    values = pa.array([*made[:3], None, *made[3:]], pa.list_(pa.float32()))
    found = spectrum.mel(values, target)
    assert found.type == pa.list_(pa.list_(pa.float32()))
    assert not found[3].is_valid
    for one, mel in zip(made, found.filter(found.is_valid()), strict=True):
        frames = len(one) // 160
        assert len(mel) == frames
        if not frames:
            continue
        padded = np.concatenate([np.pad(one.astype(float), 200, mode="reflect"), np.zeros(400)])
        pieces = padded[np.arange(frames)[:, None] * 160 + np.arange(400)]
        fade = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)
        power = np.abs(np.fft.rfft(pieces * fade)) ** 2 @ spectrum._filters(target).T
        close = np.abs(np.log10(np.maximum(power, 1e-10)) - np.array(mel.as_py()))
        assert close.max() < 1e-4
        if len(one) > 200:
            alone = spectrum.mel(column(one[None]), target).to_numpy()[0]
            assert np.array_equal(alone, np.array(mel.as_py(), np.float32))
