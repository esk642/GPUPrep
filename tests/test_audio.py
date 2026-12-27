"""소리 읽기와 표본 수 맞추기. 푸는 기준은 libsndfile, 바꾸는 기준은 torchaudio의 식이다."""

import io
import math
import struct
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile
from conftest import has_gpu

import gpuprep as gpp
from gpuprep import audio, audio_heads, col

DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.skipif(not has_gpu(), reason="GPU 없음"))]


def sound(rate=22050, seconds=0.3, channels=1, seed=0):
    """음 하나에 잡음을 조금 섞은 것."""
    random = np.random.default_rng(seed)
    time = np.arange(round(rate * seconds)) / rate
    tone = 0.4 * np.sin(2 * np.pi * 440 * time)[:, None]
    return tone + random.normal(0, 0.05, (len(time), channels))


def packed(samples, rate=22050, format="WAV", subtype=None):
    file = io.BytesIO()
    soundfile.write(file, samples, rate, format=format, subtype=subtype)
    return file.getvalue()


def expected(content, new_rate):
    """libsndfile로 풀고, torchaudio의 resample(kaiser_best)을 그대로 옮긴 식으로 바꾼 답."""
    samples, rate = soundfile.read(io.BytesIO(content), always_2d=True)
    samples = samples.mean(axis=1)
    if rate == new_rate:
        return samples
    shared = math.gcd(rate, new_rate)
    old, new = rate // shared, new_rate // shared
    base = min(old, new) * 0.9475937167399596
    width = math.ceil(64 * old / base)
    time = np.arange(-width, width + old)[None] / old - np.arange(new)[:, None] / new
    time = np.clip(time * base, -64, 64)
    beta = 14.769656459379492
    weights = np.sinc(time) * np.i0(beta * np.sqrt(1 - (time / 64) ** 2)) / np.i0(beta)
    weights *= base / old
    padded = np.pad(samples, (width, width + old))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * width + old)[::old]
    return (windows @ weights.T).ravel()[: math.ceil(new * len(samples) / old)]


@pytest.fixture
def table(tmp_path):
    """소리의 바이트가 든 Parquet."""

    def write(contents, **options):
        path = tmp_path / "sounds.parquet"
        columns = {"id": range(len(contents)), "audio": pa.array(contents, pa.binary())}
        pq.write_table(pa.table(columns), path, row_group_size=7)
        return gpp.read(path, **options)

    return write


def run(data, tmp_path, device, **options):
    path = tmp_path / f"out_{device}.parquet"
    data.write(path, device=device, progress=False, overwrite=True, **options)
    return pq.read_table(path)


def same(left, right):
    """NaN 없이 비트까지 같은지."""
    assert left.schema == right.schema
    for a, b in zip(left.columns, right.columns, strict=True):
        a, b = a.combine_chunks(), b.combine_chunks()
        if isinstance(a.type, pa.ExtensionType):
            a, b = a.storage, b.storage
        assert a.is_valid().equals(b.is_valid())
        if pa.types.is_list(a.type):
            assert a.value_lengths().equals(b.value_lengths())
            a, b = (np.asarray(x.flatten()).view(np.uint32) for x in (a, b))
            assert (a == b).all()
        else:
            assert a.equals(b)


def big_header(content, size):
    at = content.index(b"data") + 4
    return content[:at] + struct.pack("<I", size) + content[at + 4 :]


KINDS = {
    **{
        f"wav {kind}": packed(sound(channels=2), subtype=kind)
        for kind in ("PCM_U8", "PCM_16", "PCM_24", "PCM_32", "FLOAT", "DOUBLE", "ULAW", "MS_ADPCM")
    },
    "wavex": packed(sound(channels=3), format="WAVEX", subtype="PCM_24"),
    "모노": packed(sound()),
    "flac": packed(sound(channels=2), format="FLAC"),
    "flac 24": packed(sound(), format="FLAC", subtype="PCM_24"),
    "mp3": packed(sound(44100, channels=2), 44100, "MP3"),
    "ogg": packed(sound(44100), 44100, "OGG", "VORBIS"),
    "opus": packed(sound(48000), 48000, "OGG", "OPUS"),
    "8000Hz": packed(sound(8000), 8000),
    "16000Hz": packed(sound(16000), 16000),
    "48000Hz": packed(sound(48000), 48000),
    "11000Hz": packed(sound(11000), 11000),
    "표본 하나": packed(np.array([0.5])),
    "표본 없음": packed(np.empty(0)),
    "길이 모름": big_header(packed(sound()), 0xFFFFFFFF),
}


@pytest.mark.parametrize("device", DEVICES)
def test_matches_reference(table, tmp_path, device):
    data = table(list(KINDS.values()))
    whole = run(data.select(x=col("audio").resample(16000)), tmp_path, device)["x"]
    cut = run(data.select(x=col("audio").resample(16000, seconds=0.2)), tmp_path, device)["x"]
    for name, content, x, y in zip(KINDS, KINDS.values(), whole, cut, strict=True):
        answer = expected(content, 16000)
        x, y = np.array(x.as_py(), np.float32), y.as_py()
        assert len(x) == len(answer), name
        assert np.abs(x - answer).max(initial=0) < 1e-6, name
        # 앞부분만 풀어도 값이 같고, 모자란 뒤는 0이다.
        assert y.shape == (3200,) and y.dtype == np.float32
        assert (y == np.pad(x[:3200], (0, 3200 - len(x[:3200])))).all(), name


BROKEN = {
    "빈 파일": b"",
    "글자": b"hello, this is not a sound",
    "머리만": KINDS["모노"][:30],
    "끊긴 wav": KINDS["모노"][:-1000],
    "끊긴 flac": KINDS["flac"][: len(KINDS["flac"]) // 2],
    "끊긴 mp3": KINDS["mp3"][: len(KINDS["mp3"]) // 2],
    "NaN": packed(np.array([0.1, np.nan, 0.2]), subtype="FLOAT"),
    "0Hz": KINDS["모노"][:24] + struct.pack("<I", 0) + KINDS["모노"][28:],
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", BROKEN)
def test_broken(table, tmp_path, device, name):
    data = table([KINDS["모노"], BROKEN[name], None, KINDS["flac"]])
    for seconds in (None, 1):
        with pytest.raises(gpp.GPUPrepError, match="풀 수 없는 소리.*skip_broken"):
            run(data.select(x=col("audio").resample(16000, seconds=seconds)), tmp_path, device)
        kept = col("audio").resample(16000, seconds=seconds, skip_broken=True)
        found = run(data.select(x=kept), tmp_path, device)["x"]
        assert found.is_valid().to_pylist() == [True, False, False, True]


@pytest.mark.skipif(not has_gpu(), reason="GPU 없음")
@pytest.mark.parametrize("seconds", [None, 0.25])
def test_devices_and_chunks_agree(table, tmp_path, seconds):
    random = np.random.default_rng(1)
    contents = [packed(sound(11111), 11111)]
    for i in range(119):
        content = bytearray(random.choice(np.array(list(KINDS.values()), object)))
        if i % 3 == 0 and len(content) > 60:
            for at in random.integers(12, len(content), 3):
                content[at] = random.integers(256)
        contents.append(None if i % 11 == 5 else bytes(content))
    value = col("audio").resample(16000, seconds=seconds, skip_broken=True)
    exprs = dict(id=col("id"), x=value)
    answer = run(table(contents).select(**exprs), tmp_path, "cpu")
    assert 0 < answer["x"].null_count < 60
    for size in (None, 30_000):
        data = table(contents, chunk_size=size).select(**exprs)
        same(answer, run(data, tmp_path, "gpu"))
        same(answer, run(data, tmp_path, "cpu"))
        some = data.filter((col("id") >= 40) & (col("id") < 90))
        same(answer.slice(40, 50), run(some, tmp_path, "gpu"))


@pytest.mark.skipif(not has_gpu(), reason="GPU 없음")
def test_many_batches(table, tmp_path, monkeypatch):
    from gpuprep.gpu import audio as on_gpu

    data = table(list(KINDS.values()) * 2)
    for seconds in (None, 0.2):
        picked = data.select(x=col("audio").resample(16000, seconds=seconds))
        monkeypatch.undo()
        answer = run(picked, tmp_path, "gpu")
        monkeypatch.setattr(on_gpu, "WORK_FRAMES", 9000)
        monkeypatch.setattr(on_gpu, "HOST_FRAMES", 9000)
        same(answer, run(picked, tmp_path, "gpu"))


@pytest.mark.parametrize("device", DEVICES)
def test_read_files(tmp_path, device):
    folder = tmp_path / "speech"
    for number, (kind, rate) in enumerate([("wav", 16000), ("flac", 8000), ("mp3", 44100)]):
        (folder / f"voice{number}").mkdir(parents=True)
        soundfile.write(folder / f"voice{number}" / f"a.{kind}", sound(rate, 0.5, 2), rate)
    (folder / "z.wav").write_bytes(b"broken")
    data = gpp.read(folder / "**/*.*")
    assert data.columns == ["path", "sample_rate", "channels", "seconds", "audio"]
    found = run(data, tmp_path, device)
    assert found["sample_rate"].to_pylist() == [16000, 8000, 44100, None]
    assert found["channels"].to_pylist() == [2, 2, 2, None]
    assert found["seconds"].to_pylist()[:2] == [0.5, 0.5]
    assert found["seconds"][3].as_py() is None
    again = run(data.select("seconds", "path"), tmp_path, device)
    assert again["seconds"].equals(found["seconds"])
    x = col("audio").resample(16000, seconds=1, skip_broken=True)
    made = run(data.select(speaker=col("path").split("/")[-2], x=x), tmp_path, device)
    assert made["speaker"].to_pylist() == ["voice0", "voice1", "voice2", "speech"]
    # 저장한 배열을 다시 읽어 그대로 쓸 수 있다.
    back = run(gpp.read(tmp_path / f"out_{device}.parquet").select("x"), tmp_path, "cpu")["x"]
    assert back.type == made["x"].type
    values = back.combine_chunks().to_numpy()
    assert values.shape == (4, 16000) and values.dtype == np.float32
    assert np.abs(values[0]).max() > 0.3 and not values[3].any()


def test_wrong_options(table):
    for options in ({"rate": 0}, {"rate": 16000.0}, {"rate": 16000, "seconds": 0}):
        with pytest.raises(gpp.ExpressionError):
            col("audio").resample(**options)
    with pytest.raises(gpp.ExpressionError):
        col("audio").resample(16000, seconds=float("inf"))
    with pytest.raises(gpp.GPUPrepError, match="소리 파일의 바이트가 아닙니다"):
        table([b""]).select(x=col("id").resample(16000))


def test_long_sound_is_read_only_as_needed():
    content = packed(sound(16000, 5), 16000, "FLAC")
    target = audio.Target(16000, 1)
    data, heads = audio_heads.read_heads(pa.array([content], pa.binary()))
    samples = [part for _, part in audio.decoded(data, heads[0], target)]
    assert 16000 <= sum(map(len, samples)) < 17000


def bare_mp3(seconds):
    """길이를 적은 첫 프레임이 없는 MP3. 녹음기와 방송이 이렇게 만든다."""
    random = np.random.default_rng(3)
    # 조용하다가 시끄러워지면 뒤의 프레임이 커서, 앞부분의 크기로 어림한 길이가 크게 틀린다.
    samples = random.normal(0, np.linspace(0, 0.3, round(44100 * seconds)))
    file = io.BytesIO()
    soundfile.write(file, samples, 44100, format="MP3", bitrate_mode="VARIABLE")
    data = np.frombuffer(file.getvalue(), np.uint8)
    size, frames, *_ = audio_heads._frame(data, 0)
    return data[size:].tobytes(), (len(samples) // frames) * frames


def test_mp3_without_a_told_length(table, tmp_path):
    content, least = bare_mp3(3)
    found = run(table([content]).select(x=col("audio").resample(44100)), tmp_path, "cpu")
    assert least <= len(found["x"][0]) <= least + 3 * 1152
    path = tmp_path / "bare.mp3"
    path.write_bytes(content)
    seconds = run(gpp.read(path).select("seconds"), tmp_path, "cpu")["seconds"][0].as_py()
    assert seconds is None or abs(seconds - 3) < 0.1


def without_length(flac):
    """ffmpeg가 파이프로 내보낸 FLAC처럼 전체 길이의 자리를 0으로."""
    return flac[:21] + bytes([flac[21] & 0xF0, 0, 0, 0, 0]) + flac[26:]


def killed_wav():
    """녹음하던 프로그램이 꺼져서 크기를 적지 못한 WAV."""
    whole = packed(sound())
    return big_header(whole[:4] + struct.pack("<I", 8) + whole[8:], 0), whole


def test_sounds_that_do_not_tell_their_length(table, tmp_path):
    flac = packed(sound(), format="FLAC")
    killed, whole = killed_wav()
    data = table([without_length(flac), flac, killed, whole])
    for seconds in (None, 0.2):
        found = run(data.select(x=col("audio").resample(16000, seconds=seconds)), tmp_path, "cpu")
        flac_a, flac_b, wav_a, wav_b = map(np.asarray, found["x"].to_pylist())
        assert np.array_equal(flac_a, flac_b)
        assert np.array_equal(wav_a, wav_b) and wav_a.any()


@pytest.mark.parametrize("kept", [0.5, 0.9])
def test_cut_ogg_is_broken(table, tmp_path, kept):
    whole = packed(sound(48000, 2), 48000, "OGG", "VORBIS")
    data = table([whole[: int(len(whole) * kept)], whole])
    with pytest.raises(gpp.GPUPrepError, match="skip_broken=True"):
        run(data.select(x=col("audio").resample(16000)), tmp_path, "cpu")
    found = run(data.select(x=col("audio").resample(16000, skip_broken=True)), tmp_path, "cpu")
    assert [x is None for x in found["x"].to_pylist()] == [True, False]


def test_no_seam_where_a_sound_is_read_in_parts(table, tmp_path, monkeypatch):
    data = table([KINDS["flac"], KINDS["mp3"], KINDS["ogg"], packed(sound(16000), 16000, "FLAC")])
    data = data.select(x=col("audio").resample(16000))
    whole = run(data, tmp_path, "cpu")
    monkeypatch.setattr(audio, "FRAMES_AT_ONCE", 1000)
    same(run(data, tmp_path, "cpu"), whole)


def test_chunks_do_not_matter(table, tmp_path):
    contents = [*KINDS.values(), None]
    asked = {"x": col("audio").resample(16000), "y": col("audio").resample(8000, seconds=0.2)}
    whole = run(table(contents).select(**asked), tmp_path, "cpu")
    same(run(table(contents, chunk_size=1).select(**asked), tmp_path, "cpu"), whole)


def test_rare_rates_do_not_pile_up():
    tables = audio._Tables()
    for rate in (44101, 44102, 44103, 44107, 44109):
        tables.find(audio.weights(rate, 16000))
    assert tables._size() <= tables.MOST_BYTES or len(tables._found) == 1


@pytest.mark.skipif(not has_gpu(), reason="GPU 없음")
def test_cpu_is_chosen_by_itself(monkeypatch):
    from gpuprep.engine import open_engine
    from gpuprep.ram import Ram
    from gpuprep.steps.row_by_row import Select

    monkeypatch.setattr("gpuprep.engine.USAGE.is_worth", lambda size: True)
    reader = SimpleNamespace(
        schema=pa.schema([("audio", pa.binary())]),
        size=1,
        open=lambda *_: SimpleNamespace(chunks=0),
    )
    for slow in (col("audio").resample(16000).length() + 1, col("audio").mel(80, rate=16000)):
        step = Select({"x": slow})
        assert open_engine("auto", reader, {"audio"}, [step], Ram()).device == "CPU"
    size = Select({"x": col("audio").size()})
    engine = open_engine("auto", reader, {"audio"}, [size], Ram())
    assert type(engine).__name__ == "GpuEngine"
