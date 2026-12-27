"""그림 읽기와 크기 맞추기. 기준은 Pillow다."""

import io
import os
import struct
import zlib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import has_gpu
from PIL import Image, ImageOps

import gpuprep as gpp
from gpuprep import col, when


def picture(width=90, height=60, seed=0):
    """부드러운 그림에 잡음을 조금 섞은 것."""
    random = np.random.default_rng(seed)
    coarse = Image.fromarray(random.integers(0, 256, (4, 5, 3), np.uint8))
    smooth = np.asarray(coarse.resize((width, height), Image.Resampling.BICUBIC)).astype(int)
    return Image.fromarray(
        np.clip(smooth + random.integers(-9, 10, smooth.shape), 0, 255).astype(np.uint8)
    )


def packed(image, format="JPEG", **options):
    file = io.BytesIO()
    image.save(file, format, **options)
    return file.getvalue()


def expected(content, width, height, crop=False):
    """ImageOps로 구한 답. 줄이는 순서가 달라 1까지는 다를 수 있다."""
    image = Image.open(io.BytesIO(content))
    image = ImageOps.exif_transpose(image).convert("RGB")
    if crop:
        image = ImageOps.fit(image, (width, height), Image.Resampling.BILINEAR)
    else:
        image = image.resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(image).astype(int)


@pytest.fixture
def table(tmp_path):
    """그림의 바이트가 든 Parquet."""

    def write(contents, **options):
        path = tmp_path / "images.parquet"
        columns = {"id": range(len(contents)), "image": pa.array(contents, pa.binary())}
        pq.write_table(pa.table(columns), path, row_group_size=7)
        return gpp.read(path, **options)

    return write


def turned(turn):
    exif = Image.Exif()
    exif[0x0112] = turn
    return packed(picture(), exif=exif)


KINDS = {
    "png": packed(picture(), "PNG"),
    "webp": packed(picture(), "WEBP"),
    "bmp": packed(picture(), "BMP"),
    "gif": packed(picture(), "GIF"),
    "투명한 png": packed(picture().convert("RGBA"), "PNG"),
    "팔레트 png": packed(picture().convert("P"), "PNG"),
    "흑백 jpeg": packed(picture().convert("L")),
    "cmyk jpeg": packed(picture().convert("CMYK")),
    "progressive": packed(picture(), progressive=True),
    "4:4:4": packed(picture(), subsampling=0, quality=95),
    "4:2:2": packed(picture(), subsampling=1),
    "4:2:0": packed(picture(), subsampling=2),
    "재시작 표시": packed(picture(), restart_marker_blocks=3),
    "낮은 품질": packed(picture(), quality=5),
    "한 점": packed(picture(1, 1)),
    "가는 줄": packed(picture(400, 3)),
    "큰 사진": packed(picture(1500, 1100)),
    **{f"방향 {turn}": turned(turn) for turn in range(1, 9)},
}


@pytest.mark.parametrize("crop", [False, True])
def test_every_kind_matches_pillow(table, rows, crop):
    data = table(list(KINDS.values()))
    found = rows(data.select("id", x=col("image").resize(40, 30, crop=crop)))
    for (name, content), row in zip(KINDS.items(), found, strict=True):
        assert row["x"].shape == (30, 40, 3), name
        far = np.abs(row["x"] - expected(content, 40, 30, crop)).max()
        # 큰 사진은 작게 풀어서 조금 다르다. Pillow의 thumbnail()도 그렇다.
        assert far <= (12 if name == "큰 사진" else 1), name


def test_same_on_both_devices_and_any_chunk_size(table, tmp_path, device):
    random = np.random.default_rng(3)
    contents = list(KINDS.values())
    for seed in range(60):
        width, height = random.integers(1, 200, 2)
        image = picture(int(width), int(height), seed)
        options = {"quality": int(random.integers(1, 101)), "subsampling": seed % 3}
        contents.append(packed(image, **options) if seed % 9 else None)

    def saved(name, device, **options):
        data = table(contents, chunk_size=options.pop("chunk_size", 1 << 26))
        x = col("image").resize(33, 47, crop=True)
        data.select("id", x=x).write(tmp_path / name, device=device, progress=False, **options)
        return pq.read_table(tmp_path / name)

    right = saved("cpu.parquet", "cpu")
    assert right["x"].null_count == contents.count(None)
    assert saved("same.parquet", device).equals(right)
    assert saved("small.parquet", device, chunk_size=1).equals(right)
    if device == "gpu":
        assert saved("tight.parquet", device, vram="1GB").equals(right)


@pytest.mark.parametrize(
    "broken",
    [
        b"",
        b"not an image",
        KINDS["png"][:200],
        KINDS["4:2:0"][:-400],
        KINDS["4:2:0"][:30],
    ],
    ids=["빈 파일", "글", "잘린 png", "잘린 jpeg", "머리만"],
)
def test_broken_images(table, rows, broken):
    data = table([KINDS["4:2:0"], broken, KINDS["png"], None])
    with pytest.raises(gpp.GPUPrepError, match="skip_broken=True"):
        rows(data.select(x=col("image").resize(8, 8)))
    found = rows(data.select("id", x=col("image").resize(8, 8, skip_broken=True)))
    assert [row["x"] is None for row in found] == [False, True, False, True]
    kept = data.select("id", x=col("image").resize(8, 8, skip_broken=True))
    assert [row["id"] for row in rows(kept.filter(~col("x").is_null()))] == [0, 2]


def png(kind, channels, value):
    """한 색이 16비트인 PNG. Pillow는 흑백만 만들 수 있어서 직접 만든다."""

    def chunk(name, data):
        check = struct.pack(">I", zlib.crc32(name + data))
        return struct.pack(">I", len(data)) + name + data + check

    line = b"\0" + struct.pack(">H", value) * channels * 9
    head = struct.pack(">IIBBBBB", 9, 9, 16, kind, 0, 0, 0)
    parts = (b"IHDR", head), (b"IDAT", zlib.compress(line * 9)), (b"IEND", b"")
    return b"\x89PNG\r\n\x1a\n" + b"".join(chunk(*part) for part in parts)


def test_sixteen_bits_keep_the_upper_eight(table, rows):
    data = table(
        [png(kind, channels, 40000) for kind, channels in ((0, 1), (4, 2), (2, 3), (6, 4))]
    )
    for row in rows(data.select(x=col("image").resize(4, 4))):
        assert (np.asarray(row["x"]) == 40000 >> 8).all()


def test_odd_tags_do_not_make_a_photo_broken(table, rows):
    """방향과 상관없는 태그가 이상해도 사진은 멀쩡하다."""
    exif = Image.Exif()
    exif[0x0112], exif[0x0128] = 6, "cm"  # ResolutionUnit은 숫자여야 한다.
    odd = packed(picture(), exif=exif)
    one, other = rows(table([odd, turned(6)]).select(x=col("image").resize(20, 30)))
    assert np.array_equal(one["x"], other["x"])


@pytest.mark.filterwarnings("error")
def test_large_photo(table, rows, tmp_path):
    """Pillow가 위험하다며 거절하는 크기지만, 작게 풀면 메모리를 얼마 쓰지 않는다."""
    content = packed(Image.new("L", (16320, 12240), 77))
    (found,) = rows(table([content]).select(x=col("image").resize(8, 8)))
    assert (np.asarray(found["x"]) == 77).all()
    (tmp_path / "large.jpg").write_bytes(content)
    size = rows(gpp.read(tmp_path / "large.jpg").select("width", "height"))
    assert size == [{"width": 16320, "height": 12240}]


def test_files_that_cannot_be_opened_or_named(tmp_path, rows):
    folder = tmp_path / "photos"
    folder.mkdir()
    for name in ("a.jpg", "b.jpg"):
        (folder / name).write_bytes(KINDS["4:2:0"])
    (folder / "b.jpg").chmod(0)
    if not os.access(folder / "b.jpg", os.R_OK):
        with pytest.raises((OSError, gpp.GPUPrepError), match="b.jpg"):
            rows(gpp.read(folder).select("width"))
    (folder / "b.jpg").chmod(0o600)
    try:
        (folder / "b.jpg").rename(folder / os.fsdecode(b"\xb0\xa1.jpg"))
    except OSError:
        pytest.skip("이 파일 시스템은 UTF-8이 아닌 이름을 받지 않음")
    with pytest.raises(gpp.GPUPrepError, match="UTF-8"):
        rows(gpp.read(folder).select("path"))
    assert len(rows(gpp.read(folder).select("width"))) == 2


def test_damaged_jpegs_are_the_same_on_both_devices(table, tmp_path):
    """망가진 곳에 따라 풀리기도 하고 아니기도 한다. 그 답과 값이 두 장치에서 같아야 한다."""
    if not has_gpu():
        pytest.skip("쓸 수 있는 NVIDIA GPU가 없음")
    random = np.random.default_rng(5)
    contents = []
    for seed in range(300):
        whole = packed(picture(64, 48, seed % 7), subsampling=seed % 3, quality=80)
        damaged = bytearray(whole)
        at = int(random.integers(2, len(whole)))
        if seed % 4 == 0:
            del damaged[at:]
        elif seed % 4 == 1:
            damaged[at] ^= 1 << int(random.integers(8))
        elif seed % 4 == 2:
            del damaged[at]
        else:
            damaged[at] = 255
        contents.append(bytes(damaged))
    data = table(contents).select("id", x=col("image").resize(20, 20, skip_broken=True))
    saved = []
    for device in ("cpu", "gpu"):
        data.write(tmp_path / f"{device}.parquet", device=device, progress=False)
        saved.append(pq.read_table(tmp_path / f"{device}.parquet"))
    assert 0 < saved[0]["x"].null_count < 300
    assert saved[0].equals(saved[1])


@pytest.fixture
def folder(tmp_path):
    for i, label in enumerate(["cat", "dog", "cat"]):
        (tmp_path / "photos" / label).mkdir(parents=True, exist_ok=True)
        content = packed(picture(30 + i, 20, i))
        (tmp_path / "photos" / label / f"{i}.jpg").write_bytes(content)
    return tmp_path / "photos"


def test_a_file_is_a_row(folder, rows):
    data = gpp.read(f"{folder}/**/*.jpg", chunk_size=1)
    assert data.columns == ["path", "width", "height", "image"]
    x = col("image").resize(16, 16)
    found = rows(data.with_columns(label=col("path").split("/")[-2], x=x))
    names = [("cat", "0.jpg", 30), ("cat", "2.jpg", 32), ("dog", "1.jpg", 31)]
    assert [(r["label"], r["path"].split("/")[-1], r["width"]) for r in found] == names
    for row in found:
        with open(row["path"], "rb") as file:
            content = file.read()
        assert row["image"] == content and row["height"] == 20
        assert np.abs(row["x"] - expected(content, 16, 16)).max() <= 1


def test_size_of_turned_and_unreadable_files(tmp_path, rows):
    (tmp_path / "a.jpg").write_bytes(turned(6))
    (tmp_path / "b.jpg").write_bytes(b"broken")
    found = rows(gpp.read(tmp_path / "*.jpg").select("width", "height"))
    assert found == [{"width": 60, "height": 90}, {"width": None, "height": None}]


@pytest.mark.parametrize("writer", ["cpu", "gpu"])
def test_reading_a_saved_array(table, rows, tmp_path, writer):
    if writer == "gpu" and not has_gpu():
        pytest.skip("쓸 수 있는 NVIDIA GPU가 없음")
    contents = [packed(picture(seed=seed)) for seed in range(20)]
    contents[4] = None
    data = table(contents).select("id", "image", x=col("image").resize(20, 10))
    first = rows(data)
    data.write(tmp_path / "arrays.parquet", progress=False, device=writer)
    again = gpp.read(tmp_path / "arrays.parquet", chunk_size=1)
    pq.write_table(pa.table({"id": [3, 4, 3], "k": [7, 8, 9]}), tmp_path / "k.parquet")
    for changed, order in [
        (again, range(20)),
        (again.filter(col("id") > 15), range(16, 20)),
        (again.sort("id", descending=True), range(19, -1, -1)),
        (again.join(gpp.read(tmp_path / "k.parquet"), on="id"), [3, 3, 4]),
        (again.with_columns(before=col("x").previous("id")), range(20)),
    ]:
        found = rows(changed)
        assert [row["id"] for row in found] == list(order)
        for row in found:
            right = first[row["id"]]["x"]
            assert row["image"] == contents[row["id"]]
            assert row["x"] is None if right is None else (row["x"] == right).all()


def test_saved_arrays_in_numpy(table, tmp_path):
    table([KINDS["png"], None, KINDS["gif"]]).select(x=col("image").resize(5, 4)).write(
        tmp_path / "x.parquet", progress=False, device="cpu"
    )
    column = pq.read_table(tmp_path / "x.parquet")["x"].combine_chunks()
    column = column.chunk(0) if isinstance(column, pa.ChunkedArray) else column
    values = column.to_numpy()
    assert values.shape == (3, 4, 5, 3) and not values[1].any()
    assert (column[1:].to_numpy() == values[1:]).all()
    assert (column[2:].to_numpy() == values[2:]).all()


def test_bytes_inside_an_object(tmp_path, rows):
    """그림 데이터셋을 Parquet으로 나눠 줄 때 흔한 모양."""
    images = [{"bytes": KINDS["4:2:0"], "path": "a.jpg"}, None]
    pq.write_table(pa.table({"image": images}), tmp_path / "in.parquet")
    data = gpp.read(tmp_path / "in.parquet")
    found = rows(data.select(x=col("image")["bytes"].resize(8, 8)))
    assert found[0]["x"].shape == (8, 8, 3) and found[1]["x"] is None
    with pytest.raises(gpp.ExpressionError, match=r'\["bytes"\]'):
        data.select(x=col("image").resize(8, 8))


def test_what_arrays_cannot_do(table, tmp_path):
    data = table([KINDS["png"]]).with_columns(x=col("image").resize(8, 8))
    for wrong in (
        lambda: data.sort("x"),
        lambda: data.group_by("x").agg(n=gpp.count()),
        lambda: data.with_columns(y=when(col("id") > 0, col("x"), col("x")[:4])),
        lambda: data.with_columns(y=gpp.array(col("x"), col("x"))),
        lambda: data.with_columns(y=col("x").resize(3, 3)),
        lambda: data.with_columns(y=col("id").resize(3, 3)),
        lambda: col("image").resize(0, 8),
        lambda: col("image").resize(8.0, 8),
        lambda: data.write(tmp_path / "x.csv", progress=False),
    ):
        with pytest.raises(gpp.GPUPrepError):
            wrong()
    assert not (tmp_path / "x.csv").exists()


def test_guidance_for_folders(folder, tmp_path):
    with pytest.raises(gpp.GPUPrepError, match=r"\*\*/\*\.jpg"):
        gpp.read(folder)
    (folder / "cat" / "table.csv").write_text("a\n1\n")
    with pytest.raises(gpp.GPUPrepError, match="형식이 여러 가지"):
        gpp.read(folder / "cat")
