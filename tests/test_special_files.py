"""라이다, 지진파, 유전체, 웹 기록 읽기. 파일과 정답은 special_files.py가 만든다."""

import gzip
import io
import random
import struct
from datetime import datetime, timedelta

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from special_files import (
    SIZES,
    extra,
    ibm,
    las,
    las_point,
    random_fastq,
    random_las,
    random_segy,
    random_warc,
    segy,
    warc_record,
    zipped,
)

import gpuprep as gpp
from gpuprep import col
from gpuprep.formats import gunzip


@pytest.fixture
def saved(tmp_path, device):
    """파일로 저장해 읽은 표. 시각은 나노초인 정수로 바꾼다."""

    def read(content, name, **options):
        path = tmp_path / name
        path.write_bytes(content)
        out = tmp_path / "out.parquet"
        gpp.read(path, **options).write(out, device=device, progress=False, overwrite=True)
        table = pq.read_table(out, memory_map=False)
        if "date" in table.column_names:
            at = table.column_names.index("date")
            table = table.set_column(at, "date", table["date"].cast(pa.int64()))
        return table

    return read


def check(table, answers):
    assert table.num_rows == len(answers)
    if not answers:
        return
    assert set(table.column_names) == set(answers[0])
    for name in table.column_names:
        found = [
            None if v is None else getattr(v, "tolist", lambda v=v: v)()
            for v in values(table, name)
        ]
        assert found == [row[name] for row in answers], name


def values(table, name):
    return table[name].to_pylist()


CHUNKS = [1, 700, 10**7]

# ------------------------------------------------------------------ 라이다


@pytest.mark.parametrize("chunk_size", CHUNKS)
@pytest.mark.parametrize("kind", SIZES)
def test_every_point_format(saved, kind, chunk_size):
    content, answers = random_las(60, kind, kind)
    check(saved(content, "a.las", chunk_size=chunk_size), answers)


def test_old_header(saved):
    rng = random.Random(1)
    points = [las_point(3, rng) for _ in range(5)]
    table = saved(las(3, [data for data, _ in points], version=2), "a.LAS")
    check(table, [row for _, row in points])


def test_extra_bytes(saved):
    """덧붙인 값의 이름, 배율, 빈 값을 따른다. 모르는 바이트는 자리만 건너뛴다."""
    rng = random.Random(2)
    points = [las_point(6, rng) for _ in range(4)]
    extras = [
        extra("높이", 4, scale=0.5, offset=10.0, missing=-1),
        extra("", 0, size=3),
        extra("red", 9, missing=float("nan")),
        extra("벡터", 13),
        extra("z", 7),
        extra("작은 수", 9, scale=2.0),
    ]
    heights, small = [4, -1, -3, 0], struct.unpack("<f", struct.pack("<I", 1))[0]
    reds = [1.5, float("nan"), small, -0.0]

    def more(i):
        data = struct.pack("<h3xf", heights[i % 4], reds[i % 4]) + bytes(4)
        return data + struct.pack("<Qf", 2**64 - 1 - i, small)

    table = saved(las(6, [data for data, _ in points], extras, more), "a.las")
    assert values(table, "높이") == [12.0, None, 8.5, 10.0]
    assert table["red"].type == pa.float32()
    assert repr(values(table, "red")) == repr([1.5, None, small, -0.0])
    assert "벡터" not in table.column_names
    assert values(table, "extra_z") == [2**64 - 1 - i for i in range(4)]
    assert values(table, "작은 수") == [2 * small] * 4


def test_missing_float32(saved):
    """빈 값의 표시는 float64로 적혀 있어서 float32인 값과 끝자리가 다르다."""
    point, _ = las_point(0, random.Random(4))
    content = las(
        *(0, [point] * 2, [extra("깊이", 9, missing=-9999.9)]),
        lambda i: struct.pack("<f", (-9999.9, 2.5)[i]),
    )
    assert values(saved(content, "a.las"), "깊이") == [None, 2.5]


@pytest.mark.parametrize("chunk_size", CHUNKS)
@pytest.mark.parametrize("kind", [0, 3, 6, 8])
def test_laz(saved, kind, chunk_size):
    """압축한 것을 풀면 압축하기 전과 같다. 묶음의 경계와 청크의 경계가 달라도 된다."""
    lazrs = pytest.importorskip("lazrs")
    # 묶음은 점 5만 개다. 하나하나 만들면 오래 걸려서 같은 점을 섞어 늘어놓는다.
    rng = random.Random(kind)
    points = [las_point(kind, rng) for _ in range(500)]
    points = rng.choices(points, k=120_000)
    content, answers = las(kind, [data for data, _ in points]), [row for _, row in points]
    start = struct.unpack_from("<I", content, 96)[0]
    vlr = lazrs.LazVlr.new_for_compression(kind, 0)
    record = bytes(vlr.record_data())
    header = bytearray(content[:start])
    header[104] |= 0x80
    struct.pack_into("<II", header, 96, start + 54 + len(record), 1)
    header += struct.pack("<2x16sHH32x", b"laszip encoded", 22204, len(record)) + record
    out = io.BytesIO(bytes(header))
    out.seek(0, 2)
    packer = lazrs.LasZipCompressor(out, vlr)
    packer.compress_many(np.frombuffer(content[start:], np.uint8))
    packer.done()
    table = saved(out.getvalue(), "a.laz", chunk_size=max(chunk_size, 100_000))
    for name in table.column_names:
        assert values(table, name) == [row[name] for row in answers], name
    for cut in (len(header) + 3, len(out.getvalue()) - 5):
        with pytest.raises(gpp.FileFormatError, match="다시 받아"):
            saved(out.getvalue()[:cut], "a.laz")


def test_no_points(saved):
    assert saved(las(3, []), "a.las").num_rows == 0


def test_broken_las(saved):
    content, _ = random_las(3)
    for bad, words in [
        (b"", "LAS나 LAZ 파일이 아닙니다"),
        (content[:200], "중간에 끊겼"),
        (content[:-1], "중간에 끊겼"),
        (content[:104] + b"\x0b" + content[105:], "모양.*모릅니다"),
        (content[:105] + b"\x05\0" + content[107:], "헤더가 손상"),
    ]:
        with pytest.raises(gpp.FileFormatError, match=words):
            saved(bad, "a.las")


# ------------------------------------------------------------------ 지진파


@pytest.mark.parametrize("chunk_size", CHUNKS)
@pytest.mark.parametrize("order", "><")
@pytest.mark.parametrize("code", [1, 2, 3, 5, 6, 8, 10, 11, 16])
def test_every_sample_format(saved, code, order, chunk_size):
    content, answers = random_segy(40, code, code, order=order)
    if code == 1 and order == "<":
        # 형식 번호 1은 거꾸로 읽으면 256이라 바이트 순서를 알 수 있다.
        assert struct.unpack_from(">h", content, 3224) == (256,)
    check(saved(content, "a.sgy", chunk_size=chunk_size), answers)


def test_ibm_floats_at_the_edges(saved):
    """float32보다 크거나 작은 수, 가운데에서 반올림하는 수."""
    rng = random.Random(3)
    fractions = (0, 1, 0x100000, 0x180001, 0xFFFFFF, rng.randrange(1 << 24))
    bits = [
        sign | power << 24 | fraction
        for sign in (0, 1 << 31)
        for power in range(128)
        for fraction in fractions
    ]
    content = segy([(bytes(240), struct.pack(f">{len(bits)}I", *bits))], count=len(bits))
    [found] = values(saved(content, "a.sgy"), "samples")
    assert repr(found.tolist()) == repr([ibm(value) for value in bits])


def test_line_numbers_before_the_standard(saved):
    """옛 규격에는 인라인의 자리가 정해져 있지 않다. 짐작하지 않고, 정해 주면 읽는다."""
    content, answers = random_segy(5, 4, revision=0)
    check(saved(content, "a.segy"), answers)
    headers = {"inline": 9, "crossline": (29, 2), "cdp": 21}
    table = saved(content, "a.segy", headers=headers)
    assert values(table, "inline") == [row["field_record"] for row in answers]
    assert values(table, "crossline") == [row["trace_kind"] for row in answers]
    assert values(table, "cdp") == [row["cdp"] for row in answers]
    assert values(table, "cdp_x") == [None] * 5


@pytest.mark.parametrize(
    "headers", [9, {"a": 0}, {"a": 238}, {"a": (1, 3)}, {"": 1}, {"samples": 1}]
)
def test_wrong_header_places(tmp_path, headers):
    (tmp_path / "a.sgy").write_bytes(random_segy(1)[0])
    with pytest.raises(gpp.OptionError, match="예: headers="):
        gpp.read(tmp_path / "a.sgy", headers=headers)


def test_more_text_and_missing_count(saved):
    content, answers = random_segy(6, 5, more_text=2)
    check(saved(content, "a.sgy"), answers)
    # 파일 헤더에 표본의 수가 없으면 첫 트레이스의 것을 쓴다.
    traces = [(struct.pack(">114xH124x", 2), struct.pack(">2h", i, -i)) for i in range(3)]
    table = saved(segy(traces, 3, count=0), "a.sgy")
    assert [value.tolist() for value in values(table, "samples")] == [[0, 0], [1, -1], [2, -2]]


def test_broken_segy(saved):
    content, _ = random_segy(3)
    size = 240 + 36
    other = bytearray(content)
    struct.pack_into(">H", other, 3600 + size + 114, 5)
    for bad, words in [
        (b"", "SEG-Y 파일이 아닙니다"),
        (content[:-1], "나누어떨어지지"),
        (bytes(other), "2번째 트레이스는 표본이 5개"),
        (content[:3224] + b"\0\x04" + content[3226:], r"표본 형식\(4\)"),
        (content[:3504] + b"\xff\xff" + content[3506:], "길이가 적혀 있지"),
    ]:
        with pytest.raises(gpp.FileFormatError, match=words):
            saved(bad, "a.sgy")


# ------------------------------------------------------------------ 유전체


@pytest.mark.parametrize("chunk_size", CHUNKS)
@pytest.mark.parametrize("seed", range(4))
def test_fastq(saved, seed, chunk_size):
    content, answers = random_fastq(80, seed)
    check(saved(content, "a.fastq", chunk_size=chunk_size), answers)
    # 마지막 줄바꿈이 없거나 빈 줄이 더 있어도 같다. 품질이 빈 기록이면 줄바꿈이 있어야 네 줄이다.
    if answers[-1]["quality"]:
        check(saved(content.rstrip(b"\r\n"), "a.fq", chunk_size=chunk_size), answers)
    check(saved(content + b"\n\r\n\n\n\n", "a.fq", chunk_size=chunk_size), answers)


def test_empty_fastq(saved):
    for content in (b"", b"\n\n"):
        assert saved(content, "a.fastq").num_rows == 0


@pytest.mark.parametrize("chunk_size", CHUNKS)
def test_broken_fastq(saved, chunk_size):
    good, _ = random_fastq(20, 7)
    for bad, words in [
        (b">a\nACGT\n", "FASTA"),
        (b"PK\3\4", "FASTQ 파일이 아닙니다"),
        (good + b"@a\nAC\n+\nI\n", "길이가 다릅니다"),
        (good + b"@a\nAC\nGT\n+\n", "셋째 줄"),
        (good + b"a\nAC\n+\nII\n", "@로 시작하지"),
        (good + b"@a\nAC\n+\nI \n", "품질에 쓸 수 없는"),
        (good + b"@a\nAC\n+\n", "네 줄을 채우지"),
        (good + b"\n\n" + good, "@로 시작하지"),
        (good + b"@\xc7\xd1\nA\n+\nI\n", "UTF-8"),
    ]:
        with pytest.raises(gpp.FileFormatError, match=words):
            saved(bad, "a.fastq", chunk_size=chunk_size)


# ------------------------------------------------------------------ 웹 기록


@pytest.mark.parametrize("chunk_size", CHUNKS)
@pytest.mark.parametrize("seed", range(4))
def test_warc(saved, seed, chunk_size):
    content, answers = random_warc(120, seed)
    check(saved(content, "a.warc", chunk_size=chunk_size), answers)


def test_warc_dates(saved):
    """달마다의 마지막 날, 윤년, 담을 수 있는 해의 끝. 없는 날짜와 시각은 빈 값이다."""
    days = [(year, 2, day) for year in (1700, 1900, 2000, 2023, 2024) for day in (28, 29, 30)]
    days += [(2023, month, day) for month in range(14) for day in (0, 1, 30, 31, 32)]
    days += [(1677, 12, 31), (1678, 1, 1), (2261, 12, 31), (2262, 1, 1)]
    texts = [f"{year}-{month:02}-{day:02}T01:02:03Z" for year, month, day in days]
    texts += [f"2024-01-01T{time}Z" for time in ("23:59:59", "24:00:00", "00:60:00", "00:00:60")]
    expected = []
    for text in texts:
        try:
            moment = datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ") - datetime(1970, 1, 1)
            inside = 1678 <= int(text[:4]) <= 2261 and not text.endswith(":60Z")
            expected.append(moment // timedelta(seconds=1) * 10**9 if inside else None)
        except ValueError:
            expected.append(None)
    records = [
        warc_record([("WARC-Date", text.encode()), ("Content-Length", b"0")], b"")[0]
        for text in texts
    ]
    assert values(saved(b"".join(records), "a.warc"), "date") == expected


def test_empty_warc(saved):
    for content in (b"", b"\r\n\r\n"):
        assert saved(content, "a.warc").num_rows == 0


@pytest.mark.parametrize("chunk_size", CHUNKS)
def test_broken_warc(saved, chunk_size):
    good, _ = random_warc(10, 3)
    whole, _ = warc_record([("Content-Length", b"5")], b"12345")
    for bad, words in [
        (b"<html>", "WARC 파일이 아닙니다"),
        (good + whole[:-1], "중간에 끊겼"),
        (good + whole[:12], "중간에 끊겼"),
        (good + b"x" + whole, "WARC/로 시작하지"),
        (good + warc_record([], b"")[0], "Content-Length"),
        (good + warc_record([("Content-Length", b"-1")], b"")[0], "Content-Length"),
    ]:
        with pytest.raises(gpp.FileFormatError, match=words):
            saved(bad, "a.warc", chunk_size=chunk_size)


def test_bytes_to_text(tmp_path, rows):
    """UTF-8이 아닌 바이트는 무슨 글자인지 알 수 없어서 빈 값이다."""
    rng = random.Random(0)
    pieces = [
        b"a",
        "가".encode(),
        "😀".encode(),
        b"\xed\xa0\x80",
        b"\xc0\x80",
        b"\xf4\x90\x80\x80",
        b"\xff",
    ]
    cells = [None, b"", "한글".encode(), "한".encode()[:2]]
    cells += [b"".join(rng.choices(pieces[: rng.choice([3, 7])], k=3)) for _ in range(300)]

    def text(cell):
        try:
            return None if cell is None else cell.decode()
        except UnicodeDecodeError:
            return None

    pq.write_table(pa.table({"b": cells}), tmp_path / "in.parquet")
    data = gpp.read(tmp_path / "in.parquet")
    assert rows(data.select(t=col("b").to_text())) == [{"t": text(cell)} for cell in cells]
    good = [cell for cell in cells if cell is None or text(cell) is not None]
    pq.write_table(pa.table({"b": good}), tmp_path / "in.parquet")
    data = gpp.read(tmp_path / "in.parquet")
    assert rows(data.select(t=col("b").to_text())) == [{"t": text(cell)} for cell in good]


# ------------------------------------------------------------------ 압축


@pytest.mark.parametrize("read", [50, 1000, gunzip.READ])
@pytest.mark.parametrize("make, name", [(random_fastq, "a.fastq.gz"), (random_warc, "a.warc.gz")])
def test_zipped_the_same(saved, monkeypatch, make, name, read):
    """조각을 어디서 나누고 얼마씩 읽어도, 기록이 조각에 걸쳐 있어도 풀어서 읽은 것과 같다."""
    monkeypatch.setattr(gunzip, "READ", read)
    monkeypatch.setattr(gunzip, "split_count", lambda size: 5)
    content, answers = make(100, 11)
    rng = random.Random(read)
    for data in (gzip.compress(content), zipped(content, rng), zipped(content, rng, 5000)):
        for chunk_size in (300, 10**7):
            check(saved(data, name, chunk_size=chunk_size), answers)
    # 테이프의 크기에 맞춰 0을 채운 파일
    check(saved(gzip.compress(content) + bytes(99), name), answers)


def test_starts_that_only_look_like_one(tmp_path, monkeypatch):
    """압축된 내용 속에 조각의 시작과 같은 바이트가 있어도 속지 않는다."""
    monkeypatch.setattr(gunzip, "split_count", lambda size: 7)
    rng = random.Random(5)
    whole = [gzip.compress(b"fake" * 9), gunzip.MAGIC * 3, b"plain text " * 5]
    for _ in range(30):
        # 0단계로 압축하면 내용이 그대로 들어간다.
        parts = [b"".join(rng.choices(whole, k=4)) for _ in range(8)]
        data = b"".join(gzip.compress(part, 0) for part in parts)
        (tmp_path / "a.gz").write_bytes(data)
        content, found, place = b"".join(parts), b"", np.empty(97, np.uint8)
        with gunzip.Unzipped(tmp_path / "a.gz") as file:
            while size := file.readinto(place):
                found += place[:size].tobytes()
        assert found == content
        # 어디서든 이어 읽을 수 있다.
        with gunzip.Unzipped(tmp_path / "a.gz") as file:
            at = 0
            while size := file.readinto(place):
                at += size
                here = file.place(at - size // 2)
                if rng.random() < 0.2:
                    with gunzip.Unzipped(tmp_path / "a.gz", here) as again:
                        rest = place.copy()
                        size = again.readinto(rest)
                        assert rest[:size].tobytes() == content[here[2] : here[2] + size]


@pytest.mark.parametrize("most", [100, gunzip.MOST_AT_ONCE])
def test_continue_inside_a_long_piece(tmp_path, monkeypatch, most):
    """한 번에 읽는 양보다 긴 조각의 중간부터. 큰 유전체 파일은 대개 조각 하나다."""
    monkeypatch.setattr(gunzip, "READ", 500)
    monkeypatch.setattr(gunzip, "MOST_AT_ONCE", most)
    rng = random.Random(5)
    content = bytes(rng.choices(b"ACGT", k=9000))
    long = gzip.compress(content)
    (tmp_path / "a.gz").write_bytes(gzip.compress(b"") + b"\0" * 700 + long + long)
    for position in (0, 1, 4321, 8999, 9000, 9001, 18000):
        with gunzip.Unzipped(tmp_path / "a.gz") as file:
            _read(file, position)
            here = file.place(position)
        with gunzip.Unzipped(tmp_path / "a.gz", here) as again:
            assert _read(again, 20_000) == (content * 2)[position:]


def _read(file, size):
    """앞에서부터 size바이트. 그 전에 끝나면 있는 만큼."""
    out, filled = np.empty(size, np.uint8), 0
    while filled < size and (more := file.readinto(out[filled:])):
        filled += more
    return out[:filled].tobytes()


@pytest.mark.parametrize("read", [50, gunzip.READ])
def test_broken_gzip(saved, monkeypatch, read):
    monkeypatch.setattr(gunzip, "READ", read)
    content, _ = random_fastq(50, 1)
    one, many = gzip.compress(content), zipped(content, random.Random(1))
    for data in (one, many):
        middle = len(data) // 2
        for bad in (data[:-1], data[:middle], data + b"garbage"):
            with pytest.raises(gpp.FileFormatError, match="압축"):
                saved(bad, "a.fastq.gz")
        damaged = bytearray(data)
        damaged[-6] ^= 0xFF  # 푼 내용의 검사값
        with pytest.raises(gpp.FileFormatError, match="압축"):
            saved(bytes(damaged), "a.fastq.gz")


def test_very_well_packed(saved, monkeypatch):
    """조금만 풀어도 상한을 넘을 만큼 잘 압축된 파일."""
    monkeypatch.setattr(gunzip, "MOST_AT_ONCE", 1000)
    record = b"@a\n" + b"A" * 30_000 + b"\n+\n" + b"I" * 30_000 + b"\n"
    table = saved(gzip.compress(record * 5) + gzip.compress(record) * 3, "a.fastq.gz")
    assert values(table, "mean_quality") == [40.0] * 8


# ------------------------------------------------------------------ 이름과 여러 파일


def test_found_by_name_or_content(tmp_path):
    (tmp_path / "x").mkdir()
    for name in ("b.fastq.gz", "a.fq", "c.FASTQ"):
        content, _ = random_fastq(3, 1)
        (tmp_path / "x" / name).write_bytes(gzip.compress(content) if "gz" in name else content)
    assert gpp.read(tmp_path / "x").columns[0] == "name"
    (tmp_path / "points").write_bytes(random_las(3)[0])
    assert "intensity" in gpp.read(tmp_path / "points").columns
    (tmp_path / "a.csv.gz").write_bytes(gzip.compress(b"a\n1\n"))
    with pytest.raises(gpp.FileFormatError, match="읽을 수 없는 형식"):
        gpp.read(tmp_path / "a.csv.gz")


def test_several_files_of_different_revisions(tmp_path, rows):
    """규격이 달라 자리를 모르는 열은 그 파일에서만 빈 값이다."""
    answers = []
    for i, revision in enumerate((0, 1)):
        content, found = random_segy(3, i, revision=revision)
        (tmp_path / f"{i}.sgy").write_bytes(content)
        answers += found
    found = rows(gpp.read(tmp_path / "*.sgy").select("inline", "cdp_x", "samples"))
    for row, answer in zip(found, answers, strict=True):
        assert (row["inline"], row["cdp_x"]) == (answer["inline"], answer["cdp_x"])
        assert row["samples"].tolist() == answer["samples"]
