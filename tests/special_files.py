"""테스트용 라이다, 지진파, 유전체, 웹 기록 파일을 바이트 단위로 만들고, 정답도 함께 준다.

정답은 만들 때 넣은 값에서 파이썬만으로 구한다. 패키지의 코드도, 다른 해석기도 쓰지 않는다.
"""

import gzip
import random
import struct
from datetime import datetime, timedelta, timezone
from fractions import Fraction

# ------------------------------------------------------------------ LAS

SIZES = {0: 20, 1: 28, 2: 26, 3: 34, 4: 57, 5: 63, 6: 30, 7: 36, 8: 38, 9: 59, 10: 67}
TIMED = {1, 3, 4, 5, 6, 7, 8, 9, 10}
COLORED = {2: 20, 3: 28, 5: 28, 7: 30, 8: 30, 10: 30}
SCALE, OFFSET = (0.01, 0.001, 0.25), (635577.79, -12.5, 0.0)


def extra(name, code, *, missing=None, scale=None, offset=None, size=0):
    """덧붙인 값 하나의 설명. size는 뜻을 적지 않은 바이트의 길이다."""
    options = (missing is not None) | (scale is not None) << 3 | (offset is not None) << 4
    kind = "d" if code in (9, 10) else "Q" if code % 2 else "q"
    return (
        struct.pack("<2xBB32s4x", code, size or options, name.encode())
        + struct.pack("<" + kind + "16x", missing or 0)
        + bytes(48)
        + struct.pack("<d16x", scale or 0)
        + struct.pack("<d16x", offset or 0)
        + bytes(32)
    )


def las(kind, points, extras=(), extra_bytes=lambda i: b"", version=4):
    """points는 las_point()가 준 바이트들이다."""
    points = [point + extra_bytes(i) for i, point in enumerate(points)]
    size = len(points[0]) if points else SIZES[kind] + len(extra_bytes(0))
    records = b""
    if extras:
        content = b"".join(extras)
        records = struct.pack("<2x16sHH32x", b"LASF_Spec", 4, len(content)) + content
    head = 375 if version == 4 else 227
    header = bytearray(head)
    header[:4], header[24:26] = b"LASF", bytes([1, version])
    struct.pack_into("<HII", header, 94, head, head + len(records), bool(records))
    old_count = 0 if version == 4 and kind >= 6 else len(points)
    struct.pack_into("<BHI", header, 104, kind, size, old_count)
    struct.pack_into("<6d", header, 131, *SCALE, *OFFSET)
    if version == 4:
        struct.pack_into("<Q", header, 247, len(points))
    return bytes(header) + records + b"".join(points)


def las_point(kind, rng):
    """(점 하나의 바이트, 그 행의 정답)."""
    row = {}
    whole = [
        rng.choice([0, -1, 2**31 - 1, -(2**31), rng.randrange(-(10**6), 10**6)]) for _ in "xyz"
    ]
    for name, value, scale, offset in zip("xyz", whole, SCALE, OFFSET, strict=True):
        row[name] = value * scale + offset
    row["intensity"] = rng.randrange(65536)
    a, b, c = (rng.randrange(256) for _ in range(3))
    user, source = rng.randrange(256), rng.randrange(65536)
    data = struct.pack("<3iHB", *whole, row["intensity"], a)
    if kind < 6:
        angle = rng.randrange(-128, 128)
        row |= {"return_number": a % 8, "number_of_returns": a // 8 % 8, "classification": b % 32}
        row |= {"scan_direction": a // 64 % 2 == 1, "edge_of_flight_line": a >= 128}
        row |= {"synthetic": b // 32 % 2 == 1, "key_point": b // 64 % 2 == 1, "withheld": b >= 128}
        row["scan_angle"] = float(angle)
        data += struct.pack("<BbBH", b, angle, user, source)
    else:
        angle = rng.randrange(-30000, 30001)
        row |= {"return_number": a % 16, "number_of_returns": a // 16, "classification": c}
        row |= {"scanner_channel": b // 16 % 4, "scan_direction": b // 64 % 2 == 1}
        row |= {"edge_of_flight_line": b >= 128, "synthetic": b % 2 == 1}
        row |= {
            "key_point": b // 2 % 2 == 1,
            "withheld": b // 4 % 2 == 1,
            "overlap": b // 8 % 2 == 1,
        }
        row["scan_angle"] = angle * 0.006
        data += struct.pack("<BBBhH", b, c, user, angle, source)
    row |= {"user_data": user, "point_source_id": source}
    if kind in TIMED:
        row["gps_time"] = rng.choice([0.0, rng.uniform(-1e9, 1e9), 5e-324])
        data += struct.pack("<d", row["gps_time"])
    if kind in COLORED:
        colors = {name: rng.randrange(65536) for name in ("red", "green", "blue")}
        row |= colors
        data += struct.pack("<3H", *colors.values())
    if kind in (8, 10):
        row["nir"] = rng.randrange(65536)
        data += struct.pack("<H", row["nir"])
    return data + rng.randbytes(SIZES[kind] - len(data)), row


def random_las(rows, seed=0, kind=3):
    rng = random.Random(seed)
    points = [las_point(kind, rng) for _ in range(rows)]
    return las(kind, [data for data, _ in points]), [row for _, row in points]


# ------------------------------------------------------------------ SEG-Y

HEADERS = {
    "trace_in_line": (1, "i"),
    "trace_in_file": (5, "i"),
    "field_record": (9, "i"),
    "trace_number": (13, "i"),
    "source_point": (17, "i"),
    "cdp": (21, "i"),
    "cdp_trace": (25, "i"),
    "trace_kind": (29, "h"),
    "offset": (37, "i"),
    "delay_ms": (109, "h"),
    "sample_interval_us": (117, "H"),
    "year": (157, "h"),
    "day_of_year": (159, "h"),
    "hour": (161, "h"),
    "minute": (163, "h"),
    "second": (165, "h"),
    "inline": (189, "i"),
    "crossline": (193, "i"),
}
SCALED = {
    "receiver_elevation": (41, 69),
    "source_elevation": (45, 69),
    "source_x": (73, 71),
    "source_y": (77, 71),
    "receiver_x": (81, 71),
    "receiver_y": (85, 71),
    "cdp_x": (181, 71),
    "cdp_y": (185, 71),
}
SAMPLES = {1: "I", 2: "i", 3: "h", 5: "f", 6: "d", 8: "b", 10: "I", 11: "H", 16: "B"}


def ibm(bits):
    """IBM 소수의 비트를 가장 가까운 float32로. 분수로 정확히 구한다."""
    value = Fraction(bits & 0xFFFFFF, 1 << 24) * Fraction(16) ** ((bits >> 24 & 127) - 64)
    try:
        # double에는 언제나 정확히 담긴다.
        [value] = struct.unpack("<f", struct.pack("<f", float(value)))
    except OverflowError:
        value = float("inf")
    return -value if bits >> 31 else value


def segy(traces, code=1, *, count, order=">", revision=1, more_text=0, written=None):
    """traces는 (240바이트 헤더, 표본의 바이트)들이다."""
    header = bytearray(3600)
    struct.pack_into(order + "h", header, 3220, count if written is None else written)
    struct.pack_into(order + "h", header, 3224, code)
    header[3500] = revision
    struct.pack_into(order + "h", header, 3504, more_text)
    return bytes(header) + bytes(3200 * more_text) + b"".join(map(b"".join, traces))


def random_segy(rows, seed=0, code=1, *, count=9, order=">", revision=1, **options):
    rng = random.Random(seed)
    traces, answers = [], []
    for _ in range(rows):
        header, row = bytearray(rng.randbytes(240)), {}
        struct.pack_into(order + "H", header, 114, rng.choice([0, count]))
        for at in (69, 71):
            struct.pack_into(order + "h", header, at - 1, rng.choice([0, 1, -10, 100, -(2**15)]))
        for name, (at, kind) in HEADERS.items():
            [row[name]] = struct.unpack_from(order + kind, header, at - 1)
        for name, (at, scalar_at) in SCALED.items():
            [value] = struct.unpack_from(order + "i", header, at - 1)
            [scalar] = struct.unpack_from(order + "h", header, scalar_at - 1)
            row[name] = value * scalar / 1.0 if scalar > 0 else value / -scalar if scalar else value
        if not revision:
            row |= dict.fromkeys(("inline", "crossline", "cdp_x", "cdp_y"))
        kind = SAMPLES[code]
        content = rng.randbytes(count * struct.calcsize(kind))
        if code in (5, 6):  # 무작위 비트에는 NaN이 섞인다. 견주기 쉽게 평범한 수로 한다.
            content = struct.pack(
                f"{order}{count}{kind}", *(rng.uniform(-9, 9) for _ in range(count))
            )
        row["samples"] = list(struct.unpack(f"{order}{count}{kind}", content))
        if code == 1:
            row["samples"] = [ibm(bits) for bits in row["samples"]]
        traces.append((bytes(header), content))
        answers.append(row)
    return segy(traces, code, count=count, order=order, revision=revision, **options), answers


# ------------------------------------------------------------------ gzip


def zipped(content, rng, longest=200):
    """아무 데서나 나눠 따로 압축한 조각들을 이은 것. 빈 조각도 섞인다."""
    pieces, at = [], 0
    while at < len(content):
        size = rng.choice([0, rng.randrange(1, longest + 1)])
        pieces.append(gzip.compress(content[at : at + size], rng.choice([0, 1, 6])))
        at += size
    return b"".join(pieces) or gzip.compress(b"")


# ------------------------------------------------------------------ FASTQ


def random_fastq(rows, seed=0):
    rng = random.Random(seed)
    lines, answers = [], []
    for i in range(rows):
        name = rng.choice(["", f"SRR{i}.1", "읽기/1", "@+"])
        described = rng.choice([None, "", "length=100", " 두 칸", "탭\t뒤"])
        sequence = "".join(rng.choices("ACGTN", k=rng.choice([0, 1, 7, 150])))
        quality = "".join(chr(rng.randrange(33, 127)) for _ in sequence)
        first = name if described is None else name + rng.choice(" \t") + described
        plus = rng.choice(["", first])
        end = rng.choice(["\n", "\r\n"])
        lines += [text + end for text in ("@" + first, sequence, "+" + plus, quality)]
        total = sum(ord(letter) - 33 for letter in quality)
        answers.append(
            {
                "name": name,
                "description": described,
                "sequence": sequence,
                "quality": quality,
                "mean_quality": total / len(quality) if quality else None,
            }
        )
    return "".join(lines).encode(), answers


# ------------------------------------------------------------------ WARC

TYPES = ["response", "request", "metadata", "warcinfo", "resource"]


def warc_record(headers, content, end="\r\n"):
    """headers는 (이름, 바이트로 된 값)의 목록이다. (바이트, 헤더의 바이트)를 준다."""
    lines = [b"WARC/1.0", *(name.encode() + b":" + value for name, value in headers)]
    head = b"".join(line + end.encode() for line in [*lines, b""])
    return head + content, head


def random_warc(rows, seed=0):
    rng = random.Random(seed)
    parts, answers = [b"\r\n" * rng.randrange(2)], []
    for i in range(rows):
        kind, end = rng.choice(TYPES), rng.choice(["\r\n", "\r\n", "\n"])
        row = dict.fromkeys(
            ("type", "url", "date", "record_id", "content_type", "ip_address", "payload_type")
        )
        row |= {"type": kind, "record_id": f"<urn:uuid:{i}>"}
        headers = [("WARC-Type", b" " + kind.encode()), ("WARC-Record-ID", b"<urn:uuid:%d>" % i)]
        if rng.random() < 0.8:
            row["url"] = url = rng.choice(["http://예.kr/a?b=c:d", "x", ""])
            headers.append(("warc-target-uri", f" \t<{url}> ".encode()))
        moment = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(
            seconds=rng.randrange(-9 * 10**9, 9 * 10**9)
        )
        digits = rng.choice([0, 1, 3, 6, 9])
        fraction = rng.randrange(10**digits) if digits else 0
        text = f"{moment:%Y-%m-%dT%H:%M:%S}" + (f".{fraction:0{digits}}" if digits else "") + "Z"
        seconds = int((moment - datetime(1970, 1, 1, tzinfo=timezone.utc)).total_seconds())
        row["date"] = seconds * 10**9 + fraction * 10 ** (9 - digits)
        if rng.random() < 0.2:  # 뜻을 하나로 정할 수 없는 것
            row["date"], text = None, rng.choice(["2024-02", "2024-02-30T00:00:00Z", "", text[:-1]])
        headers.append(("WARC-Date", text.encode()))
        if rng.random() < 0.3:
            row["ip_address"] = "10.0.0.1"
            headers += [("WARC-IP-Address", b"10.0.0.1"), ("WARC-IP-Address", b"10.0.0.2")]
        if rng.random() < 0.2:  # UTF-8이 아니거나 다음 줄로 이어지는 값은 빈 값이다.
            bad = rng.choice([b"\xc7\xd1", b"text/html" + end.encode() + b" more"])
            headers.append(("WARC-Identified-Payload-Type", bad))

        body = rng.randbytes(rng.choice([0, 3, 400]))
        head = status = http_type = None
        if kind in ("response", "request") and rng.random() < 0.9:
            row["content_type"] = f"application/http; msgtype={kind}"
            first, status = rng.choice(
                [
                    (b"HTTP/1.1 200 OK", 200),
                    (b"HTTP/2  404", 404),
                    (b"HTTP/1.1 20 OK", None),
                    (b"HTTP/1.1 2000", None),
                    (b"GET / HTTP/1.1", None),
                ]
            )
            http = [first, b"X: 1"]
            if rng.random() < 0.7:
                http_type = "text/html; charset=UTF-8"
                http.insert(rng.randrange(1, 3), b"content-TYPE: " + http_type.encode())
            head = b"".join(line + end.encode() for line in [*http, b""])
            if rng.random() < 0.1:  # 헤더만 있고 끝났다는 빈 줄이 없다.
                head, body = head[: -len(end)], b""
        elif rng.random() < 0.5:
            row["content_type"] = "application/warc-fields"
        if row["content_type"] is not None:
            headers.append(("Content-Type", b" " + row["content_type"].encode()))
        content = (head or b"") + body
        headers.append(("Content-Length", b" %d" % len(content)))
        data, row["headers"] = warc_record(headers, content, end)
        row |= {"http_status": status, "http_content_type": http_type}
        row |= {"http_headers": head, "body": body}
        parts += [data, end.encode() * 2]
        answers.append(row)
    return b"".join(parts), answers
