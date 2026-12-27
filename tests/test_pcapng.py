"""PCAPNG 읽기. 같은 패킷을 담은 PCAP과 결과가 같아야 한다."""

import random
import struct
from datetime import datetime, timedelta, timezone

import pyarrow.parquet as pq
import pytest
from capture import (
    block,
    ethernet,
    file_header,
    interface,
    ipv4,
    odd_packet,
    packet_block,
    random_traffic,
    record,
    records_of,
    section,
    tcp,
    udp,
)
from packet_rules import read_packet

import gpuprep as gpp

PACKET = ethernet(ipv4(tcp(b"hello"), 6))
TOO_LONG = packet_block(PACKET)[:20] + struct.pack("<I", 5000) + packet_block(PACKET)[24:]


@pytest.fixture
def pcapng(tmp_path):
    def open_capture(*blocks, **options):
        path = tmp_path / "capture.pcapng"
        path.write_bytes(b"".join(blocks))
        return gpp.read(path, **options)

    return open_capture


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("chunk_size", [1, 5000, None])
def test_same_as_pcap(pcapng, pcap, rows, order, chunk_size):
    capture = random_traffic(500 if chunk_size == 1 else 3000)
    rng = random.Random(0)
    blocks = [section(order=order), interface(order=order)]
    for seconds, fraction, length, packet in records_of(capture):
        ticks = seconds * 1_000_000 + fraction
        old = rng.random() < 0.3
        blocks.append(packet_block(packet, ticks, length=length, order=order, old=old))
        if rng.random() < 0.1:  # 모르는 종류의 블록은 건너뛴다.
            blocks.append(block(rng.choice([4, 5, 0xBAD, 0x80000001]), bytes(24), order=order))
    assert rows(pcapng(*blocks, chunk_size=chunk_size)) == rows(pcap(capture))


@pytest.mark.parametrize("chunk_size", [1, None])
def test_each_interface_has_its_own_link_and_clock(pcapng, rows, chunk_size):
    raw = ipv4(udp(b"raw", src=7), 17)
    cooked = b"\0\0\0\1\0\6" + bytes(8) + b"\x08\0" + ipv4(udp(b"sll", src=8), 17)
    second = 1_700_000_000
    data = pcapng(
        section(),
        interface(),
        interface(link_type=101, unit=9),
        interface(link_type=113, unit=0x80 | 20, offset=second),
        packet_block(PACKET, second * 10**6 + 5),
        packet_block(raw, second * 10**9 + 7000, device=1),
        packet_block(cooked, 3 << 19, device=2),
        # 새 구역에서는 바이트 순서도 장치도 처음부터다.
        section(order=">"),
        interface(link_type=101, unit=3, order=">"),
        packet_block(raw, second * 10**3 + 9, order=">"),
        chunk_size=chunk_size,
    )
    found = rows(data.select("src_port", "payload", "timestamp"))
    assert [(row["src_port"], row["payload"]) for row in found] == [
        (1234, b"hello"),
        (7, b"raw"),
        (8, b"sll"),
        (7, b"raw"),
    ]
    start = datetime.fromtimestamp(second, timezone.utc)
    micro = [5, 7, 1_500_000, 9000]
    assert [row["timestamp"] for row in found] == [
        start + timedelta(microseconds=number) for number in micro
    ]


@pytest.mark.parametrize("seed", range(6))
def test_mixed_blocks_follow_the_rules(pcapng, tmp_path, device, seed):
    """구역, 장치, 옛 블록, 시각 없는 블록을 섞은 파일을 파이썬으로 따로 구한 답과 견준다."""
    rng = random.Random(seed)
    blocks, expected = [], []
    for _ in range(4):
        order = rng.choice("<>")
        blocks.append(section(order=order))
        devices = []
        for number in range(150):
            if not number or rng.random() < 0.03:
                link, snaplen = rng.choice([1, 101, 113, 228, 276]), rng.choice([0, 64])
                unit, offset = rng.choice([None, 3, 9, 12, 0x80 | 20]), rng.choice([None, -5, 100])
                options = {"snaplen": snaplen, "unit": unit, "offset": offset, "order": order}
                blocks.append(interface(link_type=link, **options))
                devices.append((link, snaplen, unit, offset))
            if rng.random() < 0.1:
                kind = rng.choice([4, 5, 0xBAD, 0x80000001])
                blocks.append(block(kind, rng.randbytes(rng.randrange(40)), order=order))
            is_simple = rng.random() < 0.2  # 시각도 장치 번호도 없는 블록. 첫 장치의 것이다.
            device_number = 0 if is_simple else rng.randrange(len(devices))
            link, snaplen, unit, offset = devices[device_number]
            packet = odd_packet(rng, link)
            length = len(packet) + rng.choice([0, 0, 500]) * (not is_simple)
            nanoseconds = None
            if is_simple:
                packet = packet[: snaplen or None]
                blocks.append(block(3, struct.pack(order + "I", length) + packet, order=order))
            else:
                ticks = rng.getrandbits(40)
                per_second = 10 ** (6 if unit is None else unit) if unit != 0x80 | 20 else 2**20
                nanoseconds = ticks * 10**9 // per_second + (offset or 0) * 10**9
                options = {"device": device_number, "length": length, "order": order}
                blocks.append(packet_block(packet, ticks, old=rng.random() < 0.3, **options))
            row = {"timestamp": nanoseconds, "length": length, "captured_length": len(packet)}
            expected.append(row | read_packet(packet, link))
    for chunk_size in (500, None):
        path = tmp_path / "out.parquet"
        data = pcapng(*blocks, chunk_size=chunk_size)
        data.write(path, progress=False, device=device, overwrite=True)
        table = pq.read_table(path)
        times = table["timestamp"].cast("int64").to_pylist()
        found = [
            {"timestamp": time, **row}
            for time, row in zip(times, table.drop(["timestamp"]).to_pylist(), strict=True)
        ]
        assert found == expected


UNITS = [0, 3, 6, 9, 12, 25, 127, *(0x80 | n for n in (0, 1, 10, 30, 32, 33, 45, 63, 64, 127))]


@pytest.mark.parametrize("offset", [None, 10**9, -(10**9)])
def test_time_units(pcapng, tmp_path, device, offset):
    """모든 단위를 파이썬의 큰 정수로 구한 값과 견준다."""
    rng = random.Random(0)
    blocks, expected = [section()], []
    for number, unit in enumerate(UNITS):
        blocks.append(interface(unit=unit, offset=offset))
        per_second = 2 ** (unit & 127) if unit & 128 else 10**unit
        for ticks in [0, 1, 2**64 - 1, *(rng.getrandbits(rng.randrange(1, 65)) for _ in range(40))]:
            blocks.append(packet_block(PACKET, ticks, device=number))
            nanoseconds = ticks * 10**9 // per_second
            total = nanoseconds + (offset or 0) * 10**9
            near = nanoseconds < 2**63 - 2 * 10**9 and total < 2**63
            expected.append(total if near else None)
    path = tmp_path / "out.parquet"
    pcapng(*blocks).select("timestamp").write(path, progress=False, device=device)
    assert pq.read_table(path)["timestamp"].cast("int64").to_pylist() == expected


def test_simple_packets_have_no_time(pcapng, rows):
    simple = [
        block(3, struct.pack("<I", len(PACKET) + extra) + PACKET[: len(PACKET) - cut])
        for extra, cut in [(0, 0), (0, 0), (100, 2)]
    ]
    for chunk_size in (1, None):
        data = pcapng(section(), interface(), *simple, chunk_size=chunk_size)
        found = rows(data.select("timestamp", "length", "captured_length", "payload"))
        assert [list(row.values()) for row in found[:2]] == [
            [None, len(PACKET), len(PACKET), b"hello"]
        ] * 2
        assert found[2]["length"] == len(PACKET) + 100 and found[2]["payload"][:3] == b"hel"
    limited = pcapng(section(), interface(snaplen=20), simple[0])
    assert rows(limited.select("captured_length")) == [{"captured_length": 20}]


def test_a_pcap_name_can_hide_pcapng(tmp_path, rows):
    folder = tmp_path / "mixed"
    folder.mkdir()
    ticks = 1_700_000_000 * 10**6
    (folder / "1.pcap").write_bytes(file_header() + record(PACKET))
    (folder / "2.pcap").write_bytes(section() + interface() + packet_block(PACKET, ticks))
    (folder / "3.pcapng").write_bytes(section() + interface() + packet_block(PACKET, ticks))
    first, *others = rows(gpp.read(folder))
    assert others == [first, first]


def test_no_packets(pcapng, rows):
    assert rows(pcapng(section(), interface(), block(5, bytes(12)))) == []
    assert rows(pcapng(section())) == []


def test_file_ending_inside_a_packet(pcapng, rows):
    whole = [section(), interface(), packet_block(PACKET)]
    with pytest.warns(gpp.TruncatedFileWarning, match="온전한 패킷 1개"):
        assert len(rows(pcapng(*whole, packet_block(PACKET)[:-3]))) == 1


@pytest.mark.parametrize(
    "blocks, message",
    [
        ([section()[:20]], "첫 블록이 중간에"),
        ([section(version=2)], "버전"),
        ([section(), interface(link_type=189), packet_block(PACKET)], "LINKTYPE 189"),
        ([section(), packet_block(PACKET)], "장치 번호"),
        ([section(), interface(), packet_block(PACKET, device=1)], "장치 번호"),
        ([section(), interface(), packet_block(PACKET)[:-4] + b"\1\0\0\0"], "1번째 패킷.*길이"),
        ([section(), interface(), struct.pack("<III", 6, 13, 0) + bytes(20)], "길이"),
        # 저장된 길이가 블록보다 길면 다음 블록을 패킷으로 착각한다.
        ([section(), interface(), TOO_LONG], "길이"),
    ],
)
def test_problems_are_explained(pcapng, blocks, message):
    with pytest.raises(gpp.FileFormatError, match=message):
        pcapng(*blocks)


def test_problems_far_inside_are_found_while_reading(pcapng, rows):
    many = [packet_block(bytes(1000))] * 500
    unused = pcapng(section(), interface(), interface(link_type=189), *many)
    assert len(rows(unused.select("length"))) == 500
    broken = pcapng(section(), interface(), *many, packet_block(PACKET, device=9))
    with pytest.raises(gpp.FileFormatError, match="501번째 패킷"):
        rows(broken)


def test_random_damage_gives_the_same_answer(tmp_path, device):
    """망가진 파일도 멈추거나 죽지 않고, CPU와 GPU가 같은 결과나 같은 오류를 낸다."""
    rng = random.Random(3)
    whole = section() + interface() + interface(link_type=101, unit=9)
    for seconds, fraction, _, packet in records_of(random_traffic(40)):
        whole += packet_block(packet, seconds * 10**6 + fraction, device=rng.randrange(2))
    path, out = tmp_path / "bad.pcapng", tmp_path / "out.parquet"

    def outcome(where, chunk_size):
        try:
            data = gpp.read(path, chunk_size=chunk_size)
            data.write(out, device=where, progress=False, overwrite=True)
        except gpp.GPUPrepError as error:
            return str(error)
        return pq.read_table(out)

    read = 0
    for _ in range(60 if device == "cpu" else 25):
        damaged = bytearray(whole[: rng.choice([len(whole), rng.randrange(40, len(whole))])])
        for _ in range(rng.choice([1, 3])):
            damaged[rng.randrange(28, len(damaged))] = rng.randrange(256)
        path.write_bytes(damaged)
        results = [outcome("cpu", None), outcome(device, None), outcome(device, 100)]
        assert results[0] == results[1] == results[2]
        read += not isinstance(results[0], str)
    assert read > 3
