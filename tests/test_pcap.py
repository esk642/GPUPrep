import random
import re
import struct
import warnings

import pyarrow.parquet as pq
import pytest
from capture import (
    ethernet,
    file_header,
    interface,
    ipv4,
    ipv6,
    odd_packet,
    packet_block,
    record,
    section,
    tcp,
    udp,
)
from packet_rules import read_packet

import gpuprep as gpp


def one_packet(pcap, rows, packet, *, link_type=1, **options):
    (row,) = rows(pcap(file_header(link_type=link_type) + record(packet, **options)))
    return row


def test_tcp_packet(pcap, rows):
    packet = ethernet(ipv4(tcp(b"hello", 1234, 80), 6, "10.0.0.1", "192.168.0.9"))
    row = one_packet(pcap, rows, packet, seconds=1_700_000_000, fraction=250_000)

    assert row["timestamp"].timestamp() == 1_700_000_000.25
    assert row["length"] == row["captured_length"] == len(packet)
    assert row["protocol"] == "TCP"
    assert (row["src_ip"], row["src_port"]) == ("10.0.0.1", 1234)
    assert (row["dst_ip"], row["dst_port"]) == ("192.168.0.9", 80)
    assert row["payload"] == b"hello"


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("nano, nanoseconds", [(False, 123_456_000), (True, 123_456)])
def test_byte_order_and_time_unit(pcap, tmp_path, order, nano, nanoseconds):
    packet = record(ethernet(ipv4(udp(b"x"), 17)), order=order, fraction=123_456)
    pcap(file_header(order=order, nano=nano) + packet).write(tmp_path / "out.parquet")

    time = pq.read_table(tmp_path / "out.parquet")["timestamp"][0]
    assert time.value == 1_700_000_000 * 10**9 + nanoseconds


def test_vlan_tags_are_skipped(pcap, rows):
    row = one_packet(pcap, rows, ethernet(ipv4(udp(b"x"), 17), vlans=[10, 20]))
    assert (row["protocol"], row["dst_port"], row["payload"]) == ("UDP", 53, b"x")


def test_header_options_are_not_payload(pcap, rows):
    segment = tcp(b"data", options=b"\x01" * 12)
    row = one_packet(pcap, rows, ethernet(ipv4(segment, 6, options=b"\x01" * 8)))
    assert (row["dst_port"], row["payload"]) == (80, b"data")


def test_ethernet_padding_is_not_payload(pcap, rows):
    row = one_packet(pcap, rows, ethernet(ipv4(tcp(b"hi"), 6)).ljust(60, b"\0"))
    assert row["payload"] == b"hi"


def test_segmentation_offload_has_zero_ip_length(pcap, rows):
    row = one_packet(pcap, rows, ethernet(ipv4(tcp(b"big"), 6, total=0)))
    assert row["payload"] == b"big"


def test_tcp_header_fields(pcap, rows):
    segment = tcp(b"x", options=b"\x01\x02\x03\x04", seq=2**32 - 1, ack=2**31, flags=0x112)
    row = one_packet(pcap, rows, ethernet(ipv4(segment, 6)))
    assert {name: value for name, value in row.items() if name.startswith("tcp_")} == {
        "tcp_flags": 0x112,
        "tcp_seq": 2**32 - 1,
        "tcp_ack": 2**31,
        "tcp_window": 1024,
        "tcp_checksum": 0xBEEF,
        "tcp_options": b"\x01\x02\x03\x04",
    }
    assert one_packet(pcap, rows, ethernet(ipv4(tcp(), 6)))["tcp_options"] == b""


def test_only_tcp_has_tcp_fields(pcap, rows):
    for packet in (ipv4(udp(b"x" * 40), 17), ipv4(tcp(b"x" * 40), 6, offset=10)):
        row = one_packet(pcap, rows, ethernet(packet))
        assert all(value is None for name, value in row.items() if name.startswith("tcp_"))


def test_later_fragment_has_no_ports(pcap, rows):
    # TCP 헤더처럼 생긴 데이터지만 조각의 뒷부분이라 포트가 아니다.
    row = one_packet(pcap, rows, ethernet(ipv4(tcp(b"x"), 6, offset=100)))
    assert row["protocol"] == "TCP"
    assert row["src_port"] is None and row["dst_port"] is None
    assert row["payload"] == tcp(b"x")


def test_ipv6_extension_headers(pcap, rows):
    hop_by_hop = bytes([60, 0]) + bytes(6)
    destination = bytes([6, 1]) + bytes(14)
    packet = ipv6(hop_by_hop + destination + tcp(b"six"), 0, "2001:db8::a", "fe80::1")
    row = one_packet(pcap, rows, ethernet(packet, 0x86DD))
    assert (row["src_ip"], row["dst_ip"]) == ("2001:db8::a", "fe80::1")
    assert (row["protocol"], row["dst_port"], row["payload"]) == ("TCP", 80, b"six")


def test_ipv6_later_fragment_has_no_ports(pcap, rows):
    fragment = struct.pack("!BBHI", 17, 0, 100 << 3, 1)
    row = one_packet(pcap, rows, ethernet(ipv6(fragment + udp(b"x"), 44), 0x86DD))
    assert (row["protocol"], row["dst_port"]) == ("UDP", None)


def test_non_ip_packet_is_kept_with_empty_fields(pcap, rows):
    row = one_packet(pcap, rows, ethernet(bytes(28), ether_type=0x0806))
    assert row["length"] == 42
    empty = ["protocol", "src_ip", "dst_ip", "src_port", "dst_port", "payload"]
    assert all(row[name] is None for name in empty)


def test_unnamed_protocol(pcap, rows):
    assert one_packet(pcap, rows, ethernet(ipv4(b"x", 253)))["protocol"] == "IP-253"


@pytest.mark.parametrize(
    "link_type, header",
    [
        (101, b""),
        (228, b""),
        (113, bytes(14) + b"\x08\x00"),
        (276, b"\x08\x00" + bytes(18)),
    ],
)
def test_other_link_types(pcap, rows, link_type, header):
    row = one_packet(pcap, rows, header + ipv4(udp(b"x"), 17), link_type=link_type)
    assert (row["dst_port"], row["payload"]) == (53, b"x")


@pytest.mark.parametrize("link_type", [1, 101, 113, 228, 229, 276])
def test_odd_packets_follow_the_rules(pcap, rows, link_type):
    """이상한 패킷을 단순하게 만든 답(packet_rules.py)과 견준다."""
    rng = random.Random(link_type)
    order = rng.choice("<>")
    packets = [odd_packet(rng, link_type) for _ in range(3000)]
    content = b"".join(record(packet, order=order) for packet in packets)
    found = rows(pcap(file_header(order=order, link_type=link_type) + content))
    for number, (row, packet) in enumerate(zip(found, packets, strict=True), start=1):
        for name in ("timestamp", "length", "captured_length"):
            del row[name]
        assert row == read_packet(packet, link_type), f"{number}번째 {packet.hex()}"


def test_many_vlan_tags(pcap, rows):
    row = one_packet(pcap, rows, ethernet(ipv4(udp(b"x"), 17), vlans=[1] * 4000))
    assert (row["dst_port"], row["payload"]) == (53, b"x")


def test_link_type_can_carry_other_bits(pcap, rows):
    # 위쪽 비트에는 프레임 끝에 붙는 검사값(FCS)의 길이가 적히기도 한다.
    packet = ethernet(ipv4(udp(b"x"), 17))
    assert one_packet(pcap, rows, packet, link_type=0x54000001)["dst_port"] == 53


def test_packet_cut_at_every_byte(pcap, rows):
    """어디서 잘려도 멈추지 않고, 읽은 값은 온전한 패킷과 같아야 한다."""
    whole = ethernet(ipv4(tcp(b"payload"), 6), vlans=[5])
    cuts = [record(whole[:size], length=len(whole)) for size in range(len(whole) + 1)]
    *partial, full = rows(pcap(file_header() + b"".join(cuts)))

    assert full["payload"] == b"payload"
    for size, row in enumerate(partial):
        assert (row["length"], row["captured_length"]) == (len(whole), size)
        for name in full.keys() - {"timestamp", "length", "captured_length", "payload"}:
            assert row[name] in (None, full[name])
        assert row["payload"] is None or full["payload"].startswith(row["payload"])


def test_random_bytes_never_crash(pcap, rows):
    rng = random.Random(1)
    packets = []
    for _ in range(3000):
        noise = bytearray(rng.randbytes(rng.randrange(0, 120)))
        if len(noise) > 14:  # IP 해석까지 들어가도록 앞부분만 그럴듯하게 만든다
            noise[12:14] = rng.choice([b"\x08\x00", b"\x86\xdd", b"\x81\x00"])
            noise[14] = rng.choice([0x45, 0x46, 0x4F, 0x60, noise[14]])
        packets.append(record(bytes(noise)))
    assert len(rows(pcap(file_header() + b"".join(packets)))) == 3000


def test_file_without_packets(pcap, rows):
    data = pcap(file_header())
    assert rows(data) == []
    assert rows(data.group_by("src_ip").agg(n=gpp.count())) == []


def test_file_ending_inside_a_packet(pcap, rows):
    whole = record(ethernet(ipv4(udp(b"x"), 17)))
    data = pcap(file_header() + whole + whole[:-3])
    with pytest.warns(gpp.TruncatedFileWarning, match="온전한 패킷 1개"):
        assert len(rows(data)) == 1


def test_corrupted_length_reports_position(pcap, tmp_path):
    good = record(b"x" * 60)
    bad = struct.pack("<IIII", 0, 0, 0xFFFFFFF0, 60) + b"x" * 60
    data = pcap(file_header() + good + bad)

    with pytest.raises(gpp.FileFormatError, match="2번째 패킷.*100바이트"):
        data.write(tmp_path / "out.parquet", progress=False)
    assert [path.name for path in tmp_path.iterdir()] == ["capture.pcap"]


@pytest.mark.parametrize("is_pcapng", [False, True])
def test_the_part_before_the_damage_can_be_read(pcap, rows, is_pcapng):
    """오류가 알려준 대로 자르면 앞의 패킷은 경고 없이 읽힌다."""
    packet = ethernet(ipv4(udp(b"x"), 17))
    if is_pcapng:
        content = section() + interface() + packet_block(packet) * 3
        damage = struct.pack("<III", 6, 13, 0) + bytes(20)
    else:
        content = file_header() + record(packet) * 3
        damage = struct.pack("<IIII", 0, 0, 0xFFFFFFF0, 60)
    # PCAPNG는 앞부분을 미리 살펴봐서 열 때 알린다.
    with pytest.raises(gpp.FileFormatError, match="앞의 3개만 쓰려면") as caught:
        rows(pcap(content + damage))
    (size,) = re.findall(r"head -c (\d+) ", str(caught.value))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert len(rows(pcap((content + damage)[: int(size)]))) == 3


@pytest.mark.parametrize(
    "content, message",
    [
        (b"\x0a\x0d\x0d\x0a" + bytes(40), "구역 머리글.*다시 받거나"),
        (b"\x1f\x8b" + bytes(40), "gzip -dc"),
        (b"time,price\n1,2\n", "PCAP 파일이 아닙니다.*확장자를 맞게"),
        (b"", "PCAP 파일이 아닙니다. 비었거나"),
        (file_header()[:10], "중간에 끊겼습니다.*다시 받거나"),
        (file_header(link_type=127), "LINKTYPE 127"),
    ],
)
def test_unsupported_files_are_explained(pcap, content, message):
    with pytest.raises(gpp.FileFormatError, match=message):
        pcap(content)
