"""테스트용 패킷과 PCAP 파일을 바이트 단위로 직접 만든다.

패킷 라이브러리를 쓰면 이상한 패킷을 만들기 어렵고, 무엇이 들어 있는지도 가려진다.
"""

import random
import socket
import struct


def ethernet(payload, ether_type=0x0800, vlans=()):
    tags = b"".join(struct.pack("!HH", 0x8100, vlan) for vlan in vlans)
    return b"\x02" * 6 + b"\x04" * 6 + tags + struct.pack("!H", ether_type) + payload


def ipv4(payload, protocol, src="10.0.0.1", dst="10.0.0.2", *, options=b"", offset=0, total=None):
    """offset은 조각의 위치(8바이트 단위), total은 길이 필드를 일부러 틀리게 할 때 쓴다."""
    size = 20 + len(options)
    header = struct.pack(
        "!BBHHHBBH4s4s",
        0x40 | size // 4,
        0,
        size + len(payload) if total is None else total,
        1,
        offset,
        64,
        protocol,
        0,
        socket.inet_aton(src),
        socket.inet_aton(dst),
    )
    return header + options + payload


def ipv6(payload, next_header, src="2001:db8::1", dst="2001:db8::2"):
    return (
        struct.pack("!IHBB", 6 << 28, len(payload), next_header, 64)
        + socket.inet_pton(socket.AF_INET6, src)
        + socket.inet_pton(socket.AF_INET6, dst)
        + payload
    )


def tcp(payload=b"", src=1234, dst=80, options=b"", *, seq=0, ack=0, flags=0x18):
    data_offset = (20 + len(options)) // 4 << 12
    header = struct.pack("!HHIIHHHH", src, dst, seq, ack, data_offset | flags, 1024, 0xBEEF, 0)
    return header + options + payload


def udp(payload=b"", src=5000, dst=53):
    return struct.pack("!HHHH", src, dst, 8 + len(payload), 0) + payload


def file_header(*, order="<", nano=False, link_type=1):
    magic = 0xA1B23C4D if nano else 0xA1B2C3D4
    return struct.pack(order + "IHHiIII", magic, 2, 4, 0, 0, 65535, link_type)


def record(packet, *, order="<", seconds=1_700_000_000, fraction=0, length=None):
    """length를 주면 원래 더 길었는데 뒷부분이 잘린 패킷이 된다."""
    length = len(packet) if length is None else length
    return struct.pack(order + "IIII", seconds, fraction, len(packet), length) + packet


def random_traffic(number, seed=0):
    """여러 종류가 섞인 트래픽. 일부는 뒷부분이 잘려 있다."""
    rng = random.Random(seed)
    hosts4 = [f"10.0.{rng.randrange(256)}.{rng.randrange(256)}" for _ in range(20)]
    hosts6 = [f"2001:db8::{rng.randrange(1, 65536):x}" for _ in range(20)]
    # 상위 프로토콜로 해석되지 않는 포트만 써서 전송 계층까지만 비교한다.
    ports = [40001, 40002, 40003, 40004]

    records = []
    for i in range(number):
        data = rng.randbytes(rng.choice([0, 1, 5, 40, 300, 1400]))
        src, dst = rng.sample(ports, 2)
        kind = rng.choice(["tcp", "tcp", "tcp", "udp", "udp", "icmp"])
        body, protocol = {
            "tcp": (tcp(data, src, dst, options=b"\x01" * rng.choice([0, 4, 12])), 6),
            "udp": (udp(data, src, dst), 17),
            "icmp": (b"\x08\x00\x00\x00\x00\x01\x00\x01" + data, 1),
        }[kind]

        if rng.random() < 0.3:
            packet = ipv6(body, 58 if kind == "icmp" else protocol, *rng.sample(hosts6, 2))
            ether_type = 0x86DD
        else:
            options = b"\x01" * rng.choice([0, 0, 0, 8])
            packet = ipv4(body, protocol, *rng.sample(hosts4, 2), options=options)
            ether_type = 0x0800
        if rng.random() < 0.05:
            packet, ether_type = b"\x00\x01\x08\x00\x06\x04\x00\x01" + bytes(20), 0x0806  # ARP

        frame = ethernet(packet, ether_type, vlans=[7] * rng.choice([0, 0, 0, 1, 2]))
        frame = frame.ljust(60, b"\0")
        # IP 헤더(Ethernet 14 + VLAN 8 + IPv6 40)까지는 남긴다. 그 안에서 잘리면 우리는 모두
        # 빈 값으로 두지만 tshark는 읽힌 주소까지 보여줘서 비교할 수 없다.
        cut = rng.random() < 0.1 and len(frame) > 62
        captured = frame[: rng.randrange(62, len(frame))] if cut else frame
        records.append(
            record(
                captured,
                seconds=1_700_000_000 + i // 100,
                fraction=rng.randrange(1_000_000),
                length=len(frame),
            )
        )
    return file_header() + b"".join(records)


def odd_packet(rng, link_type):
    """태그, 확장 헤더, 조각, 틀린 길이, 잘림을 섞은 패킷 하나. 바이트가 망가진 것도 있다."""
    data = rng.randbytes(rng.choice([0, 0, 1, 7, 30, 200]))
    protocol = rng.choice([6, 6, 6, 17, 17, 17, 1, 58, 47, rng.randrange(256)])
    if protocol == 6:
        options = rng.randbytes(rng.choice([0, 0, 4, 12, 40]))
        flags, numbers = (
            rng.getrandbits(12),
            {"seq": rng.getrandbits(32), "ack": rng.getrandbits(32)},
        )
        body = tcp(data, options=options, flags=flags, **numbers)
        if rng.random() < 0.2:  # 헤더의 길이를 틀리게 적는다.
            body = body[:12] + bytes([rng.randrange(256)]) + body[13:]
    elif protocol == 17:
        body = udp(data)
        if rng.random() < 0.4:
            sizes = 0, 7, 8, len(body) - 1, len(body) + 5, rng.randrange(65536)
            body = body[:4] + struct.pack("!H", max(rng.choice(sizes), 0)) + body[6:]
    else:
        body = data
    if rng.random() < 0.2:
        body = body[: rng.randrange(24)]

    if rng.random() < 0.5:
        kind, packet = 0x0800, _odd_ipv4(rng, body, protocol)
    else:
        kind, packet = 0x86DD, _odd_ipv6(rng, body, protocol)
    if rng.random() < 0.05:
        kind = rng.choice([0x0806, 0x0800, 0x86DD])
    tags = rng.choices([0x8100, 0x88A8, 0x9100], k=rng.choice([0, 0, 0, 1, 2, 3]))
    kinds = [struct.pack("!H", kind) for kind in [*tags, kind]]
    rest = b"".join(rng.randbytes(2) + kind for kind in kinds[1:]) + packet
    if link_type == 1:
        packet = rng.randbytes(12) + kinds[0] + rest
    elif link_type == 113:
        packet = rng.randbytes(14) + kinds[0] + rest
    elif link_type == 276:
        packet = kinds[0] + rng.randbytes(18) + rest

    if rng.random() < 0.2:
        packet = packet.ljust(60, b"\0")
    if rng.random() < 0.3:
        packet = packet[: rng.randrange(len(packet) + 1)]
    if rng.random() < 0.1 and packet:
        packet = bytearray(packet)
        packet[rng.randrange(len(packet))] = rng.randrange(256)
    return bytes(packet)


def _odd_ipv4(rng, body, protocol):
    options = rng.randbytes(rng.choice([0, 0, 0, 4, 40]))
    size = 20 + len(options)
    totals = 0, 10, size, size + len(body) // 2, size + len(body) + 9, rng.randrange(65536)
    packet = ipv4(
        body,
        protocol,
        socket.inet_ntoa(rng.randbytes(4)),
        socket.inet_ntoa(rng.randbytes(4)),
        options=options,
        # 앞의 3비트는 "쪼개지 말 것"과 "조각이 더 있음"이다.
        offset=rng.choice([0, 0, 0, 0x2000, 0x4000, 1, 0x2001, rng.randrange(65536)]),
        total=rng.choice([None, None, None, rng.choice(totals)]),
    )
    return bytes([rng.randrange(256)]) + packet[1:] if rng.random() < 0.1 else packet


def _odd_ipv6(rng, body, protocol):
    for _ in range(rng.choice([0, 0, 0, 1, 1, 2, 5])):
        kind = rng.choice([0, 43, 44, 51, 60, 135, 139, 140])
        units = rng.choice([0, 1, 1, 2, rng.randrange(256)])
        size = 8 if kind == 44 else (units + 2) * 4 if kind == 51 else (units + 1) * 8
        # 조각 헤더의 셋째와 넷째 바이트는 위치(13비트)와 "조각이 더 있음"(1비트)이다.
        place = struct.pack("!H", rng.choice([0, 0, 1, 1, 8, rng.randrange(65536)]))
        body = bytes([protocol, units]) + place + rng.randbytes(size - 4) + body
        protocol = kind
    addresses = [bytes(16), bytes(15) + b"\1", bytes(10) + b"\xff\xff" + rng.randbytes(4)]
    addresses += [rng.randbytes(16), bytes(12) + rng.randbytes(4)]
    addresses += [bytes(rng.choice([0, 0, 0, 5]) for _ in range(16)) for _ in range(6)]
    src, dst = (socket.inet_ntop(socket.AF_INET6, a) for a in rng.sample(addresses, 2))
    packet = ipv6(body, protocol, src, dst)
    if rng.random() < 0.3:
        sizes = 0, 1, 8, len(body) // 2, len(body) + 3, rng.randrange(65536)
        packet = packet[:4] + struct.pack("!H", rng.choice(sizes)) + packet[6:]
    return bytes([rng.randrange(256)]) + packet[1:] if rng.random() < 0.1 else packet


def block(kind, body, *, order="<"):
    """PCAPNG의 블록 하나."""
    body += bytes(-len(body) % 4)
    size = struct.pack(order + "I", len(body) + 12)
    return struct.pack(order + "I", kind) + size + body + size


def section(*, order="<", version=1):
    body = struct.pack(order + "IHHq", 0x1A2B3C4D, version, 0, -1)
    return block(0x0A0D0D0A, body, order=order)


def interface(*, link_type=1, snaplen=0, unit=None, offset=None, order="<"):
    """unit은 if_tsresol의 바이트 그대로, offset은 시각에 더할 초."""
    options = struct.pack(order + "HH4s", 2, 3, b"eth\0")
    if unit is not None:
        options += struct.pack(order + "HHB3x", 9, 1, unit)
    if offset is not None:
        options += struct.pack(order + "HHq", 14, 8, offset)
    options += struct.pack(order + "HH", 0, 0)
    return block(1, struct.pack(order + "HHI", link_type, 0, snaplen) + options, order=order)


def packet_block(packet, ticks=0, *, device=0, length=None, order="<", old=False):
    length = len(packet) if length is None else length
    device = struct.pack(order + "HH", device, 0) if old else struct.pack(order + "I", device)
    head = device + struct.pack(
        order + "IIII", ticks >> 32, ticks & 0xFFFFFFFF, len(packet), length
    )
    comment = b"" if old else struct.pack(order + "HH8sHH", 1, 5, b"hello\0\0\0", 0, 0)
    return block(2 if old else 6, head + packet + bytes(-len(packet) % 4) + comment, order=order)


def records_of(capture):
    """PCAP 바이트에서 (초, 소수부, 원래 길이, 패킷)을 차례로 꺼낸다."""
    at = 24
    while at < len(capture):
        seconds, fraction, captured, length = struct.unpack("<IIII", capture[at : at + 16])
        yield seconds, fraction, length, capture[at + 16 : at + 16 + captured]
        at += 16 + captured
