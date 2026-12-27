"""패킷 하나를 파이썬으로 단순하게 읽은 답. formats/pcap/의 cpu.py와 gpu.py가 맞는지 보는 기준이다.

둘끼리만 견주면 똑같이 틀린 것을 못 찾는다. 그래서 여기서는 그 코드의 표나 함수를 가져다 쓰지 않고,
규칙을 따로 적는다.
"""

import socket
import struct

COLUMNS = ["protocol", "src_ip", "dst_ip", "src_port", "dst_port", "payload"]
TCP_COLUMNS = ["flags", "seq", "ack", "window", "checksum", "options"]
NAMES = {1: "ICMP", 2: "IGMP", 4: "IPv4", 6: "TCP", 17: "UDP", 41: "IPv6", 47: "GRE", 50: "ESP"}
NAMES |= {51: "AH", 58: "ICMPv6", 89: "OSPF", 103: "PIM", 112: "VRRP", 132: "SCTP"}


def read_packet(packet, link_type):
    """IP 주소부터 페이로드까지의 열. 읽을 수 없는 값은 None이다."""
    row = dict.fromkeys(COLUMNS + [f"tcp_{name}" for name in TCP_COLUMNS])
    ip = without_link_header(packet, link_type)
    if ip and ip[0] >> 4 == 4:
        found = read_ipv4(ip, row)
    elif ip and ip[0] >> 4 == 6:
        found = read_ipv6(ip, row)
    else:
        found = None
    if found is None:
        return row
    number, inside, is_first = found
    row["protocol"] = NAMES.get(number, f"IP-{number}")
    if number == 6 and is_first:
        read_tcp(inside, row)
    elif number == 17 and is_first:
        read_udp(inside, row)
    else:
        row["payload"] = inside
    return row


def without_link_header(packet, link_type):
    """IP 헤더부터의 바이트. IP가 아니거나 적힌 종류와 버전이 다르면 None."""
    if link_type in (101, 228, 229):
        return packet
    kind_at, size = {1: (12, 14), 113: (14, 16), 276: (0, 20)}[link_type]
    if len(packet) < size:
        return None
    kind, rest = packet[kind_at : kind_at + 2], packet[size:]
    while kind in (b"\x81\x00", b"\x88\xa8", b"\x91\x00"):
        if len(rest) < 4:
            return None
        kind, rest = rest[2:4], rest[4:]
    version = {b"\x08\x00": 4, b"\x86\xdd": 6}.get(kind)
    return rest if rest and rest[0] >> 4 == version else None


def read_ipv4(ip, row):
    """(프로토콜 번호, IP 헤더 다음의 바이트, 첫 조각인지)"""
    size = (ip[0] & 15) * 4
    if len(ip) < 20 or size < 20:
        return None
    total, _, fragment, _, number = struct.unpack("!HHHBB", ip[2:10])
    row["src_ip"], row["dst_ip"] = socket.inet_ntoa(ip[12:16]), socket.inet_ntoa(ip[16:20])
    whole = ip[:total] if total else ip  # 길이 0은 나중에 쪼갤 큰 패킷이다.
    # 헤더의 길이부터 잘못됐으면 그 뒤에 무엇이 있는지 알 수 없다.
    return number, whole[size:] if size <= len(whole) else None, fragment & 0x1FFF == 0


def read_ipv6(ip, row):
    if len(ip) < 40:
        return None
    size, number = struct.unpack("!HB", ip[4:7])
    row["src_ip"] = socket.inet_ntop(socket.AF_INET6, ip[8:24])
    row["dst_ip"] = socket.inet_ntop(socket.AF_INET6, ip[24:40])
    rest = ip[40:][:size] if size else ip[40:]
    is_first = True
    while number in (0, 43, 44, 51, 60, 135, 139, 140) and is_first:
        if rest is None or len(rest) < 8:
            return None
        skipped = (rest[1] + 1) * 8
        if number == 51:
            skipped = (rest[1] + 2) * 4
        if number == 44:
            skipped = 8
            is_first = struct.unpack("!H", rest[2:4])[0] // 8 == 0
        number, rest = rest[0], rest[skipped:] if skipped <= len(rest) else None
    return number, rest, is_first


def read_tcp(inside, row):
    if inside is None or len(inside) < 4:
        return
    row["src_port"], row["dst_port"] = struct.unpack("!HH", inside[:4])
    if len(inside) < 20:
        return
    seq, ack, flags, window, checksum = struct.unpack("!IIHHH", inside[4:18])
    row |= {"tcp_seq": seq, "tcp_ack": ack, "tcp_flags": flags & 0x1FF}
    row |= {"tcp_window": window, "tcp_checksum": checksum}
    size = flags >> 12 << 2
    if 20 <= size <= len(inside):
        row["tcp_options"], row["payload"] = inside[20:size], inside[size:]


def read_udp(inside, row):
    if inside is None or len(inside) < 4:
        return
    row["src_port"], row["dst_port"] = struct.unpack("!HH", inside[:4])
    if len(inside) >= 8:
        (size,) = struct.unpack("!H", inside[4:6])
        row["payload"] = inside[8:size] if size >= 8 else inside[8:]
