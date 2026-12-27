"""패킷 바이트에서 IP 주소, 포트, 페이로드를 꺼낸다.

해석하는 규칙은 패킷 하나를 처음부터 끝까지 따라가는 _decode() 하나에 있다. gpu.py의 커널이 이것과
한 줄씩 맞대어지니 함께 고친다. 번호와 크기는 여기에만 적고, 커널에는 gpu.py가 넣어 준다.

캡처가 잘렸거나 헤더가 이상한 패킷이 있으므로, 읽기 전에 항상 그 위치가 패킷 안에
있는지 확인한다. 확인할 수 없는 값은 추측하지 않고 빈 값으로 둔다.
"""

import numpy as np
import pyarrow as pa
from numba import njit

from gpuprep.text import gathered, packed
from gpuprep.threads import over_rows

SCHEMA = pa.schema(
    [
        ("protocol", pa.string()),
        ("src_ip", pa.string()),
        ("dst_ip", pa.string()),
        ("src_port", pa.uint16()),
        ("dst_port", pa.uint16()),
        ("tcp_flags", pa.uint16()),
        ("tcp_seq", pa.int64()),
        ("tcp_ack", pa.int64()),
        ("tcp_window", pa.uint16()),
        ("tcp_checksum", pa.uint16()),
        ("tcp_options", pa.binary()),
        ("payload", pa.binary()),
    ]
)

ETHERNET, LINUX_SLL, LINUX_SLL2 = 1, 113, 276
LINK_TYPES = {
    ETHERNET: "Ethernet",
    101: "Raw IP",
    228: "Raw IPv4",
    229: "Raw IPv6",
    LINUX_SLL: "Linux cooked (SLL)",
    LINUX_SLL2: "Linux cooked v2 (SLL2)",
}

# 링크 헤더에서 (다음 프로토콜 번호가 있는 위치, 헤더 길이). Raw IP에는 링크 헤더가 없다.
LINK_HEADERS = {ETHERNET: (12, 14), LINUX_SLL: (14, 16), LINUX_SLL2: (0, 20)}
LINK_TABLE = np.array([LINK_HEADERS.get(kind, (0, 0)) for kind in LINK_TYPES], np.int32)

IPV4, IPV6 = 0x0800, 0x86DD
VLAN_TAGS = (0x8100, 0x88A8, 0x9100)

TCP, UDP = 6, 17
PROTOCOL_NAMES = {
    1: "ICMP",
    2: "IGMP",
    4: "IPv4",
    TCP: "TCP",
    UDP: "UDP",
    41: "IPv6",
    47: "GRE",
    50: "ESP",
    51: "AH",
    58: "ICMPv6",
    89: "OSPF",
    103: "PIM",
    112: "VRRP",
    132: "SCTP",
}

FRAGMENT_HEADER, AUTH_HEADER = 44, 51
# Hop-by-Hop, Routing, Fragment, AH, Destination Options, Mobility, HIP, Shim6
IPV6_EXTENSIONS = (0, 43, FRAGMENT_HEADER, AUTH_HEADER, 60, 135, 139, 140)

UNKNOWN = -1

PACKET_HEADER_SIZE = 16

# 헤더의 앞 8바이트가 초와 소수부가 아니라 나노초 하나라는 뜻(blocks.py). fraction_ns 자리에 넣는다.
WHOLE_NANOSECONDS = 0
# 시각을 모르는 패킷의 나노초.
NO_TIME = -(2**63)

# 가장 긴 IP 주소 글자 (ffff:ffff:ffff:ffff:ffff:ffff:255.255.255.255)
LONGEST_ADDRESS = 45
# 패킷 하나를 해석하며 적는 바이트의 어림값. 스레드 몇 개로 나눌지 정하는 데 쓴다.
BYTES_PER_PACKET = 128


class CpuDecoder:
    def __init__(self, schema, big_endian, fraction_ns, link_type):
        self._schema = schema
        self._big_endian = big_endian
        self._fraction_ns = fraction_ns
        self._link = list(LINK_TYPES).index(link_type) if link_type is not None else 0

    def allocate(self, size):
        return np.empty(size, np.uint8)

    def close(self):
        pass

    def decode(self, data, headers, links=None):
        """links는 패킷마다의 링크 종류가 LINK_TYPES에서 몇 번째인지. 없으면 모두 link_type이다."""
        rows = len(headers)
        if not rows:
            return pa.RecordBatch.from_pylist([], schema=self._schema)
        if links is None:
            links = np.full(rows, self._link, np.uint8)
        wants_inside = not set(SCHEMA.names).isdisjoint(self._schema.names)

        timestamp, length, captured_length, seq, ack = np.zeros((5, rows), np.int64)
        payload_start, payload_size, options_start, options_size = np.zeros((4, rows), np.int64)
        src, dst = np.zeros((2, rows, 2), np.uint64)
        src_port, dst_port, flags, window, checksum = np.zeros((5, rows), np.uint16)
        version, protocol = np.zeros((2, rows), np.int16)
        has_time, has_ports, has_tcp, has_options, has_payload = np.zeros((5, rows), np.bool_)

        def work(first, last):
            _decode(
                *(first, last, data, headers, self._big_endian, self._fraction_ns),
                *(links, LINK_TABLE, wants_inside),
                *(timestamp, length, captured_length, version, protocol, src, dst),
                *(has_ports, src_port, dst_port, has_payload, payload_start, payload_size),
                *(has_tcp, flags, seq, ack, window, checksum),
                *(has_options, options_start, options_size, has_time),
            )

        over_rows(work, rows, rows * BYTES_PER_PACKET)

        # 고른 열만 만든다. 페이로드처럼 큰 열은 쓰지 않으면 복사하지 않는다.
        columns = {
            "timestamp": lambda: pa.array(timestamp, mask=~has_time).cast(
                pa.timestamp("ns", "UTC")
            ),
            "length": lambda: pa.array(length),
            "captured_length": lambda: pa.array(captured_length),
            "protocol": lambda: protocol_names(protocol),
            "src_ip": lambda: _addresses(version, src),
            "dst_ip": lambda: _addresses(version, dst),
            "src_port": lambda: pa.array(src_port, mask=~has_ports),
            "dst_port": lambda: pa.array(dst_port, mask=~has_ports),
            "tcp_flags": lambda: pa.array(flags, mask=~has_tcp),
            "tcp_seq": lambda: pa.array(seq, mask=~has_tcp),
            "tcp_ack": lambda: pa.array(ack, mask=~has_tcp),
            "tcp_window": lambda: pa.array(window, mask=~has_tcp),
            "tcp_checksum": lambda: pa.array(checksum, mask=~has_tcp),
            "tcp_options": lambda: gathered(
                data, options_start, options_size, has_options, pa.binary()
            ),
            "payload": lambda: gathered(
                data, payload_start, payload_size, has_payload, pa.binary()
            ),
        }
        made = [columns[name]() for name in self._schema.names]
        return pa.record_batch(made, schema=self._schema)


@njit(inline="always")
def read16(data, at):
    return np.int64(data[at]) << 8 | np.int64(data[at + 1])


@njit(inline="always")
def read32(data, at, big_endian):
    a, b = np.int64(data[at]), np.int64(data[at + 1])
    c, d = np.int64(data[at + 2]), np.int64(data[at + 3])
    return a << 24 | b << 16 | c << 8 | d if big_endian else d << 24 | c << 16 | b << 8 | a


@njit(inline="always")
def read64(data, at):
    return np.uint64(read32(data, at, True) << 32 | read32(data, at + 4, True))


@njit(cache=True, nogil=True)
def _decode(
    first,
    last,
    data,
    headers,
    big_endian,
    fraction_ns,
    links,
    link_table,
    wants_inside,
    timestamp,
    length,
    captured_length,
    version,
    protocol,
    src,
    dst,
    has_ports,
    src_port,
    dst_port,
    has_payload,
    payload_start,
    payload_size,
    has_tcp,
    flags,
    seq,
    ack,
    window,
    checksum,
    has_options,
    options_start,
    options_size,
    has_time,
):
    """first번째부터 last번째 앞까지의 패킷. 결과를 적을 배열들은 0으로 채워져 있어야 한다."""
    for row in range(first, last):
        header = headers[row]
        captured = read32(data, header + 8, big_endian)
        if fraction_ns == WHOLE_NANOSECONDS:
            time = read32(data, header, False) | read32(data, header + 4, False) << 32
        else:
            time = read32(data, header, big_endian) * 1_000_000_000
            time += read32(data, header + 4, big_endian) * fraction_ns
        timestamp[row] = time
        has_time[row] = time != NO_TIME
        captured_length[row] = captured
        length[row] = read32(data, header + 12, big_endian)
        protocol[row] = UNKNOWN
        if not wants_inside:
            continue

        type_at, link_size = link_table[links[row], 0], link_table[links[row], 1]
        start = header + PACKET_HEADER_SIZE
        end = start + captured
        ip = start + link_size
        kind = 0
        if link_size == 0:
            number = data[start] >> 4 if start < end else 0
            kind = IPV4 if number == 4 else IPV6 if number == 6 else 0
        elif ip <= end:
            kind = read16(data, start + type_at)
        # VLAN 태그(4바이트)는 여러 겹일 수 있다. 태그의 뒤 2바이트가 진짜 다음 프로토콜이다.
        while kind in VLAN_TAGS:
            ip += 4
            kind = read16(data, ip - 2) if ip <= end else 0

        if kind == IPV4 and ip + 20 <= end:
            size = np.int64(data[ip] & 0x0F) * 4
            if data[ip] >> 4 != 4 or size < 20:
                continue
            version[row] = 4
            total = read16(data, ip + 2)
            following = np.int64(data[ip + 9])
            is_first = read16(data, ip + 6) & 0x1FFF == 0
            src[row, 1] = read32(data, ip + 12, True)
            dst[row, 1] = read32(data, ip + 16, True)
        elif kind == IPV6 and ip + 40 <= end:
            size = 40
            if data[ip] >> 4 != 6:
                continue
            version[row] = 6
            total = read16(data, ip + 4)
            total += 40 if total else 0
            following = np.int64(data[ip + 6])
            is_first = True
            src[row, 0], src[row, 1] = read64(data, ip + 8), read64(data, ip + 16)
            dst[row, 0], dst[row, 1] = read64(data, ip + 24), read64(data, ip + 32)
        else:
            continue
        # 네트워크 카드가 나중에 쪼갤 큰 패킷(TSO)은 길이가 0으로 캡처된다.
        if total and ip + total < end:
            end = ip + total

        # IPv6의 확장 헤더를 건너뛰어 진짜 프로토콜을 찾는다. 첫 조각이 아니면 그 뒤는 조각난
        # 데이터라서 헤더로 읽으면 안 된다.
        at = ip + size
        while version[row] == 6 and is_first and following in IPV6_EXTENSIONS:
            if at + 8 > end:
                following = UNKNOWN
                break
            size = (np.int64(data[at + 1]) + 1) * 8
            if following == AUTH_HEADER:
                size = (np.int64(data[at + 1]) + 2) * 4
            elif following == FRAGMENT_HEADER:
                size = 8
                is_first = read16(data, at + 2) >> 3 == 0
            following = np.int64(data[at])
            at += size
        protocol[row] = following
        if following == UNKNOWN:
            continue

        # 첫 조각이 아니면 TCP나 UDP의 헤더가 없다. 읽으면 데이터를 포트로 착각한다.
        is_tcp, is_udp = following == TCP and is_first, following == UDP and is_first
        if (is_tcp or is_udp) and at + 4 <= end:
            has_ports[row] = True
            src_port[row] = read16(data, at)
            dst_port[row] = read16(data, at + 2)
        # 페이로드는 TCP와 UDP면 그 헤더 다음부터, 나머지는 IP 헤더 다음부터다.
        if is_tcp:
            if at + 20 > end:
                continue
            has_tcp[row] = True
            seq[row] = read32(data, at + 4, True)
            ack[row] = read32(data, at + 8, True)
            # 플래그는 9비트다. 앞의 4비트는 헤더 길이, 다음 3비트는 쓰지 않는다.
            flags[row] = read16(data, at + 12) & 0x01FF
            window[row] = read16(data, at + 14)
            checksum[row] = read16(data, at + 16)
            size = np.int64(data[at + 12] >> 4) * 4
            if size < 20:
                continue
            if at + size <= end:
                has_options[row] = True
                options_start[row] = at + 20
                options_size[row] = size - 20
            at += size
        elif is_udp:
            if at + 8 > end:
                continue
            size = read16(data, at + 4)
            if size >= 8 and at + size < end:
                end = at + size
            at += 8
        if at <= end:
            has_payload[row] = True
            payload_start[row] = at
            payload_size[row] = end - at


def protocol_names(numbers):
    # 번호는 -1(UNKNOWN)부터 255까지뿐이라 표를 만들어 두고 고르기만 한다.
    names = [None, *(PROTOCOL_NAMES.get(number, f"IP-{number}") for number in range(256))]
    return pa.array(names, pa.string()).take(pa.array(numbers.astype(np.int64) - UNKNOWN))


def _addresses(version, address):
    rows = len(version)

    def work(first, last):
        return _write_addresses(version[first:last], address[first:last])

    parts = over_rows(work, rows, rows * LONGEST_ADDRESS)
    sizes = np.concatenate([sizes for _, sizes in parts])
    ends = np.concatenate([[0], np.cumsum(sizes)])
    return packed(np.concatenate([text for text, _ in parts]), ends, version != 0)


@njit(cache=True, nogil=True)
def _write_addresses(version, address):
    """(글자들을 이은 바이트, 행마다의 크기). 글자 모양은 inet_ntop과 같다."""
    text = np.empty(len(version) * LONGEST_ADDRESS, np.uint8)
    sizes = np.zeros(len(version), np.int64)
    to = 0
    for row in range(len(version)):
        begin = to
        if version[row] == 4:
            to = _put_ipv4(text, to, address[row, 1])
        if version[row] == 6:
            to = _put_ipv6(text, to, address[row, 0], address[row, 1])
        sizes[row] = to - begin
    return text[:to], sizes


@njit(cache=True, nogil=True)
def _put_hex(text, to, value):
    started = False
    for shift in (12, 8, 4, 0):
        digit = value >> shift & 15
        if digit or started or shift == 0:
            started = True
            text[to] = 48 + digit if digit < 10 else 87 + digit
            to += 1
    return to


@njit(cache=True, nogil=True)
def _put_ipv4(text, to, address):
    for shift in (24, 16, 8, 0):
        value = np.int64(address >> np.uint64(shift) & np.uint64(255))
        if value >= 100:
            text[to] = 48 + value // 100
            to += 1
        if value >= 10:
            text[to] = 48 + value // 10 % 10
            to += 1
        text[to] = 48 + value % 10
        to += 1
        if shift:
            text[to] = 46  # .
            to += 1
    return to


@njit(cache=True, nogil=True)
def _put_ipv6(text, to, high, low):
    words = np.empty(8, np.int64)
    for i in range(4):
        words[i] = high >> np.uint64(48 - 16 * i) & np.uint64(0xFFFF)
        words[i + 4] = low >> np.uint64(48 - 16 * i) & np.uint64(0xFFFF)
    # 가장 긴 0 구간을 ::로 줄이고, 길이가 같으면 앞의 것을 줄인다. 하나뿐인 0은 줄이지 않는다.
    best, longest, size = -1, 1, 0
    for i in range(8):
        size = 0 if words[i] else size + 1
        if size > longest:
            best, longest = i + 1 - size, size
    for i in range(8):
        if best >= 0 and best <= i < best + longest:
            if i == best:
                text[to] = 58  # :
                to += 1
            continue
        if i:
            text[to] = 58
            to += 1
        # ::1.2.3.4와 ::ffff:1.2.3.4는 뒤를 IPv4 모양으로 쓴다.
        if i == 6 and best == 0 and (longest == 6 or (longest == 5 and words[5] == 0xFFFF)):
            return _put_ipv4(text, to, low)
        to = _put_hex(text, to, words[i])
    if best >= 0 and best + longest == 8:
        text[to] = 58
        to += 1
    return to
