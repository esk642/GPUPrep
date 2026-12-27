"""cpu.py와 같은 일을 GPU에서 한다. 결과는 완전히 같아야 한다.

패킷 하나를 GPU 스레드 하나가 맡아 헤더를 처음부터 끝까지 따라간다. decode와 주소를 쓰는 함수는
cpu.py의 _decode와 _put_ipv4, _put_ipv6을 한 줄씩 옮긴 것이니 함께 고친다.
"""

import cupy as cp
import numpy as np
import pyarrow as pa

from gpuprep.formats.pcap import cpu
from gpuprep.gpu.columns import Text, number_column, pack_masks, text_columns
from gpuprep.gpu.kernels import Kernels, PinnedMemory, launch
from gpuprep.gpu.table import GpuColumn, GpuTable

KERNELS = Kernels(
    "".join(
        f"#define {name} {getattr(cpu, name)}\n"
        for name in (
            *("PACKET_HEADER_SIZE", "WHOLE_NANOSECONDS", "UNKNOWN", "LONGEST_ADDRESS"),
            *("IPV4", "IPV6", "TCP", "UDP", "FRAGMENT_HEADER", "AUTH_HEADER"),
        )
    )
    + f"#define NO_TIME (-{2**63 - 1}LL - 1)\n"
    + f"#define IS_VLAN_TAG(kind) ({' || '.join(f'kind == {tag}' for tag in cpu.VLAN_TAGS)})\n"
    + "#define IS_EXTENSION(number) "
    + f"({' || '.join(f'number == {number}' for number in cpu.IPV6_EXTENSIONS)})\n"
    + r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;
#define ROW ((i64)blockIdx.x * blockDim.x + threadIdx.x)

__device__ i64 read16(const u8 *data, i64 at) { return (i64)data[at] << 8 | data[at + 1]; }
__device__ i64 read32(const u8 *data, i64 at, bool big_endian) {
    const i64 a = data[at], b = data[at + 1], c = data[at + 2], d = data[at + 3];
    return big_endian ? a << 24 | b << 16 | c << 8 | d : d << 24 | c << 16 | b << 8 | a;
}
__device__ u64 read64(const u8 *data, i64 at) {
    return (u64)read32(data, at, true) << 32 | (u64)read32(data, at + 4, true);
}

// 읽기 전에 항상 그 위치가 패킷 안(end)인지 확인한다. GPU는 범위를 넘겨 읽어도 멈추지 않고
// 옆 패킷의 값을 줄 수 있다. 결과를 적을 배열들은 0으로 채워져 있어야 한다.
extern "C" __global__ void decode(
    const u8 *data, const i64 *headers, i64 rows, int big_endian, i64 fraction_ns,
    const u8 *links, int one_link, const int *link_table, int wants_inside,
    i64 *timestamp, i64 *length, i64 *captured_length,
    u8 *version, short *protocol, u64 *src, u64 *dst,
    u8 *has_ports, u16 *src_port, u16 *dst_port,
    u8 *has_payload, i64 *payload_start, i64 *payload_size,
    u8 *has_tcp, u16 *flags, i64 *seq, i64 *ack, u16 *window, u16 *checksum,
    u8 *has_options, i64 *options_start, i64 *options_size, u8 *has_time)
{
    const i64 row = ROW;
    if (row >= rows) return;

    const i64 header = headers[row];
    const i64 captured = read32(data, header + 8, big_endian);
    i64 time;
    if (fraction_ns == WHOLE_NANOSECONDS) {
        time = read32(data, header, false) | read32(data, header + 4, false) << 32;
    } else {
        time = read32(data, header, big_endian) * 1000000000LL;
        time += read32(data, header + 4, big_endian) * fraction_ns;
    }
    timestamp[row] = time;
    has_time[row] = time != NO_TIME;
    captured_length[row] = captured;
    length[row] = read32(data, header + 12, big_endian);
    protocol[row] = UNKNOWN;
    if (!wants_inside) return;

    const int link = links ? links[row] : one_link;
    const int type_at = link_table[2 * link], link_size = link_table[2 * link + 1];
    const i64 start = header + PACKET_HEADER_SIZE;
    i64 end = start + captured;
    i64 ip = start + link_size;
    i64 kind = 0;
    if (link_size == 0) {
        const int number = start < end ? data[start] >> 4 : 0;
        kind = number == 4 ? IPV4 : number == 6 ? IPV6 : 0;
    } else if (ip <= end) {
        kind = read16(data, start + type_at);
    }
    // VLAN 태그(4바이트)는 여러 겹일 수 있다. 태그의 뒤 2바이트가 진짜 다음 프로토콜이다.
    while (IS_VLAN_TAG(kind)) {
        ip += 4;
        kind = ip <= end ? read16(data, ip - 2) : 0;
    }

    i64 size, total;
    int following;
    bool is_first;
    if (kind == IPV4 && ip + 20 <= end) {
        size = (data[ip] & 0x0F) * 4;
        if (data[ip] >> 4 != 4 || size < 20) return;
        version[row] = 4;
        total = read16(data, ip + 2);
        following = data[ip + 9];
        is_first = (read16(data, ip + 6) & 0x1FFF) == 0;
        src[2 * row + 1] = read32(data, ip + 12, true);
        dst[2 * row + 1] = read32(data, ip + 16, true);
    } else if (kind == IPV6 && ip + 40 <= end) {
        size = 40;
        if (data[ip] >> 4 != 6) return;
        version[row] = 6;
        total = read16(data, ip + 4);
        total += total ? 40 : 0;
        following = data[ip + 6];
        is_first = true;
        src[2 * row] = read64(data, ip + 8);   src[2 * row + 1] = read64(data, ip + 16);
        dst[2 * row] = read64(data, ip + 24);  dst[2 * row + 1] = read64(data, ip + 32);
    } else {
        return;
    }
    // 네트워크 카드가 나중에 쪼갤 큰 패킷(TSO)은 길이가 0으로 캡처된다.
    if (total && ip + total < end) end = ip + total;

    // IPv6의 확장 헤더를 건너뛰어 진짜 프로토콜을 찾는다. 첫 조각이 아니면 그 뒤는 조각난
    // 데이터라서 헤더로 읽으면 안 된다.
    i64 at = ip + size;
    while (version[row] == 6 && is_first && IS_EXTENSION(following)) {
        if (at + 8 > end) { following = UNKNOWN; break; }
        size = ((i64)data[at + 1] + 1) * 8;
        if (following == AUTH_HEADER) {
            size = ((i64)data[at + 1] + 2) * 4;
        } else if (following == FRAGMENT_HEADER) {
            size = 8;
            is_first = read16(data, at + 2) >> 3 == 0;
        }
        following = data[at];
        at += size;
    }
    protocol[row] = following;
    if (following == UNKNOWN) return;

    // 첫 조각이 아니면 TCP나 UDP의 헤더가 없다. 읽으면 데이터를 포트로 착각한다.
    const bool is_tcp = following == TCP && is_first, is_udp = following == UDP && is_first;
    if ((is_tcp || is_udp) && at + 4 <= end) {
        has_ports[row] = 1;
        src_port[row] = read16(data, at);
        dst_port[row] = read16(data, at + 2);
    }
    // 페이로드는 TCP와 UDP면 그 헤더 다음부터, 나머지는 IP 헤더 다음부터다.
    if (is_tcp) {
        if (at + 20 > end) return;
        has_tcp[row] = 1;
        seq[row] = read32(data, at + 4, true);
        ack[row] = read32(data, at + 8, true);
        // 플래그는 9비트다. 앞의 4비트는 헤더 길이, 다음 3비트는 쓰지 않는다.
        flags[row] = read16(data, at + 12) & 0x01FF;
        window[row] = read16(data, at + 14);
        checksum[row] = read16(data, at + 16);
        size = (data[at + 12] >> 4) * 4;
        if (size < 20) return;
        if (at + size <= end) {
            has_options[row] = 1;
            options_start[row] = at + 20;
            options_size[row] = size - 20;
        }
        at += size;
    } else if (is_udp) {
        if (at + 8 > end) return;
        size = read16(data, at + 4);
        if (size >= 8 && at + size < end) end = at + size;
        at += 8;
    }
    if (at <= end) {
        has_payload[row] = 1;
        payload_start[row] = at;
        payload_size[row] = end - at;
    }
}

__device__ char *put_hex(char *out, unsigned value) {
    bool started = false;
    for (int shift = 12; shift >= 0; shift -= 4) {
        const unsigned digit = (value >> shift) & 15;
        if (!digit && !started && shift) continue;
        started = true;
        *out++ = digit < 10 ? '0' + digit : 'a' + digit - 10;
    }
    return out;
}
__device__ char *put_ipv4(char *out, u32 address) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        const unsigned value = (address >> shift) & 255;
        if (value >= 100) *out++ = '0' + value / 100;
        if (value >= 10) *out++ = '0' + value / 10 % 10;
        *out++ = '0' + value % 10;
        if (shift) *out++ = '.';
    }
    return out;
}
// 글자 모양은 inet_ntop과 같다.
__device__ char *put_ipv6(char *out, u64 high, u64 low) {
    unsigned words[8];
    for (int i = 0; i < 4; ++i) {
        words[i] = (high >> (48 - 16 * i)) & 0xFFFF;
        words[i + 4] = (low >> (48 - 16 * i)) & 0xFFFF;
    }
    // 가장 긴 0 구간을 ::로 줄이고, 길이가 같으면 앞의 것을 줄인다. 하나뿐인 0은 줄이지 않는다.
    int best = -1, longest = 1, size = 0;
    for (int i = 0; i < 8; ++i) {
        size = words[i] ? 0 : size + 1;
        if (size > longest) { best = i + 1 - size; longest = size; }
    }
    for (int i = 0; i < 8; ++i) {
        if (best >= 0 && i >= best && i < best + longest) {
            if (i == best) *out++ = ':';
            continue;
        }
        if (i) *out++ = ':';
        // ::1.2.3.4와 ::ffff:1.2.3.4는 뒤를 IPv4 모양으로 쓴다.
        if (i == 6 && best == 0 && (longest == 6 || (longest == 5 && words[5] == 0xFFFF)))
            return put_ipv4(out, (u32)low);
        out = put_hex(out, words[i]);
    }
    if (best >= 0 && best + longest == 8) *out++ = ':';
    return out;
}

extern "C" __global__ void write_addresses(
    const u8 *version, const u64 *address, i64 rows, char *text, i64 *text_at, i64 *size)
{
    const i64 row = ROW;
    if (row >= rows) return;
    char *start = text + row * LONGEST_ADDRESS, *end = start;
    if (version[row] == 4) end = put_ipv4(start, (u32)address[2 * row + 1]);
    if (version[row] == 6) end = put_ipv6(start, address[2 * row], address[2 * row + 1]);
    text_at[row] = row * LONGEST_ADDRESS;
    size[row] = end - start;
}
// 번호마다의 이름이 names 어디에 있는지. 번호는 -1(모름)부터라서 하나씩 밀려 있다.
extern "C" __global__ void find_names(
    const short *number, i64 rows, const int *ends, i64 *start, i64 *size, u8 *known)
{
    const i64 row = ROW;
    if (row >= rows) return;
    const int at = number[row] - UNKNOWN;
    start[row] = ends[at];
    size[row] = ends[at + 1] - ends[at];
    known[row] = at > 0;
}
"""
)

# 커널이 남기는 "값이 있는지" 표시의 순서와, 열마다 어느 것을 쓰는지.
VALID = ("ip", "ports", "payload", "tcp", "options", "protocol", "time")
MASK_OF = {
    "timestamp": "time",
    "protocol": "protocol",
    "src_ip": "ip",
    "dst_ip": "ip",
    "src_port": "ports",
    "dst_port": "ports",
    "tcp_flags": "tcp",
    "tcp_seq": "tcp",
    "tcp_ack": "tcp",
    "tcp_window": "tcp",
    "tcp_checksum": "tcp",
    "tcp_options": "options",
    "payload": "payload",
}


class GpuDecoder:
    """청크를 GPU에 올려 해석하고, 요청한 열을 GPU에 그대로 둔다."""

    def __init__(self, schema, big_endian, fraction_ns, link_type):
        self._schema = schema
        self._big_endian = big_endian
        self._fraction_ns = fraction_ns
        self._link = list(cpu.LINK_TYPES).index(link_type) if link_type is not None else 0
        self._link_table = cp.asarray(cpu.LINK_TABLE)
        self._pinned = PinnedMemory()
        self.allocate = self._pinned.allocate
        names = cpu.protocol_names(np.arange(cpu.UNKNOWN, 256))
        self._names = GpuColumn.from_arrow(names).bytes()

    def close(self):
        self._pinned.close()

    def decode(self, data, headers, links=None):
        rows = len(headers)
        if not rows:
            return GpuTable.from_arrow(pa.RecordBatch.from_pylist([], schema=self._schema))

        on_gpu = cp.asarray(data)
        timestamp, length, captured_length, seq, ack = cp.zeros((5, rows), cp.int64)
        payload_start, payload_size, options_start, options_size = cp.zeros((4, rows), cp.int64)
        src, dst = cp.zeros((2, rows, 2), cp.uint64)
        src_port, dst_port, flags, window, checksum = cp.zeros((5, rows), cp.uint16)
        protocol = cp.zeros(rows, cp.int16)
        # 행마다 값이 있는지. 여러 열이 하나를 함께 쓴다.
        valids = cp.zeros((len(VALID), rows), cp.uint8)
        version, has_ports, has_payload, has_tcp, has_options, known, has_time = valids
        launch(
            KERNELS["decode"],
            rows,
            *(on_gpu, cp.asarray(headers), cp.int64(rows)),
            *(cp.int32(self._big_endian), cp.int64(self._fraction_ns)),
            np.uint64(0) if links is None else cp.asarray(links),
            *(cp.int32(self._link), self._link_table),
            cp.int32(not set(cpu.SCHEMA.names).isdisjoint(self._schema.names)),
            *(timestamp, length, captured_length, version, protocol, src, dst),
            *(has_ports, src_port, dst_port, has_payload, payload_start, payload_size),
            *(has_tcp, flags, seq, ack, window, checksum),
            *(has_options, options_start, options_size, has_time),
        )

        arrays = {
            "timestamp": timestamp,
            "length": length,
            "captured_length": captured_length,
            "src_port": src_port,
            "dst_port": dst_port,
            "tcp_flags": flags,
            "tcp_seq": seq,
            "tcp_ack": ack,
            "tcp_window": window,
            "tcp_checksum": checksum,
        }
        slices = {
            "protocol": lambda: self._protocols(protocol, known),
            "src_ip": lambda: self._addresses(version, src),
            "dst_ip": lambda: self._addresses(version, dst),
            "tcp_options": lambda: (on_gpu, options_start, options_size),
            "payload": lambda: (on_gpu, payload_start, payload_size),
        }
        slices = {name: slices[name]() for name in self._schema.names if name in slices}
        masks, nulls, _ = pack_masks(valids)

        columns = {}
        for name in arrays.keys() & set(self._schema.names):
            at = VALID.index(MASK_OF[name]) if name in MASK_OF else None
            missing = (None, 0) if at is None else (masks[at], nulls[at])
            columns[name] = number_column(arrays[name], self._schema.field(name).type, *missing)
        texts = []
        for name, found in slices.items():
            at = VALID.index(MASK_OF[name])
            texts.append(Text(*found, self._schema.field(name).type, masks[at], nulls[at]))
        columns |= zip(slices, text_columns(texts), strict=True)
        return GpuTable({name: columns[name] for name in self._schema.names})

    def _protocols(self, protocol, known):
        content, ends = self._names
        start, size = cp.empty((2, len(protocol)), cp.int64)
        launch(
            KERNELS["find_names"],
            len(protocol),
            *(protocol, cp.int64(len(protocol)), ends, start, size, known),
        )
        return content, start, size

    def _addresses(self, version, address):
        rows = len(version)
        text = cp.empty(rows * cpu.LONGEST_ADDRESS, cp.uint8)
        start, size = cp.empty((2, rows), cp.int64)
        launch(
            KERNELS["write_addresses"],
            rows,
            *(version, address, cp.int64(rows), text, start, size),
        )
        return text, start, size
