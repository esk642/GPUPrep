"""PCAPNG의 블록에서 패킷 찾기.

    종류 (4) | 블록 길이 (4) | 내용 | 블록 길이 (4) | 종류 (4) | ...

구역 머리글(바이트 순서), 장치 정보(링크 종류, 시각의 단위), 패킷이 모두 블록이고, 모르는 종류는
길이만큼 건너뛴다. 한 파일에 구역과 장치가 여러 개일 수 있다.

    패킷 블록:  ... | 시각 위 (4) | 시각 아래 (4) | 저장된 길이 (4) | 원래 길이 (4) | 패킷 | ...
    PCAP:             초 (4)     | 소수부 (4)    | 저장된 길이 (4) | 원래 길이 (4) | 패킷 | ...

패킷 바로 앞 16바이트의 모양이 PCAP과 같다. 그래서 위치를 찾으면서 이 16바이트를 바이트 순서와
시각의 단위가 하나인 모양(시각은 나노초 8바이트)으로 고쳐 쓴다. 그 뒤의 해석은 PCAP과 함께 쓴다.
"""

import struct

import numpy as np
from numba import njit

from gpuprep.formats.pcap import cpu
from gpuprep.formats.pcap.cpu import read32

MAGIC = b"\x0a\x0d\x0d\x0a"
SECTION, INTERFACE = 0x0A0D0D0A, 1
SMALLEST_BLOCK = 12
LARGEST_BLOCK = 256 * 1024 * 1024

LINKS = list(cpu.LINK_TYPES)
UNSUPPORTED = 255

# 장치마다 기억하는 것
DEVICE = np.dtype(
    [
        ("link", np.uint8),  # LINKS에서의 번호
        ("snaplen", np.int64),
        ("binary", np.bool_),  # 시각의 단위가 2의 거듭제곱인지
        ("power", np.int64),  # 1초를 10^power(또는 2^power)로 나눈 것이 한 단위
        ("offset", np.int64),  # 더해야 하는 나노초
    ]
)

# _walk가 멈춘 이유
NEED_MORE, META_BLOCK, CORRUPTED, UNSUPPORTED_LINK = range(4)


class Blocks:
    """파일을 차례로 읽는 동안 지금 구역의 바이트 순서와 장치들을 기억한다."""

    def __init__(self, seen=None):
        """seen은 파일의 중간부터 읽을 때, 거기까지 읽었던 Blocks의 seen()."""
        self._big_endian, devices, self._link_types = seen or (False, [], [])
        self._devices = np.array([tuple(device) for device in devices], DEVICE)

    def seen(self):
        """지금까지 기억한 것. JSON으로 적을 수 있다."""
        return [self._big_endian, self._devices.tolist(), list(self._link_types)]

    def find(self, data):
        """(패킷 헤더의 위치, 패킷마다의 링크 번호, 사용한 바이트 수, 문제). data를 고쳐 쓴다."""
        headers = np.empty(len(data) // 16, np.int64)
        links = np.empty(len(headers), np.uint8)
        at = number = 0
        problem = None
        while True:
            at, number, stopped, device = _walk(
                data, at, self._big_endian, self._devices, headers, links, number
            )
            if stopped == CORRUPTED:
                problem = "블록의 길이나 장치 번호가 올바르지 않습니다"
            elif stopped == UNSUPPORTED_LINK:
                supported = ", ".join(cpu.LINK_TYPES.values())
                problem = (
                    f"지원하지 않는 링크 종류입니다 (LINKTYPE {self._link_types[device]}, "
                    f"지원하는 것은 {supported})"
                )
            if stopped != META_BLOCK:
                break
            size, problem = self._read_meta(data, at)
            if problem or not size:
                break
            at += size
        return headers[:number], links[:number], at, problem

    def _read_meta(self, data, at):
        """(구역 머리글이나 장치 정보의 크기, 문제). 아직 다 읽지 못했으면 크기가 0이다."""
        head = data[at : at + 12].tobytes()
        starts_section = head[:4] == MAGIC
        order = ">" if self._big_endian else "<"
        if starts_section:
            order = {b"\x1a\x2b\x3c\x4d": ">", b"\x4d\x3c\x2b\x1a": "<"}.get(head[8:12])
            if order is None:
                return 0, "구역 머리글이 올바르지 않습니다"
        (size,) = struct.unpack(order + "I", head[4:8])
        if size % 4 or not (28 if starts_section else 20) <= size <= LARGEST_BLOCK:
            return 0, "블록의 길이가 올바르지 않습니다"
        if at + size > len(data):
            return 0, None
        block = data[at : at + size].tobytes()
        if block[-4:] != block[4:8]:
            return 0, "블록의 길이가 올바르지 않습니다"
        if starts_section:
            (version,) = struct.unpack(order + "H", block[12:14])
            if version != 1:
                return 0, f"지원하지 않는 PCAPNG 버전입니다 ({version})"
            self._big_endian = order == ">"
            self._devices, self._link_types = np.empty(0, DEVICE), []
            return size, None
        return size, self._add_device(block, order)

    def _add_device(self, block, order):
        link_type, _, snaplen = struct.unpack(order + "HHI", block[8:16])
        unit, seconds = 6, 0  # 적혀 있지 않으면 마이크로초다.
        at = 16
        while at + 4 <= len(block) - 4:
            code, size = struct.unpack(order + "HH", block[at : at + 4])
            value = block[at + 4 : at + 4 + size]
            if code == 0:
                break
            if at + 4 + size > len(block) - 4:
                return "장치 정보가 올바르지 않습니다"
            if code == 9 and size == 1:
                unit = value[0]
            elif code == 14 and size == 8:
                (seconds,) = struct.unpack(order + "q", value)
            at += 4 + (size + 3) // 4 * 4
        if abs(seconds) >= 2**63 // 10**9:
            return "장치 정보의 시각이 올바르지 않습니다"
        link = LINKS.index(link_type) if link_type in LINKS else UNSUPPORTED
        device = (link, snaplen, unit >= 128, unit & 127, seconds * 10**9)
        self._devices = np.append(self._devices, np.array([device], DEVICE))
        self._link_types.append(link_type)
        return None


@njit(cache=True, nogil=True)
def _put(data, at, value, size):
    for i in range(size):
        data[at + i] = (value >> (8 * i)) & 255


@njit(cache=True, nogil=True)
def _nanoseconds(high, low, binary, power, offset):
    """1970년부터의 나노초. 나타낼 수 없는 먼 시각(2262년 이후)이면 NO_TIME."""
    ticks = np.uint64(high) << np.uint64(32) | np.uint64(low)
    largest = np.uint64(2**63 - 1 - 10**9)
    billion = np.uint64(10**9)
    if binary:
        # 2^-power초 단위. 64비트를 넘지 않게 초와 나머지로 나누고, 나머지도 반씩 곱한다.
        seconds = ticks >> np.uint64(power) if power < 64 else np.uint64(0)
        if seconds > largest // billion:
            return cpu.NO_TIME
        rest = ticks - (seconds << np.uint64(power) if power < 64 else np.uint64(0))
        if power <= 32:
            rest = (rest * billion) >> np.uint64(power)
        else:
            lower = ((rest & np.uint64(2**32 - 1)) * billion) >> np.uint64(32)
            rest = (rest >> np.uint64(32)) * billion + lower
            rest = rest >> np.uint64(power - 32) if power < 96 else np.uint64(0)
        total = seconds * billion + rest
    elif power <= 9:
        scale = np.uint64(1)
        for _ in range(9 - power):
            scale *= np.uint64(10)
        if ticks > largest // scale:
            return cpu.NO_TIME
        total = ticks * scale
    else:
        # 나노초보다 작은 단위는 버린다.
        total = ticks
        for _ in range(power - 9):
            total //= np.uint64(10)
        if total > largest:
            return cpu.NO_TIME
    total = np.int64(total)
    if offset > 0 and total > np.int64(2**63 - 1) - offset:
        return cpu.NO_TIME
    return total + offset


@njit(cache=True, nogil=True)
def _walk(data, at, big_endian, devices, headers, links, number):
    """at부터 패킷 블록을 찾아 헤더를 고쳐 쓴다. (위치, 패킷 수, 멈춘 이유, 장치 번호)"""
    while at + SMALLEST_BLOCK <= len(data):
        kind = read32(data, at, big_endian)
        if kind == SECTION or kind == INTERFACE:
            return at, number, META_BLOCK, 0
        size = read32(data, at + 4, big_endian)
        if size % 4 or size < SMALLEST_BLOCK or size > LARGEST_BLOCK:
            return at, number, CORRUPTED, 0
        end = at + size
        if end > len(data):
            break
        if read32(data, end - 4, big_endian) != size:
            return at, number, CORRUPTED, 0

        if kind in (2, 6):  # 옛 패킷 블록과 지금의 패킷 블록. 장치 번호의 크기만 다르다.
            if size < 32:
                return at, number, CORRUPTED, 0
            device = read32(data, at + 8, big_endian)
            if kind == 2:
                device = device >> 16 if big_endian else device & 0xFFFF
            header = at + 12
            captured = read32(data, at + 20, big_endian)
            length = read32(data, at + 24, big_endian)
            if device >= len(devices) or captured > size - 32:
                return at, number, CORRUPTED, 0
            one = devices[device]
            high, low = read32(data, header, big_endian), read32(data, header + 4, big_endian)
            time = _nanoseconds(high, low, one.binary, one.power, one.offset)
        elif kind == 3:  # 시각이 없는 패킷 블록. 첫 장치의 것이다.
            if size < 16 or not len(devices):
                return at, number, CORRUPTED, 0
            device, header = 0, at
            one = devices[0]
            length = read32(data, at + 8, big_endian)
            captured = min(length, size - 16)
            if one.snaplen:
                captured = min(captured, one.snaplen)
            # 앞이 4바이트 모자라다. 패킷을 뒤로 밀어 이미 확인한 끝의 블록 길이 자리를 쓴다.
            for i in range(at + 11 + captured, at + 11, -1):
                data[i + 4] = data[i]
            time = cpu.NO_TIME
        else:
            at = end
            continue

        if one.link == UNSUPPORTED:
            return at, number, UNSUPPORTED_LINK, device
        _put(data, header, time, 8)
        _put(data, header + 8, captured, 4)
        _put(data, header + 12, length, 4)
        headers[number] = header
        links[number] = one.link
        number += 1
        at = end
    return at, number, NEED_MORE, 0
