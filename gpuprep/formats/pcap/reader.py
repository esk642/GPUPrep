"""PCAP과 PCAPNG 파일 읽기.

    파일 헤더 (24바이트) | 패킷 헤더 (16) | 패킷 | 패킷 헤더 (16) | 패킷 | ...

패킷이 몇 바이트인지는 바로 앞 헤더를 읽어야 알 수 있어서, 패킷의 위치는 처음부터
차례로 찾아야 한다. 위치를 찾은 뒤에는 모든 패킷을 한꺼번에 해석할 수 있다
(cpu.py, gpu.py). PCAPNG는 패킷을 찾는 법만 다르다(blocks.py).

확장자가 .pcap이어도 속은 PCAPNG인 파일이 흔해서 파일의 앞부분을 보고 구별한다.
"""

import shlex
import struct
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
from numba import njit

from gpuprep.errors import FileFormatError, TruncatedFileWarning
from gpuprep.formats.blocks import read_blocks
from gpuprep.formats.pcap import blocks, cpu

FILE_HEADER_SIZE = 24
PACKET_HEADER_SIZE = cpu.PACKET_HEADER_SIZE

# 매직 넘버 → (바이트 순서, 소수부 한 단위가 몇 나노초인지)
MAGIC_NUMBERS = {
    b"\xd4\xc3\xb2\xa1": ("<", 1_000),
    b"\xa1\xb2\xc3\xd4": (">", 1_000),
    b"\x4d\x3c\xb2\xa1": ("<", 1),
    b"\xa1\xb2\x3c\x4d": (">", 1),
}

# 헤더의 최대 길이(snaplen)는 0이거나 실제보다 작게 적힌 파일이 있어 그대로 믿지 않는다.
# 두 값은 Wireshark가 쓰는 일반 한도와 최대 한도다.
USUAL_PACKET_LIMIT = 256 * 1024
LARGEST_PACKET_LIMIT = 128 * 1024 * 1024

# PCAPNG를 열 때 미리 살펴보는 크기.
FIRST_LOOK = 256 * 1024

GET_AGAIN = "비었거나 받다가 끊긴 파일이면 다시 받거나 다시 캡처해 주세요."

HEADER_COLUMNS = pa.schema(
    [
        ("timestamp", pa.timestamp("ns", tz="UTC")),
        ("length", pa.int64()),  # 실제 네트워크에서의 길이
        ("captured_length", pa.int64()),  # 파일에 저장된 길이
    ]
)


@dataclass
class Chunk:
    """온전한 패킷만 담은 파일의 한 부분. 패킷 사이라면 어디서든 나눌 수 있다."""

    data: np.ndarray
    headers: np.ndarray  # 패킷 헤더의 위치
    end: int  # 끝나는 파일 위치
    links: np.ndarray | None = None  # 패킷마다의 링크 종류. 파일에 하나뿐이면 None
    after: list | None = None  # 여기서부터 이어 읽는 데 필요한 것. chunks()를 본다.

    @property
    def pieces(self):
        return len(self.headers)

    def part(self, first, last):
        """first번째부터 last번째 앞까지의 (바이트, 패킷 헤더의 위치, 링크 종류)."""
        begin = self.headers[first] if first else 0
        stop = self.headers[last] if last < len(self.headers) else len(self.data)
        links = None if self.links is None else self.links[first:last]
        return self.data[begin:stop], self.headers[first:last] - begin, links


class PcapReader:
    schema = pa.schema([*HEADER_COLUMNS, *cpu.SCHEMA])
    guessed = blank = frozenset()

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        self.size = self.path.stat().st_size
        with open(self.path, "rb") as file:
            self._read_file_header(file.read(FILE_HEADER_SIZE))

    def _read_file_header(self, header):
        magic = header[:4]
        self._is_pcapng = magic == blocks.MAGIC
        if self._is_pcapng:
            # 고쳐 쓴 헤더는 항상 이 모양이고, 링크 종류는 패킷마다 따로 준다.
            self._byte_order, self._fraction_ns = "<", cpu.WHOLE_NANOSECONDS
            self._link_type = None
            self._check_first_blocks()
            return
        if magic[:2] == b"\x1f\x8b":
            raise FileFormatError(
                f"{self.path.name}은(는) gzip 압축 파일입니다. 먼저 풀어 주세요: "
                f"gzip -dc {shlex.quote(str(self.path))} > 새파일.pcap"
            )
        if magic not in MAGIC_NUMBERS:
            advice = f"다른 형식이면 확장자를 맞게 바꿔 주세요 (예: .csv). {GET_AGAIN}"
            raise FileFormatError(
                f"{self.path.name}은(는) PCAP 파일이 아닙니다. {advice if header else GET_AGAIN}"
            )
        if len(header) < FILE_HEADER_SIZE:
            raise FileFormatError(f"{self.path.name}의 파일 헤더가 중간에 끊겼습니다. {GET_AGAIN}")

        self._byte_order, self._fraction_ns = MAGIC_NUMBERS[magic]
        snaplen, link = struct.unpack(self._byte_order + "II", header[16:24])
        self._packet_limit = min(max(snaplen, USUAL_PACKET_LIMIT), LARGEST_PACKET_LIMIT)

        # 상위 비트에는 링크 종류가 아니라 FCS 길이 같은 부가 정보가 들어간다.
        self._link_type = link & 0xFFFF
        if self._link_type not in cpu.LINK_TYPES:
            supported = ", ".join(cpu.LINK_TYPES.values())
            raise FileFormatError(
                f"{self.path.name}은(는) 지원하지 않는 링크 종류입니다 (LINKTYPE "
                f"{self._link_type}). 이 중 하나로 캡처한 파일을 써 주세요: {supported}"
            )

    def _check_first_blocks(self):
        """지원하지 않는 장치처럼 앞부분만 봐도 아는 문제는 파일을 열 때 알린다."""
        with open(self.path, "rb") as file:
            start = np.fromfile(file, np.uint8, FIRST_LOOK)
        headers, _, used, problem = blocks.Blocks().find(start)
        if not problem and not used and len(start) < FIRST_LOOK:
            problem = "첫 블록이 중간에 끊겼습니다"
        if problem:
            raise self._broken(len(headers), used, problem)

    def _broken(self, packets_before, position, problem):
        advice = "손상된 파일이면 다시 받거나 다시 캡처해 주세요."
        if packets_before:  # 여기까지는 온전하므로 그대로 자르면 읽을 수 있는 파일이 된다.
            advice = (
                f"앞의 {packets_before:,}개만 쓰려면 온전한 곳까지 잘라서 읽어 주세요: "
                f"head -c {position} {shlex.quote(str(self.path))} > 새파일{self.path.suffix}"
            )
        return FileFormatError(
            f"{self.path.name}을(를) 끝까지 읽을 수 없습니다. {packets_before + 1:,}번째 패킷"
            f"(파일의 {position:,}바이트 위치)에서 {problem}. {advice}"
        )

    def read_as(self, schema):
        return self  # 열의 구성이 항상 같다.

    def open(self, columns, device, reading):
        schema = pa.schema([field for field in self.schema if field.name in columns])
        if device == "gpu":
            from gpuprep.formats.pcap.gpu import GpuDecoder as Decoder
        else:
            Decoder = cpu.CpuDecoder
        decoder = Decoder(schema, self._byte_order == ">", self._fraction_ns, self._link_type)
        return PcapSource(self, decoder, reading)

    def chunks(self, allocate, reading, on_read=None, after=None):
        """파일을 차례로 읽어 온전한 패킷만 담은 청크로 내보낸다.

        allocate는 읽은 내용을 담을 메모리를 주는 함수다. on_read에는 읽은 위치를 알린다.
        """
        # 앞에서 읽은 패킷의 수와, PCAPNG면 앞에 적혀 있던 장치들도 알아야 이어서 읽을 수 있다.
        start, packets_read, seen = after or (0 if self._is_pcapng else FILE_HEADER_SIZE, 0, None)
        found = blocks.Blocks(seen)
        find = found.find if self._is_pcapng else self._find_records

        def split(data, position, at_end):
            nonlocal packets_read
            headers, links, used, problem = find(data)
            if problem:
                raise self._broken(packets_read + len(headers), position + used, problem)
            packets_read += len(headers)
            if at_end:
                warnings.warn(
                    f"{self.path.name}이(가) 패킷 중간에서 끝났습니다. 마지막 {len(data):,}바이트"
                    f"를 제외하고 온전한 패킷 {packets_read:,}개를 읽었습니다.",
                    TruncatedFileWarning,
                    stacklevel=2,
                )
            return used, (headers, links)

        for data, (headers, links), end in read_blocks(
            self.path, start, allocate, reading, split, on_read
        ):
            yield Chunk(data, headers, end, links, [end, packets_read, found.seen()])
        if not packets_read:
            # 패킷이 하나도 없어도 다음 단계가 열 구성을 알 수 있어야 한다.
            yield Chunk(
                np.empty(0, np.uint8), np.empty(0, np.int64), self.size, None, [self.size, 0, None]
            )

    def _find_records(self, data):
        headers, used, corrupted = _find_packets(data, self._byte_order == ">", self._packet_limit)
        return headers, None, used, "패킷의 길이 값이 올바르지 않습니다" if corrupted else None


class PcapSource:
    def __init__(self, reader, decoder, reading):
        self._reader = reader
        self._decoder = decoder
        self._reading = reading

    def chunks(self, on_read, after=None):
        return self._reader.chunks(self._decoder.allocate, self._reading, on_read, after)

    def decode(self, chunk, first, last):
        return self._decoder.decode(*chunk.part(first, last))

    def close(self):
        self._decoder.close()


@njit(cache=True, nogil=True)
def _find_packets(data, big_endian, packet_limit):
    """온전히 들어 있는 패킷 헤더의 위치, 사용한 바이트 수, 손상 여부를 돌려준다."""
    found = np.empty(len(data) // PACKET_HEADER_SIZE, np.int64)
    number = 0
    at = 0
    while at + PACKET_HEADER_SIZE <= len(data):
        captured = cpu.read32(data, at + 8, big_endian)
        if captured > packet_limit:
            return found[:number], at, True
        end = at + PACKET_HEADER_SIZE + captured
        if end > len(data):
            break
        found[number] = at
        number += 1
        at = end
    return found[:number], at, False
