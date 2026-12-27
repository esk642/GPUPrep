"""지진파 기록(SEG-Y) 읽기. 트레이스(한 자리에서 잰 파형) 하나가 한 행이다.

    글자 헤더 (3200바이트) | 파일 헤더 (400) | 더 긴 글자 헤더 | 트레이스 헤더 (240) | 표본 | ...

모든 트레이스의 표본 수가 같은 파일을 읽는다. 그러면 표본이 칸 하나의 배열이 된다.

트레이스 헤더의 자리는 표준에 있지만 회사마다 다르게 쓴다. 특히 인라인과 크로스라인의 자리는
2002년에 정해져서, 그 전 규격의 파일은 어디에 있는지 알 수 없다. 짐작하지 않고 빈 값으로 두고,
사용자가 headers={"inline": 9}처럼 자리를 정하게 한다.
"""

import struct
from pathlib import Path

import numpy as np
import pyarrow as pa

from gpuprep.arrays import ArrayType, from_rows
from gpuprep.errors import FileFormatError, OptionError
from gpuprep.formats.fixed_records import Field, FixedRecords
from gpuprep.formats.segy.samples import FORMATS, read_samples

FILE_HEADER, TRACE_HEADER = 3600, 240
GET_AGAIN = "비었거나 받다가 끊긴 파일이면 다시 받아 주세요."

# 이름 → (표준에 적힌 자리(1부터), 자료형). 규격 1에서 생긴 것은 아래에 따로 둔다.
HEADERS = {
    "trace_in_line": (1, "i4"),
    "trace_in_file": (5, "i4"),
    "field_record": (9, "i4"),
    "trace_number": (13, "i4"),
    "source_point": (17, "i4"),
    "cdp": (21, "i4"),
    "cdp_trace": (25, "i4"),
    "trace_kind": (29, "i2"),
    "offset": (37, "i4"),
    "delay_ms": (109, "i2"),
    "sample_interval_us": (117, "u2"),
    "year": (157, "i2"),
    "day_of_year": (159, "i2"),
    "hour": (161, "i2"),
    "minute": (163, "i2"),
    "second": (165, "i2"),
}
# 이름 → (자리, 곱하거나 나눌 수가 적힌 자리).
SCALED = {
    "receiver_elevation": (41, 69),
    "source_elevation": (45, 69),
    "source_x": (73, 71),
    "source_y": (77, 71),
    "receiver_x": (81, 71),
    "receiver_y": (85, 71),
}
SINCE_REVISION_1 = {"inline": (189, "i4"), "crossline": (193, "i4")}
SCALED_SINCE_REVISION_1 = {"cdp_x": (181, 71), "cdp_y": (185, 71)}

SAMPLE_COUNT_AT = 114
TYPES = {"i4": pa.int32(), "i2": pa.int16(), "u2": pa.uint16()}


class SegyReader(FixedRecords):
    OPTIONS = ("headers",)

    def __init__(self, path, headers=None):
        self.path = Path(path)
        self.name = self.path.name
        self.size = self.path.stat().st_size
        self.settings = headers = _checked(headers)
        with open(self.path, "rb") as file:
            start = file.read(FILE_HEADER)
            if len(start) < FILE_HEADER:
                raise FileFormatError(f"{self.name}은(는) SEG-Y 파일이 아닙니다. {GET_AGAIN}")
            self._read_file_header(start)
            file.seek(self.body)
            first = file.read(TRACE_HEADER)
        self._count_traces(first)
        self.fields = list(self._trace_fields(headers))
        named = {field.name: field.type for field in self.fields}
        # 자리를 모르는 열도 있어야, 규격이 다른 파일을 이어 읽을 수 있다.
        self._unknown = {}
        if not self._revision:
            for name in (*SINCE_REVISION_1, *SCALED_SINCE_REVISION_1):
                if name not in named:
                    self._unknown[name] = pa.int32() if name in SINCE_REVISION_1 else pa.float64()
        self._samples = ArrayType((self._count,), np.dtype(FORMATS[self._code]))
        self.schema = pa.schema([*(named | self._unknown).items(), ("samples", self._samples)])

    def _read_file_header(self, start):
        self._big_endian = not (
            start[3296:3300] == b"\x04\x03\x02\x01"
            or struct.unpack_from(">h", start, 3224)[0] not in range(1, 17)
            and struct.unpack_from("<h", start, 3224)[0] in range(1, 17)
        )
        self._order = ">" if self._big_endian else "<"

        def number(at, kind):
            return struct.unpack_from(self._order + kind, start, at - 1)[0]

        self._code = number(3225, "h")
        if self._code not in FORMATS:
            raise FileFormatError(
                f"{self.name}의 표본 형식({self._code})을 읽을 수 없습니다. 읽을 수 있는 번호: "
                f"{', '.join(map(str, FORMATS))}. SEG-Y가 아니거나 손상된 파일일 수도 있습니다."
            )
        # 앞 바이트가 큰 번호, 뒤 바이트가 작은 번호다. 바이트 순서와 상관없다.
        self._revision = start[3500]
        self._count = number(3221, "H")
        more_text = number(3505, "h") if self._revision else 0
        self.body = FILE_HEADER + 3200 * more_text
        trailers = 0
        if self._revision >= 2:
            self._count = number(3269, "I") or self._count
            self.body = number(3521, "Q") or self.body
            trailers = number(3529, "i")
            if number(3507, "i"):
                raise FileFormatError(
                    f"{self.name}은(는) 트레이스마다 헤더가 여럿인 파일이라 읽을 수 없습니다. 표준 "
                    "헤더(240바이트)만 두고 다시 저장해 주세요."
                )
        if more_text < 0 and self.body < FILE_HEADER or trailers < 0:
            raise FileFormatError(
                f"{self.name}은(는) 덧붙인 글자의 길이가 적혀 있지 않아 읽을 수 없습니다. "
                "길이를 적어 다시 저장해 주세요."
            )
        self._data_end = self.size - 3200 * trailers

    def _count_traces(self, first):
        written = 0
        if len(first) == TRACE_HEADER:
            written = struct.unpack_from(self._order + "H", first, SAMPLE_COUNT_AT)[0]
        self._count = self._count or written
        # 표본이 65,535개를 넘으면 트레이스 헤더에는 다 적을 수 없다.
        self._written = written if self._count < 65536 else None
        if not self._count:
            raise FileFormatError(f"{self.name}에 표본의 수가 적혀 있지 않습니다. {GET_AGAIN}")
        if self._written not in (None, 0, self._count):
            raise self._different(1, written)
        width = np.dtype(FORMATS[self._code]).itemsize
        self.record_size = TRACE_HEADER + self._count * width
        self.rows, left = divmod(max(self._data_end - self.body, 0), self.record_size)
        if left or self.body > self.size:
            raise FileFormatError(
                f"{self.name}의 크기가 트레이스의 길이({self.record_size:,}바이트)로 "
                f"나누어떨어지지 않습니다. 표본의 수가 트레이스마다 다른 파일은 읽을 수 "
                f"없습니다. {GET_AGAIN}"
            )

    def _different(self, number, written):
        return FileFormatError(
            f"{self.name}의 {number:,}번째 트레이스는 표본이 {written:,}개인데 파일 헤더에는 "
            f"{self._count:,}개로 적혀 있습니다. 표본의 수가 모두 같은 파일만 읽을 수 있습니다."
        )

    def _trace_fields(self, headers):
        plain, scaled = dict(HEADERS), dict(SCALED)
        if self._revision:
            plain |= SINCE_REVISION_1
            scaled |= SCALED_SINCE_REVISION_1
        for name in headers:
            plain.pop(name, None)
            scaled.pop(name, None)
        for name, (at, kind) in {**plain, **headers}.items():
            yield Field(name, at - 1, self._order + kind, TYPES[kind])
        for name, (at, scalar) in scaled.items():
            kind = self._order + "i4"
            yield Field(name, at - 1, kind, pa.float64(), scalar_at=scalar - 1)

    def load(self, file, first, data, reading):
        end = super().load(file, first, data, reading)
        # 길이가 다른 트레이스가 섞이면 그 뒤가 모두 어긋난다. 빈 값으로 둔 파일은 흔하다.
        rows = len(data) // self.record_size
        kind, stride = self._order + "u2", (self.record_size,)
        written = np.ndarray(rows, kind, data, SAMPLE_COUNT_AT, stride)
        if self._written is not None:
            bad = np.flatnonzero((written != 0) & (written != self._count))
            if len(bad):
                raise self._different(first + int(bad[0]) + 1, int(written[bad[0]]))
        return end

    def others(self, names, data, rows, device):
        columns = {name: pa.nulls(rows, self._unknown[name]) for name in self._unknown}
        columns = {name: column for name, column in columns.items() if name in names}
        where = data, self.record_size, TRACE_HEADER, self._count, rows, self._code
        if device == "cpu":
            if "samples" in names:
                samples = read_samples(*where, self._big_endian)
                columns["samples"] = from_rows(samples, (self._count,), np.ones(rows, np.bool_))
            return columns
        from gpuprep.formats.segy import gpu
        from gpuprep.gpu.table import GpuColumn

        columns = {name: GpuColumn.from_arrow(column) for name, column in columns.items()}
        if "samples" in names:
            samples = gpu.read_samples(*where, self._big_endian)
            columns["samples"] = GpuColumn.from_rows(
                samples, np.ones(rows, np.bool_), self._samples
            )
        return columns


def _checked(headers):
    """사용자가 정한 헤더의 자리를 {이름: (자리, 자료형)}으로."""
    example = 'headers={"inline": 9, "crossline": 21}'
    if headers is None:
        return {}
    if not isinstance(headers, dict):
        raise OptionError(f"headers는 이름마다 자리를 적은 dict입니다. 예: {example}")
    found = {}
    for name, place in headers.items():
        at, size = place if isinstance(place, tuple) and len(place) == 2 else (place, 4)
        whole = all(isinstance(n, int) and not isinstance(n, bool) for n in (at, size))
        if not isinstance(name, str) or not name or name == "samples":
            raise OptionError(f"헤더의 이름으로 쓸 수 없습니다: {name!r}. 예: {example}")
        if not whole or size not in (2, 4) or not 1 <= at <= TRACE_HEADER + 1 - size:
            raise OptionError(
                f"{name!r} 헤더의 자리가 잘못됐습니다: {place!r}. 1부터 세는 바이트 번호를 "
                f"적고, 2바이트 정수면 (번호, 2)로 적어 주세요. 예: {example}"
            )
        found[name] = (at, f"i{size}")
    return found
