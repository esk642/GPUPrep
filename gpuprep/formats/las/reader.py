"""라이다 점구름(LAS, LAZ) 읽기. 점 하나가 한 행이다.

    헤더 | 부가 기록(VLR)들 | 점 | 점 | 점 | ... | 부가 기록(EVLR)들

점의 모양은 헤더에 번호(0~10)로 적혀 있고, 뒤에 파일마다 다른 값(extra bytes)이 붙기도 한다.
좌표는 정수로 적혀 있고 헤더의 배율과 기준점으로 되돌린다.

LAZ는 점을 5만 개쯤씩 묶어 압축한 것이다. 한 묶음은 앞의 점을 알아야 다음 점을 풀 수 있어서 CPU가
묶음마다 스레드 하나로 풀고(lazrs), 그 뒤는 LAS와 같다.
"""

import struct
from pathlib import Path

import numpy as np
import pyarrow as pa

from gpuprep.errors import FileFormatError
from gpuprep.formats import check_names
from gpuprep.formats.fixed_records import Field, FixedRecords

GET_AGAIN = "받다가 끊긴 파일이면 다시 받아 주세요."

# 점의 모양마다 (정해진 길이, 시각의 자리, 색의 자리, 근적외선의 자리).
POINT_FORMATS = {
    0: (20, None, None, None),
    1: (28, 20, None, None),
    2: (26, None, 20, None),
    3: (34, 20, 28, None),
    4: (57, 20, None, None),
    5: (63, 20, 28, None),
    6: (30, 22, None, None),
    7: (36, 22, 30, None),
    8: (38, 22, 30, 36),
    9: (59, 22, None, None),
    10: (67, 22, 30, 36),
}
# 이 번호부터 앞부분의 모양이 다르다.
NEW_LAYOUT = 6

# 새 모양의 각도는 이만큼씩의 정수다.
DEGREES = 0.006

LASZIP = b"laszip encoded", 22204
EXTRA_BYTES = b"LASF_Spec", 4
# 덧붙인 값의 자료형 번호. 1부터다.
EXTRA_TYPES = [
    *(("<u1", pa.uint8()), ("<i1", pa.int8()), ("<u2", pa.uint16()), ("<i2", pa.int16())),
    *(("<u4", pa.uint32()), ("<i4", pa.int32()), ("<u8", pa.uint64()), ("<i8", pa.int64())),
    *(("<f4", pa.float32()), ("<f8", pa.float64())),
]
HAS_MISSING, HAS_SCALE, HAS_OFFSET = 1, 8, 16


class LasReader(FixedRecords):
    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        self.size = self.path.stat().st_size
        with open(self.path, "rb") as file:
            header = file.read(375)
            if header[:4] != b"LASF":
                raise FileFormatError(f"{self.name}은(는) LAS나 LAZ 파일이 아닙니다. {GET_AGAIN}")
            if len(header) < 227:
                raise self._cut()
            self._read_header(header)
            records = self._read_records(file, header)
        self.fields = list(self._usual_fields(header))
        self.fields += self._extra_fields(
            records.get(EXTRA_BYTES), {field.name for field in self.fields}
        )
        check_names(
            self.name,
            [field.name for field in self.fields],
            "이 파일을 만든 프로그램에서 덧붙인 값의 이름을 서로 다르게 저장해 주세요.",
        )
        self.schema = pa.schema([(field.name, field.type) for field in self.fields])
        self._chunks = None
        if self._is_compressed:
            self._find_chunks(records.get(LASZIP))
        elif self.body + self.rows * self.record_size > self.size:
            raise self._cut()

    def _cut(self):
        return FileFormatError(f"{self.name}이(가) 중간에 끊겼습니다. {GET_AGAIN}")

    def _read_header(self, header):
        version = header[24], header[25]
        self.body = struct.unpack_from("<I", header, 96)[0]
        kind, self.record_size, self.rows = struct.unpack_from("<BHI", header, 104)
        # 위의 두 비트는 점의 모양이 아니라 압축했다는 표시다.
        self._is_compressed = bool(kind & 0xC0)
        self._kind = kind & 0x3F
        if version >= (1, 4) and len(header) >= 255:
            # 점이 42억 개를 넘을 수 있게 새로 만든 자리다.
            self.rows = struct.unpack_from("<Q", header, 247)[0]
        if self._kind not in POINT_FORMATS:
            raise FileFormatError(
                f"{self.name}의 점의 모양({self._kind})을 모릅니다. 0부터 10까지 읽을 수 있습니다."
            )
        if self.record_size < POINT_FORMATS[self._kind][0]:
            raise FileFormatError(
                f"{self.name}의 헤더가 손상됐습니다. 점 하나가 {self.record_size}바이트라고 적혀 "
                f"있는데 이 모양은 {POINT_FORMATS[self._kind][0]}바이트 이상입니다. "
                "다시 받아 주세요."
            )

    def _read_records(self, file, header):
        """부가 기록마다의 내용. 열쇠는 (만든 쪽, 번호)다."""
        size, _, count = struct.unpack_from("<HII", header, 94)
        found = {}
        file.seek(size)
        for _ in range(count):
            head = file.read(54)
            # 기록의 수를 틀리게 적은 파일이 있어서, 점이 시작하는 곳을 넘으면 그만 읽는다.
            if len(head) < 54 or file.tell() > self.body:
                break
            user, number, length = struct.unpack_from("<2x16sHH", head)
            found.setdefault((user.split(b"\0")[0], number), file.read(length))
        return found

    def _usual_fields(self, header):
        _, time_at, color_at, infrared_at = POINT_FORMATS[self._kind]
        numbers = struct.unpack_from("<6d", header, 131)
        for i, name in enumerate("xyz"):
            yield Field(name, 4 * i, "<i4", pa.float64(), scale=numbers[i], offset=numbers[i + 3])
        yield Field("intensity", 12, "<u2", pa.uint16())
        if self._kind < NEW_LAYOUT:
            bits = [("return_number", 14, 0, 7), ("number_of_returns", 14, 3, 7)]
            bits += [("classification", 15, 0, 31)]
            flags = [("scan_direction", 14, 6), ("edge_of_flight_line", 14, 7)]
            flags += [("synthetic", 15, 5), ("key_point", 15, 6), ("withheld", 15, 7)]
            angle = Field("scan_angle", 16, "<i1", pa.float64(), scale=1.0)
            user_at, source_at = 17, 18
        else:
            bits = [("return_number", 14, 0, 15), ("number_of_returns", 14, 4, 15)]
            bits += [("classification", 16, 0, 255), ("scanner_channel", 15, 4, 3)]
            flags = [("scan_direction", 15, 6), ("edge_of_flight_line", 15, 7)]
            flags += [("synthetic", 15, 0), ("key_point", 15, 1), ("withheld", 15, 2)]
            flags += [("overlap", 15, 3)]
            angle = Field("scan_angle", 18, "<i2", pa.float64(), scale=DEGREES)
            user_at, source_at = 17, 20
        for name, at, shift, mask in bits:
            yield Field(name, at, "<u1", pa.uint8(), shift, mask)
        for name, at, shift in flags:
            yield Field(name, at, "<u1", pa.bool_(), shift, 1)
        yield angle
        yield Field("user_data", user_at, "<u1", pa.uint8())
        yield Field("point_source_id", source_at, "<u2", pa.uint16())
        if time_at is not None:
            yield Field("gps_time", time_at, "<f8", pa.float64())
        if color_at is not None:
            for i, name in enumerate(("red", "green", "blue")):
                yield Field(name, color_at + 2 * i, "<u2", pa.uint16())
        if infrared_at is not None:
            yield Field("nir", infrared_at, "<u2", pa.uint16())

    def _extra_fields(self, described, usual):
        """파일을 만든 쪽이 덧붙인 값. 이름과 자료형을 적어 둔 것만 열이 된다."""
        at = POINT_FORMATS[self._kind][0]
        for start in range(0, len(described or b"") // 192 * 192, 192):
            code, options, name = struct.unpack_from("<2xBB32s", described, start)
            if not code:  # 뜻을 적지 않은 바이트다. 이때 options는 그 길이다.
                at += options
                continue
            if code > 30:
                break  # 길이를 몰라 뒤의 자리도 알 수 없다.
            (dtype, kind), many = EXTRA_TYPES[(code - 1) % 10], (code - 1) // 10 + 1
            here, at = at, at + many * np.dtype(dtype).itemsize
            name = name.split(b"\0")[0].decode("utf-8", "replace").strip()
            # 값이 둘이나 셋씩인 것은 표준에서 없어졌다.
            if many > 1 or not name or at > self.record_size:
                continue
            while name in usual:
                name = f"extra_{name}"
            missing = scale = None
            if options & HAS_MISSING:
                wide = {"u": "<Q", "i": "<q", "f": "<d"}[dtype[1]]
                missing = struct.unpack_from(wide, described, start + 40)[0]
                if dtype == "<f4":
                    # 여기에는 float64로 적는다. -9999.9 같은 수는 맞춰야 칸의 값과 같아진다.
                    with np.errstate(over="ignore"):
                        missing = float(np.float32(missing))
            offset = 0.0
            if options & (HAS_SCALE | HAS_OFFSET):
                kind, scale = pa.float64(), 1.0
                if options & HAS_SCALE:
                    scale = struct.unpack_from("<d", described, start + 112)[0]
                if options & HAS_OFFSET:
                    offset = struct.unpack_from("<d", described, start + 136)[0]
            yield Field(name, here, dtype, kind, scale=scale, offset=offset, missing=missing)

    # ---------------------------------------------------------------- LAZ

    def _find_chunks(self, described):
        """압축한 묶음마다 몇 번째 점부터이고 파일의 어디부터인지."""
        try:
            import lazrs
        except ImportError as error:
            raise FileFormatError(
                f'{self.name}은(는) 압축된 LAZ입니다. pip install "gpuprep[lidar]"로 푸는 도구를 '
                "설치해 주세요."
            ) from error
        if described is None:
            raise FileFormatError(f"{self.name}에 압축을 풀 방법이 적혀 있지 않습니다. {GET_AGAIN}")
        self._described = described
        if not self.rows:
            return
        try:
            with open(self.path, "rb") as file:
                file.seek(self.body)
                table = lazrs.read_chunk_table(file, lazrs.LazVlr(described))
        except (lazrs.LazrsError, OSError, ValueError) as error:
            raise FileFormatError(
                f"{self.name}의 압축된 부분을 찾을 수 없습니다: {error}. {GET_AGAIN}"
            ) from error
        points, sizes = np.array(table, np.int64).reshape(-1, 2).T
        ends = np.concatenate([[0], np.cumsum(points)])
        places = self.body + 8 + np.concatenate([[0], np.cumsum(sizes)])
        # 묶음의 크기가 고정된 파일은 마지막 묶음도 가득 찬 것으로 적는다.
        used = int(np.searchsorted(ends, self.rows))
        if used >= len(ends) or places[used] > self.size:
            raise self._cut()
        self._counts = points[:used].copy()
        self._counts[-1] = self.rows - ends[used - 1]
        self._chunks = np.minimum(ends[: used + 1], self.rows)
        self._places = places[: used + 1]

    def count(self, first, most):
        if self._chunks is None:
            return super().count(first, most)
        # 묶음은 통째로만 풀 수 있다.
        mine = int(np.searchsorted(self._chunks, first))
        last = int(np.searchsorted(self._chunks, first + most, "right")) - 1
        while last <= mine or self._chunks[last] == first:  # 점이 없는 묶음도 있을 수 있다.
            last += 1
        return int(self._chunks[last]) - first

    def load(self, file, first, data, reading):
        if self._chunks is None:
            return super().load(file, first, data, reading)
        import lazrs

        mine, last = np.searchsorted(self._chunks, (first, first + len(data) // self.record_size))
        begin, end = int(self._places[mine]), int(self._places[last])
        packed = np.empty(end - begin, np.uint8)
        file.seek(begin)
        self.fill(file, packed, reading)
        sizes = np.diff(self._places[mine : last + 1])
        table = list(zip(self._counts[mine:last].tolist(), sizes.tolist(), strict=True))
        try:
            lazrs.decompress_points_with_chunk_table(packed, self._described, data, table)
        except (lazrs.LazrsError, ValueError) as error:
            raise FileFormatError(
                f"{self.name}의 {first + 1:,}번째 점부터 압축을 풀 수 없습니다: {error}. "
                "손상된 파일이면 다시 받아 주세요."
            ) from error
        return end
