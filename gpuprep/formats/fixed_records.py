"""모든 행이 파일에서 같은 길이인 형식(LAS, SEG-Y)이 함께 쓰는 읽기.

몇 번째 행이든 자리를 바로 알 수 있어서 위치를 찾는 일이 없다. 형식은 칸마다 몇 번째 바이트에
무엇이 있는지를 Field로 적기만 하고, 읽는 계산은 여기와 gpu/fields.py에 하나씩 있다. 한쪽을
고치면 함께 고친다.
"""

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from gpuprep.arrays import numpy_type
from gpuprep.errors import FileFormatError
from gpuprep.threads import over_rows


@dataclass(frozen=True)
class Field:
    """행 안의 at번째 바이트에 dtype으로 적힌 값 하나.

    shift, mask     한 정수에 여러 값이 들어 있으면, 오른쪽으로 옮긴 뒤 남길 비트.
    scale, offset   값 * scale + offset이 진짜 값일 때.
    scalar_at       SEG-Y의 좌표처럼, 곱하거나 나눌 수가 행마다 int16으로 따로 적혀 있을 때 그 자리.
                    양수면 곱하고 음수면 나누고 0이면 그대로 둔다.
    missing         이 값이면 빈 값이다.
    """

    name: str
    at: int
    dtype: str
    type: pa.DataType
    shift: int = 0
    mask: int = 0
    scale: float | None = None
    offset: float = 0.0
    scalar_at: int | None = None
    missing: int | float | None = None

    @property
    def is_calculated(self):
        return self.scale is not None or self.scalar_at is not None


def read_fields(fields, data, stride, rows):
    """이름마다의 Arrow 열."""
    outs = [np.empty(rows, numpy_type(field.type)) for field in fields]
    known = [None if field.missing is None else np.ones(rows, np.bool_) for field in fields]

    def work(first, last):
        # 0으로 나누거나 넘친 값은 inf와 NaN이 된다. 이 패키지의 다른 계산과 같다.
        with np.errstate(all="ignore"):
            for field, out, present in zip(fields, outs, known, strict=True):
                _read(field, data, stride, first, last, out, present)

    if rows and fields:
        over_rows(work, rows, rows * 8 * len(fields))
    return {
        field.name: pa.array(out, field.type, mask=None if present is None else ~present)
        for field, out, present in zip(fields, outs, known, strict=True)
    }


def _read(field, data, stride, first, last, out, present):
    def written(at, dtype):
        return np.ndarray(last - first, dtype, data, first * stride + at, (stride,))

    values = written(field.at, field.dtype)
    if field.mask:
        values = values >> field.shift & field.mask
    if present is not None:
        same = np.isnan(values) if field.missing != field.missing else values == field.missing
        present[first:last] = ~same
    if not field.is_calculated:
        out[first:last] = values
        return
    values = values.astype(np.float64)
    if field.scale is not None:
        values *= field.scale
        values += field.offset
    if field.scalar_at is not None:
        scalar = written(field.scalar_at, field.dtype[0] + "i2").astype(np.float64)
        values = np.where(
            scalar < 0, values / -scalar, np.where(scalar > 0, values * scalar, values)
        )
    # NaN의 비트는 장치마다 다르게 나온다.
    values[np.isnan(values)] = np.nan
    out[first:last] = values


@dataclass
class Chunk:
    data: np.ndarray
    pieces: int
    end: int
    after: int  # 다음 행의 번호


class FixedRecords:
    """형식마다 정할 것

    schema, rows
    body                          첫 행이 시작하는 파일 위치
    record_size                   한 행의 바이트 수
    fields                        칸마다의 Field
    load(file, first, data, reading)  first번째 행부터를 data에 채우고 끝나는 파일 위치를 준다.
    count(first, most)            한 번에 읽을 행의 수. most를 넘지 않아도 되면 넘지 않는다.
    others(names, data, rows, device)   fields로 나타낼 수 없는 열. 이름마다의 열이다.
    """

    guessed = blank = frozenset()

    def open(self, columns, device, reading):
        return FixedSource(self, columns, device, reading)

    def count(self, first, most):
        return min(max(most, 1), self.rows - first)

    def load(self, file, first, data, reading):
        start = self.body + first * self.record_size
        file.seek(start)
        self.fill(file, data, reading)
        return start + len(data)

    def fill(self, file, data, reading):
        if reading.fill(file, memoryview(data)) < len(data):
            raise FileFormatError(
                f"{self.name}이(가) 중간에 끝났습니다. 다른 프로그램이 저장하고 있으면 다 "
                "저장된 뒤에, 받다가 끊긴 파일이면 다시 받은 뒤에 실행해 주세요."
            )

    def others(self, names, data, rows, device):
        return {}


class FixedSource:
    def __init__(self, reader, columns, device, reading):
        self._reader = reader
        self._reading = reading
        self._schema = pa.schema([field for field in reader.schema if field.name in columns])
        self._fields = [field for field in reader.fields if field.name in columns]
        self._device = device
        self._pinned = None
        if device == "gpu":
            from gpuprep.gpu.kernels import PinnedMemory

            self._pinned = PinnedMemory()

    def chunks(self, on_read, after=0):
        reader, first = self._reader, after
        if first >= reader.rows:
            # 행이 없어도 다음 단계가 열 구성을 알 수 있어야 한다.
            yield Chunk(np.empty(0, np.uint8), 0, reader.size, reader.rows)
            return
        with open(reader.path, "rb", buffering=0) as file:
            while first < reader.rows:
                count = reader.count(first, self._reading.chunk_size // reader.record_size)
                size = count * reader.record_size
                data = (
                    np.empty(size, np.uint8)
                    if self._pinned is None
                    else self._pinned.allocate(size)
                )
                end = reader.load(file, first, data, self._reading)
                first += count
                end = reader.size if first == reader.rows else end
                on_read(end)
                yield Chunk(data, count, end, first)
                del data

    def decode(self, chunk, first, last):
        size, rows = self._reader.record_size, last - first
        data, names = chunk.data[first * size : last * size], self._schema.names
        if self._device == "cpu":
            columns = read_fields(self._fields, data, size, rows)
            columns |= self._reader.others(names, data, rows, "cpu")
            return pa.record_batch([columns[name] for name in names], schema=self._schema)
        import cupy as cp

        from gpuprep.gpu import fields
        from gpuprep.gpu.table import GpuTable

        if not rows:
            return GpuTable.from_arrow(pa.RecordBatch.from_pylist([], schema=self._schema))
        data = cp.asarray(data)
        columns = fields.read_fields(self._fields, data, size, rows)
        columns |= self._reader.others(names, data, rows, "gpu")
        return GpuTable({name: columns[name] for name in names})

    def close(self):
        if self._pinned is not None:
            self._pinned.close()
