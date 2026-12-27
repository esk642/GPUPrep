"""Parquet 파일 읽기.

    행 묶음(row group) | 행 묶음 | ... | 어디에 무엇이 있는지 적은 목차

목차만 읽으면 열 구성과 행의 수를 알 수 있고, 필요한 열만 골라 읽을 수 있다.
"""

from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from gpuprep.arrays import is_array
from gpuprep.errors import FileFormatError, GpuError
from gpuprep.formats import check_names

# 디스크에 한 번에 달라고 할 양.
BUFFER_SIZE = 1024 * 1024

# 칸 하나가 크면 GPU는 압축 조각 몇 백 개를 스레드 몇 백 개로 풀어 CPU보다 몇 배 느리다. 1KB부터
# 256KB까지 재 보니 16KB쯤에서 뒤집혔다.
BIG_CELL = 16 * 1024

# CPU는 처음의 이만큼을 읽어 보고 행 하나의 크기를 어림한다. 칸이 큰 그림이어도 부담이 없게 적다.
FIRST_ROWS = 64
# 청크 몇 개를 읽을 때마다 그동안 읽은 행의 크기로 청크의 행 수를 다시 정할지.
CHUNKS_BETWEEN = 8


@dataclass
class Chunk:
    """연속된 행. CPU에서는 이미 읽은 표이고, GPU에서는 어느 행인지만 담는다."""

    first: int
    rows: int
    end: int
    table: pa.RecordBatch | None = None

    @property
    def pieces(self):
        return self.rows

    @property
    def after(self):
        return self.first + self.rows


# 목록을 저장하는 여러 방법. 안쪽에서는 모두 list 하나로 다룬다.
LISTS = (
    pa.types.is_list,
    pa.types.is_large_list,
    pa.types.is_fixed_size_list,
    pa.types.is_list_view,
    pa.types.is_large_list_view,
)
BYTES = pa.types.is_large_binary, pa.types.is_binary_view, pa.types.is_fixed_size_binary


class ParquetReader:
    guessed = frozenset()

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        self.size = self.path.stat().st_size
        try:
            with pq.ParquetFile(self.path) as file:
                self.metadata = file.metadata
                self._stored = file.schema_arrow
        except pa.ArrowException as error:
            raise FileFormatError(
                f"{self.name}은(는) Parquet 파일이 아니거나 손상됐습니다. 받다가 끊긴 파일이면 "
                f"다시 받아 주세요. 원래 오류: {error}"
            ) from error
        check_names(self.name, self._stored.names, "파일을 만든 코드를 확인해 주세요.")
        self.rows = self.metadata.num_rows
        self.schema = pa.schema([(field.name, _plain(field.type)) for field in self._stored])
        self.blank = {field.name for field in self.schema if pa.types.is_null(field.type)}

    def open(self, columns, device, reading):
        schema = pa.schema([field for field in self.schema if field.name in columns])
        if device == "cpu":
            return CpuSource(self, schema, reading)
        if self._is_better_on_cpu(schema.names):
            from gpuprep.gpu.reading import Uploaded

            return Uploaded(CpuSource(self, schema, reading))
        return GpuSource(self, schema, reading)

    def _is_better_on_cpu(self, names):
        """그림이나 소리처럼 칸 하나가 큰 열이나, 길이를 정해 둔 바이트가 있는지.

        libcudf는 정해 둔 길이를 255까지만 바르게 저장했다. 읽을 때는 확인하지 못해서 맡기지 않는다.
        """
        if any(_has_fixed_bytes(self._stored.field(name).type) for name in names):
            return True
        flat = [j for j in self.places(names) if self.metadata.schema.column(j).path in names]
        return any(self.content([j]) > BIG_CELL * self.rows for j in flat)

    def places(self, names):
        """그 열들이 행 묶음에서 몇 번째인지."""
        # 목록과 객체의 안쪽은 "열.list.element"처럼 적혀 있다.
        inside = tuple(f"{name}." for name in names)
        paths = [self.metadata.schema.column(j).path for j in range(self.metadata.num_columns)]
        return [j for j, path in enumerate(paths) if path in names or path.startswith(inside)]

    def content(self, places):
        """그 자리들에 든, 압축만 푼 바이트의 수."""
        return sum(
            self.metadata.row_group(i).column(j).total_uncompressed_size
            for i in range(self.metadata.num_row_groups)
            for j in places
        )


def _plain(kind):
    """같은 값을 다르게 저장한 것뿐인 자료형은 하나로 맞춘다."""
    if pa.types.is_dictionary(kind):
        return _plain(kind.value_type)
    if isinstance(kind, pa.BaseExtensionType) and not is_array(kind):
        # UUID처럼 이름만 붙인 것이다. 이름은 알아도 다룰 방법이 없으니 저장된 모양으로 본다.
        return _plain(kind.storage_type)
    if pa.types.is_large_string(kind) or pa.types.is_string_view(kind):
        return pa.string()
    if any(is_bytes(kind) for is_bytes in BYTES):
        return pa.binary()
    if any(is_list(kind) for is_list in LISTS):
        return pa.list_(_plain(kind.value_type))
    if pa.types.is_struct(kind):
        return pa.struct([(field.name, _plain(field.type)) for field in kind])
    return kind


def _has_fixed_bytes(kind):
    if isinstance(kind, pa.BaseExtensionType):
        return not is_array(kind) and _has_fixed_bytes(kind.storage_type)
    if pa.types.is_struct(kind):
        return any(_has_fixed_bytes(field.type) for field in kind)
    if any(is_list(kind) for is_list in LISTS):
        return _has_fixed_bytes(kind.value_type)
    return pa.types.is_fixed_size_binary(kind)


def _groups_from(metadata, after):
    """(after번째 행부터 읽는 데 필요한 행 묶음들, 그 처음에서 건너뛸 행의 수)."""
    first = 0
    for i in range(metadata.num_row_groups):
        rows = metadata.row_group(i).num_rows
        if first + rows > after:
            return list(range(i, metadata.num_row_groups)), after - first
        first += rows
    return [], 0


class CpuSource:
    def __init__(self, reader, schema, reading):
        self._reader = reader
        self._schema = schema
        self._reading = reading

    def chunks(self, on_read, after=0):
        path, total = self._reader.path, self._reader.rows
        groups, skipped = _groups_from(self._reader.metadata, after)
        first = after
        try:
            # Arrow는 기본으로 파일 전체를 RAM에 미리 올려 둔다(pre_buffer). 우리는 읽기를 따로 앞서
            # 돌리고 있어서 그럴 필요가 없다.
            with pq.ParquetFile(path, pre_buffer=False, buffer_size=BUFFER_SIZE) as file:
                for batch in self._batches(file, groups):
                    cut = min(skipped, batch.num_rows)
                    batch, skipped = batch.slice(cut), skipped - cut
                    if not batch.num_rows:
                        continue
                    end = self._reader.size * (first + batch.num_rows) // total
                    on_read(end)
                    yield Chunk(first, batch.num_rows, end, batch)
                    first += batch.num_rows
        except (pa.ArrowException, OSError) as error:
            raise _broken(path, error) from error
        if first == after:
            yield Chunk(first, 0, self._reader.size, _empty(self._schema))

    def _batches(self, file, groups):
        """청크 크기쯤으로 나눈 행들.

        목차에는 압축만 푼 크기가 적혀 있는데, 같은 값이 되풀이되는 열은 메모리에서 몇 배로 커진다.
        그래서 읽은 것의 크기를 재 가며 한 번에 읽을 행의 수를 정한다.
        """
        metadata, names = self._reader.metadata, self._schema.names

        def read(rows, groups):
            for batch in file.iter_batches(rows, groups, names):
                yield batch.select(names).cast(self._schema)

        written = self._reader.content(self._reader.places(names)) / max(self._reader.rows, 1)
        row_size = written
        if groups:
            seen = next(read(FIRST_ROWS, groups[:1]))
            row_size = max(written, seen.nbytes / seen.num_rows)
        while groups:
            at_once = int(max(self._reading.chunk_size / max(row_size, 1), 1))
            count = rows = size = 0
            while count < len(groups) and rows < CHUNKS_BETWEEN * at_once:
                rows += metadata.row_group(groups[count]).num_rows
                count += 1
            for batch in read(at_once, groups[:count]):
                size += batch.nbytes
                yield batch
            row_size = max(written, size / max(rows, 1))
            groups = groups[count:]

    def decode(self, chunk, first, last):
        return chunk.table.slice(first, last - first)

    def close(self):
        pass


class GpuSource:
    """압축을 푸는 일부터 GPU가 한다."""

    def __init__(self, reader, schema, reading):
        self._reader = reader
        self._schema = schema
        self._reading = reading

    def chunks(self, on_read, after=0):
        """행 묶음을 청크 크기만큼 모은다.

        실제 읽기는 libcudf가 하지만, 그 전에 여기서 같은 부분을 읽어 둔다. 그래야 느린
        디스크를 기다리는 동안 GPU가 앞 청크를 처리할 수 있다.
        """
        metadata = self._reader.metadata
        groups, skipped = _groups_from(metadata, after)
        first, rows, content = after, -skipped, 0
        places = self._reader.places(self._schema.names)
        with open(self._reader.path, "rb", buffering=0) as file:
            for i in groups:
                group = metadata.row_group(i)
                end = self._touch(file, group, places)
                rows += group.num_rows
                content += sum(group.column(j).total_uncompressed_size for j in places)
                if i + 1 == metadata.num_row_groups:
                    end = self._reader.size
                on_read(end)
                if content >= self._reading.chunk_size or i + 1 == metadata.num_row_groups:
                    yield Chunk(first, rows, end)
                    first += rows
                    rows = content = 0
        if not groups:
            yield Chunk(first, 0, self._reader.size)

    def _touch(self, file, group, places):
        """places의 열들을 읽어 두고, 행 묶음이 끝나는 위치를 준다."""
        end = 0
        scratch = memoryview(bytearray(1 << 20))
        for j in range(group.num_columns):
            column = group.column(j)
            begin = column.data_page_offset
            if column.dictionary_page_offset is not None:
                begin = min(begin, column.dictionary_page_offset)
            stop = begin + column.total_compressed_size
            end = max(end, stop)
            if j in places:
                file.seek(begin)
                while begin < stop and (got := file.readinto(scratch[: stop - begin])):
                    begin += got
        return end

    def decode(self, chunk, first, last):
        import pylibcudf as plc

        from gpuprep.gpu.memory import memory_errors
        from gpuprep.gpu.table import GpuColumn, GpuTable

        if first == last:
            return GpuTable.from_arrow(_empty(self._schema))
        options = plc.io.parquet.ParquetReaderOptions.builder(
            plc.io.SourceInfo([str(self._reader.path)])
        ).build()
        options.set_column_names(self._schema.names)
        options.set_skip_rows(chunk.first + first)
        options.set_num_rows(last - first)
        try:
            with memory_errors():
                table = plc.io.parquet.read_parquet(options).tbl
        except RuntimeError as error:
            raise GpuError(
                f"GPU로 {self._reader.path.name}을(를) 읽지 못했습니다: {error}\n"
                '파일이 멀쩡하다면 write(..., device="cpu")로 바꿔 주세요.'
            ) from error
        columns = {}
        for field, column in zip(self._schema, table.columns(), strict=True):
            if is_array(field.type):
                columns[field.name] = GpuColumn.from_byte_lists(column, field.type)
            else:
                columns[field.name] = GpuColumn(_stored_as(column, field.type), field.type)
        return GpuTable(columns)

    def close(self):
        pass


def _stored_as(column, kind):
    """libcudf가 다르게 읽은 시각의 단위 등을 원래대로 바꾼다. 목록과 객체는 안쪽까지 본다."""
    import pylibcudf as plc

    from gpuprep.gpu.table import data_type
    from gpuprep.gpu.types import item_types

    inside = item_types(kind)
    if not inside:
        wanted = data_type(kind)
        return column if column.type() == wanted else plc.unary.cast(column, wanted)
    before = column.children()
    items = before[-len(inside) :]
    after = [_stored_as(item, one) for item, one in zip(items, inside, strict=True)]
    if all(new is old for new, old in zip(after, items, strict=True)):
        return column
    children = [*before[: len(before) - len(after)], *after]
    shape = column.null_mask(), column.null_count(), column.offset()
    return plc.Column(column.type(), column.size(), None, *shape, children)


def _empty(schema):
    return pa.RecordBatch.from_pylist([], schema=schema)


def _broken(path, error):
    return FileFormatError(
        f"{path.name}을(를) 읽는 중에 문제가 생겼습니다. 파일의 일부가 손상됐을 수 있으니 "
        f"다시 받거나 다시 저장해 주세요. 원래 오류: {error}"
    )
