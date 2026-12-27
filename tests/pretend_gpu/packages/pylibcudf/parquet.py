"""Parquet 읽기와 쓰기. 안에서는 Arrow가 읽고 쓴다.

진짜가 만드는 파일의 바이트(페이지를 나누는 법, 인코딩을 고르는 법, 압축률)와 쓰는 시점은 흉내 내지
않는다. 다시 읽었을 때의 값, 자료형, 열 이름, key_value_metadata, 통계가 있는지만 맞춘다.
"""

import io
import os
import weakref
from enum import IntEnum

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pretend_device import PretendGpuError

from pylibcudf.column import Table, from_host, marks_of, to_host, valid_rows, values_of
from pylibcudf.rows import expect, working_space
from pylibcudf.types import TypeId, is_floating, is_timestamp

CompressionType = IntEnum(
    "CompressionType", "NONE AUTO SNAPPY GZIP BZIP2 BROTLI ZIP XZ ZLIB LZ4 LZO ZSTD", start=0
)
ColumnEncoding = IntEnum(
    "ColumnEncoding",
    "USE_DEFAULT DICTIONARY PLAIN DELTA_BINARY_PACKED DELTA_LENGTH_BYTE_ARRAY DELTA_BYTE_ARRAY "
    "BYTE_STREAM_SPLIT DIRECT DIRECT_V2 DICTIONARY_V2",
    start=0,
)
StatisticsFreq = IntEnum(
    "StatisticsFreq",
    "STATISTICS_NONE STATISTICS_ROWGROUP STATISTICS_PAGE STATISTICS_COLUMN",
    start=0,
)
CODECS = {
    CompressionType.NONE: "none",
    CompressionType.SNAPPY: "snappy",
    CompressionType.ZSTD: "zstd",
}


class SourceInfo:
    def __init__(self, sources):
        [path] = sources
        if not isinstance(path, (str, os.PathLike)):
            raise NotImplementedError("파일 경로만 읽습니다.")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        self.path = os.fspath(path)


class SinkInfo:
    """진짜는 파일 객체를 가리키기만 하고 붙들지 않는다. 먼저 사라지면 프로세스가 죽는다."""

    def __init__(self, sinks):
        [sink] = sinks
        if not isinstance(sink, io.IOBase):
            raise ValueError("sinks must be a list of io.IOBase")
        self._sink = weakref.ref(sink)

    @property
    def sink(self):
        sink = self._sink()
        if sink is None:
            raise PretendGpuError("쓸 파일 객체가 이미 사라졌습니다. 진짜는 프로세스가 죽습니다.")
        return sink


# ------------------------------------------------------------------ 읽기


class ParquetReaderOptions:
    def __init__(self, source):
        self.path, self.names, self.skip, self.rows = source.path, None, 0, None

    @staticmethod
    def builder(source):
        return ParquetReaderOptionsBuilder(source)

    def set_column_names(self, col_names):
        self.names = list(col_names)

    def set_skip_rows(self, skip_rows):
        self.skip = skip_rows

    def set_num_rows(self, nrows):
        self.rows = nrows


class ParquetReaderOptionsBuilder:
    def __init__(self, source):
        self._options = ParquetReaderOptions(source)

    def build(self):
        return self._options


class TableWithMetadata:
    def __init__(self, table):
        self.tbl = table


def read_parquet(options, stream=None, mr=None):
    try:
        with pq.ParquetFile(options.path) as file:
            names = options.names or file.schema_arrow.names
            missing = set(names) - set(file.schema_arrow.names)
            expect(not missing, f"non-existent column: {missing}", ValueError)
            sizes = [file.metadata.row_group(i).num_rows for i in range(file.num_row_groups)]
            ends = np.cumsum(sizes)
            total = int(ends[-1]) if sizes else 0
            first = min(options.skip, total)
            last = total if options.rows is None else min(first + options.rows, total)
            if first == last:
                raise NotImplementedError("행이 없는 구간은 읽지 않습니다.")
            groups = range(
                np.searchsorted(ends, first, side="right"), np.searchsorted(ends, last) + 1
            )
            table = file.read_row_groups(list(groups), columns=names, use_threads=False)
            first -= int(ends[groups[0]]) - sizes[groups[0]]
    except pa.ArrowException as error:
        raise RuntimeError(f"가짜 libcudf가 읽지 못했습니다: {error}") from error
    table = table.slice(first, table.num_rows - first).slice(0, last - options.skip)
    # 압축을 풀어 둘 자리도 VRAM에 든다.
    held = working_space(table.nbytes)
    columns = [from_host(_plain(table.column(name))) for name in names]
    del held
    return TableWithMetadata(Table(columns, table.num_rows))


def _plain(column):
    """Arrow가 적어 둔 자료형(사전, 배열의 크기)은 빼고 Parquet에 담긴 모양으로."""
    array = pa.concat_arrays(column.chunks)
    if isinstance(array, pa.ExtensionArray):
        array = array.storage
    if pa.types.is_dictionary(array.type):
        array = array.dictionary_decode()
    if pa.types.is_null(array.type):
        return pa.nulls(len(array), pa.int8())
    return array.cast(_plain_type(array.type))


def _plain_type(kind):
    texts = (
        pa.types.is_string,
        pa.types.is_large_string,
        pa.types.is_binary,
        pa.types.is_large_binary,
    )
    if any(test(kind) for test in texts):
        return pa.large_binary()
    if pa.types.is_dictionary(kind):
        return _plain_type(kind.value_type)
    lists = pa.types.is_list, pa.types.is_large_list, pa.types.is_fixed_size_list
    if any(test(kind) for test in lists):
        return pa.list_(kind.value_field.with_type(_plain_type(kind.value_type)))
    if pa.types.is_struct(kind):
        return pa.struct([field.with_type(_plain_type(field.type)) for field in kind])
    return kind


# ------------------------------------------------------------------ 쓰기


class ColumnInMetadata:
    def __init__(self, column):
        self.name, self.nullable, self.binary = "", True, False
        self.encoding = ColumnEncoding.USE_DEFAULT
        self.children = [ColumnInMetadata(child) for child in column.children()]

    def set_name(self, name):
        self.name = name
        return self

    def set_nullability(self, nullable):
        self.nullable = nullable
        return self

    def set_encoding(self, encoding):
        self.encoding = encoding
        return self

    def set_output_as_binary(self, binary):
        self.binary = binary
        return self

    def child(self, i):
        return self.children[i]


class TableInputMetadata:
    def __init__(self, table):
        self.column_metadata = [ColumnInMetadata(column) for column in table.columns()]


class ChunkedParquetWriterOptions:
    def __init__(self, sink):
        self.sink, self.columns = sink, None
        self.codec, self.pairs = CompressionType.SNAPPY, {}
        self.stats = StatisticsFreq.STATISTICS_ROWGROUP

    @staticmethod
    def builder(sink):
        return ChunkedParquetWriterOptionsBuilder(sink)


class ChunkedParquetWriterOptionsBuilder:
    def __init__(self, sink):
        self._options = ChunkedParquetWriterOptions(sink)

    def metadata(self, metadata):
        self._options.columns = metadata.column_metadata
        return self

    def compression(self, compression):
        self._options.codec = compression
        return self

    def key_value_metadata(self, metadata):
        [self._options.pairs] = metadata  # 파일마다 하나
        return self

    def stats_level(self, sf):
        self._options.stats = sf
        return self

    def build(self):
        return self._options


class _Lent(io.RawIOBase):
    """Arrow가 쓰는 바이트를 진짜처럼 memoryview로 넘긴다. 부르는 동안만 볼 수 있는 메모리다."""

    def __init__(self, sink):
        super().__init__()
        self._sink, self._at = sink, 0
        self.last_words = False

    def write(self, data):
        self._at += len(data)
        lent, sink = memoryview(bytes(data)), self._sink.sink
        try:
            sink.write(lent)
            lent.release()
        except BaseException as error:
            if self.last_words:
                return len(data)
            raise PretendGpuError(
                "libcudf가 부른 write()에서 예외가 나왔거나, 넘겨준 메모리를 계속 붙들고 있습니다. "
                f"진짜는 알 수 없는 SystemError가 되거나 틀린 내용을 씁니다: {error!r}"
            ) from error
        return len(data)

    def tell(self):
        return self._at

    def writable(self):
        return True


class ChunkedParquetWriter:
    @staticmethod
    def from_options(options, stream=None):
        made = object.__new__(ChunkedParquetWriter)
        made._options, made._writer, made._closed = options, None, False
        made._lent = _Lent(options.sink)
        return made

    def __del__(self):
        """진짜는 닫지 않고 버려도 소멸자가 닫으며 목차를 쓴다(libcudf.so의 ~impl이 close를 부른다).
        그래서 저장을 그만두는 동안에도 파일 객체가 살아 있어야 한다."""
        if not self._closed:
            self._lent.last_words = True
            self.close([])

    def write(self, table, partitions_info=None):
        options = self._options
        if self._closed:
            raise PretendGpuError("이미 닫은 파일에 씁니다.")
        expect(
            len(options.columns) == table.num_columns(),
            "Mismatch in metadata hierarchy",
            ValueError,
        )
        described = zip(table.columns(), options.columns, strict=True)
        arrays, fields = zip(
            *(_saved(to_host(one), one, how) for one, how in described), strict=True
        )
        # 표를 인코딩하고 압축해 담을 자리. 진짜가 얼마나 쓰는지는 모른다.
        held = working_space(sum(array.nbytes for array in arrays))
        schema = pa.schema(fields)
        if self._writer is None:
            self._writer = pq.ParquetWriter(
                self._lent,
                schema,
                compression=CODECS[options.codec],
                use_dictionary=False,
                write_statistics=options.stats != StatisticsFreq.STATISTICS_NONE,
                store_schema=False,
            )
            self._writer.add_key_value_metadata(options.pairs)
        self._writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
        options.sink.sink.flush()
        del held

    def close(self, metadata_file_path):
        if self._closed:
            raise PretendGpuError("파일을 두 번 닫습니다.")
        self._closed = True
        if self._writer is not None:
            self._writer.close()
            self._options.sink.sink.flush()
        return memoryview(b"")


def _saved(array, column, how):
    """to_host가 준 배열을 파일에 적을 자료형으로 바꾼 것과 그 이름."""
    kind, rows, marks = column.type().id(), len(array), marks_of(np.asarray(array.is_valid()))
    expect(how.nullable or not array.null_count, "Mismatch in metadata prescribed nullability")
    if is_floating(kind) and how.encoding != ColumnEncoding.PLAIN and rows:
        values = values_of(column)[valid_rows(column)]
        if (np.signbit(values) & (values == 0)).any():
            raise PretendGpuError(
                "PLAIN이 아니면 -0.0이 0.0으로 저장됩니다(같은 값을 한 번만 적어서)."
            )
    if kind == TypeId.STRING:
        array = array.cast(pa.binary())
        array = array if how.binary else array.view(pa.string())
    elif kind == TypeId.LIST and how.binary:
        items = column.child(1).type().id()
        expect(items in (TypeId.UINT8, TypeId.INT8), "Binary column has invalid child", ValueError)
        buffers = [
            marks,
            array.offsets.buffers()[1],
            array.values.buffers()[1] or pa.py_buffer(b""),
        ]
        array = pa.Array.from_buffers(pa.binary(), rows, buffers)
    elif kind == TypeId.LIST:
        items, field = _saved(array.values, column.child(1), how.child(1))
        buffers = [marks, array.offsets.buffers()[1]]
        array = pa.Array.from_buffers(pa.list_(field), rows, buffers, children=[items])
    elif kind == TypeId.STRUCT:
        inside = [
            _saved(array.field(i), child, one)
            for i, (child, one) in enumerate(zip(column.children(), how.children, strict=True))
        ]
        fields = pa.struct([field for _, field in inside])
        array = pa.Array.from_buffers(fields, rows, [marks], children=[one for one, _ in inside])
    elif is_timestamp(kind) and kind != TypeId.TIMESTAMP_DAYS:
        if kind == TypeId.TIMESTAMP_SECONDS:
            raise NotImplementedError("초 단위의 시각을 Parquet에 적는 것은 흉내 내지 않습니다.")
        array = array.view(pa.timestamp(array.type.unit, "UTC"))
    return array, pa.field(how.name, array.type, how.nullable)
