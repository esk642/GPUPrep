import base64
import threading

import pyarrow as pa
import pylibcudf as plc

from gpuprep.arrays import is_array
from gpuprep.conveyor import WriteBehind, undisturbed
from gpuprep.formats.parquet import footer
from gpuprep.gpu.memory import MARGIN
from gpuprep.gpu.table import GpuTable
from gpuprep.gpu.types import item_types

# 한 번 쓸 때마다 크기와 상관없이 20ms쯤 걸린다. CPU보다 크게 모아야 GPU가 쉬지 않는다.
BYTES_AT_ONCE = 256 * 1024 * 1024

# ZSTD는 Snappy보다 빠르고 파일도 훨씬 작지만, 데이터가 적어도 작업 공간이 256MB 넘게 든다.
ZSTD_NEEDS = 2 * 1024**3

# 칸의 평균이 이보다 크면 같은 값을 찾지 않고 그대로 적는다. 긴 글은 견주는 데 오래 걸리고 같은 것도
# 드물다. 웹페이지 5GB의 저장이 15.9초에서 7.1초가 됐고 파일의 크기는 같았다.
LONG_CELL = 1024


class GpuParquetWriter:
    """GPU에서 압축까지 끝낸 바이트만 내려받아 파일에 쓴다."""

    @staticmethod
    def can_store(schema):
        """다시 읽었을 때 원래 자료형으로 돌아오는 열만 있는지."""
        return all(map(_can_store, schema.types))

    def __init__(self, path, schema, memory, ends=()):
        self._schema = schema
        self._memory = memory
        self._file = None
        self._path = path
        self._ends = list(ends)
        self.output = WriteBehind(path, append=bool(ends))
        # libcudf는 이 객체를 가리키기만 하고 붙들지 않는다. 먼저 사라지면 프로세스가 죽는다.
        self._sink = plc.io.SinkInfo([self.output])
        kinds = plc.io.types.CompressionType
        # 그림은 잘 줄지 않는다. ZSTD는 11% 작지만 저장이 1.7배 걸린다.
        few = memory.budget < ZSTD_NEEDS or any(map(is_array, schema.types))
        self._compression = kinds.SNAPPY if few else kinds.ZSTD
        self._job = memory.job(saving=True)
        # 처음에는 얼마나 필요한지 모르므로 조금만 모아서 재 본다.
        self.bytes_at_once = BYTES_AT_ONCE
        self._target = min(BYTES_AT_ONCE, memory.budget // 16)
        self._waiting = []
        self._waiting_bytes = 0
        # VRAM이 모자라면 처리 스레드가 기다리는 표를 대신 파일로 내보낸다.
        self._lock = threading.Lock()
        memory.relief.append(self._make_room)

    def write(self, table):
        """받은 행을 모두 압축해 파일로 넘겼으면 True, 아직 모으는 중이면 False."""
        with self._lock:
            self._waiting.append(table)
            self._waiting_bytes += table.nbytes
            total = self._memory.saving
            total.largest_table = max(total.largest_table, table.nbytes)
            if self._waiting_bytes >= self._target:
                self._flush()
            return not self._waiting

    def _make_room(self):
        with self._lock:
            had_some = bool(self._waiting)
            if had_some:
                self._flush()
            return had_some

    def _flush(self):
        waiting, self._waiting = self._waiting, []
        try:
            with self._memory.reserve(self._waiting_bytes):
                joined = GpuTable.concat(waiting)
        except MemoryError:
            joined = None
        if joined is not None:
            waiting = [joined]
        while waiting:
            self._write_rows(waiting.pop(0))
        # 모은 표와 압축에 드는 양을 합쳐 상한의 절반까지만 쓴다. 나머지는 처리 쪽의 몫이다.
        times = 1 + MARGIN * self._memory.saving.largest_need / max(self._waiting_bytes, 1)
        self._target = min(self.bytes_at_once, int(self._memory.budget / 2 / times))
        self._waiting_bytes = 0

    def _write_rows(self, table):
        for _ in self._job.fit(
            table.num_rows,
            lambda first, last: self._encode(_storable(table.rows(first, last))),
            table.nbytes,
        ):
            pass

    def _encode(self, table):
        # libcudf가 파일에 쓰려고 파이썬을 되부르는 순간에 Ctrl+C가 들어오면, 멈추라는 예외가 알 수
        # 없는 SystemError로 바뀐다.
        with undisturbed():
            if self._file is None:
                self._file = self._open(table)
            self._file.write(table)
        self.output.check()
        return True

    def _open(self, table):
        metadata = plc.io.types.TableInputMetadata(table)
        columns = zip(metadata.column_metadata, self._schema, table.columns(), strict=True)
        for column, field, stored in columns:
            _describe(column, field.name, field.type, stored)
        options = (
            plc.io.parquet.ChunkedParquetWriterOptions.builder(self._sink)
            .metadata(metadata)
            .compression(self._compression)
        )
        if any(map(is_array, self._schema.types)):
            # 배열의 크기는 Arrow가 자료형을 적어 두는 자리에 적는다. CPU의 저장도 그렇게 한다.
            schema = base64.b64encode(self._schema.serialize()).decode()
            options.key_value_metadata([{"ARROW:schema": schema}])
            # 가장 작은 값과 큰 값을 적으면 그림 두 장이 파일의 목차에 통째로 들어간다.
            options.stats_level(plc.io.types.StatisticsFreq.STATISTICS_NONE)
        return plc.io.parquet.ChunkedParquetWriter.from_options(options.build())

    def _close_part(self):
        if self._waiting:
            self._flush()
        if self._file is not None:
            with undisturbed():
                self._file.close([])
            self._file = None
            self._ends.append(self.output.tell())

    def save_point(self):
        """받은 행을 모두 파일에 쓰고, 여기까지만으로도 읽을 수 있게 한다."""
        with self._lock:
            self._close_part()
        self.output.wait()
        return self._ends

    def close(self):
        self._close_part()
        self.output.finish()
        if len(self._ends) > 1:
            with open(self._path, "r+b") as file:
                footer.join(file, self._ends)

    def abort(self):
        self._waiting = []
        self.output.abort()
        self._file = None


def _can_store(kind):
    if pa.types.is_timestamp(kind):
        return kind.tz == "UTC" and kind.unit != "s"
    return all(map(_can_store, item_types(kind)))


def _storable(table):
    """배열 열은 바이트의 목록으로 바꾼다. 경계가 64비트인 글자 열을 못 받을 수 있다."""
    return plc.Table(
        [
            column.as_byte_lists() if is_array(column.type) else column.data
            for column in table.columns.values()
        ]
    )


def _describe(column, name, kind, stored):
    """열 하나를 어떻게 적을지. 목록과 객체는 안쪽까지 정한다."""
    column.set_name(name)
    column.set_nullability(True)
    if pa.types.is_floating(kind):
        # 같은 값을 한 번만 적는 방식(dictionary)은 0.0과 -0.0을 하나로 합쳐 버린다.
        column.set_encoding(plc.io.types.ColumnEncoding.PLAIN)
    if kind == pa.binary() or is_array(kind):
        column.set_output_as_binary(True)
    if is_array(kind):
        # 같은 그림을 찾아 한 번만 적으려고 바이트를 모두 견주는 것은 헛일이다.
        column.set_encoding(plc.io.types.ColumnEncoding.PLAIN)
    if kind in (pa.string(), pa.binary()):
        content = stored.data()
        if content is not None and content.size > LONG_CELL * stored.size():
            column.set_encoding(plc.io.types.ColumnEncoding.PLAIN)
    if pa.types.is_list(kind):
        # 0번은 행의 경계다.
        _describe(column.child(1), "element", kind.value_type, stored.child(1))
    elif pa.types.is_struct(kind):
        for i, field in enumerate(kind):
            _describe(column.child(i), field.name, field.type, stored.child(i))
