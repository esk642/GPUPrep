import pyarrow as pa
import pyarrow.parquet as pq

from gpuprep.errors import FileFormatError
from gpuprep.formats.parquet import footer

# Parquet은 행 묶음(row group)이 너무 작으면 파일이 커지고 읽기도 느려진다.
# 필터를 거친 청크는 아주 작을 수 있어서 이만큼 모아서 쓴다.
ROW_GROUP_BYTES = 64 * 1024 * 1024


class ParquetWriter:
    def __init__(self, path, schema, ends=()):
        """ends는 이어 쓸 때 이미 저장된 부분들이 끝나는 위치. 부분마다 온전한 Parquet이다."""
        self._path = path
        self._schema = schema
        self._ends = list(ends)
        self._file = self._sink = None
        self._open()
        self.bytes_at_once = ROW_GROUP_BYTES
        self._waiting = []
        self._waiting_bytes = 0
        self._has_rows = False

    @staticmethod
    def check(schema):
        try:
            pq.ParquetWriter(pa.BufferOutputStream(), schema).close()
        except pa.ArrowException as error:
            raise FileFormatError(
                f"Parquet에 저장할 수 없는 열이 있습니다. select()로 빼 주세요: {error}"
            ) from error

    def write(self, batch):
        """받은 행을 모두 파일에 썼으면 True, 아직 모으는 중이면 False."""
        self._waiting.append(batch)
        self._has_rows |= batch.num_rows > 0
        self._waiting_bytes += batch.nbytes
        if self._waiting_bytes >= self.bytes_at_once:
            self._flush()
        return not self._waiting

    def _open(self):
        if self._ends:
            self._sink = open(self._path, "ab")
        self._file = pq.ParquetWriter(self._sink or self._path, self._schema)

    def _close_part(self):
        if self._waiting:
            self._flush()
        if self._file is None:
            return
        self._file.close()
        if self._sink is not None:
            self._sink.close()
        self._file = self._sink = None
        self._has_rows = False
        self._ends.append(self._path.stat().st_size)

    def save_point(self):
        """받은 행을 모두 파일에 쓰고, 여기까지만으로도 읽을 수 있게 한다."""
        # 정렬처럼 다 읽을 때까지 내보내지 않는 단계가 있으면 새로 받은 행이 없을 때가 많다.
        if self._has_rows:
            self._close_part()
        return self._ends

    def _flush(self):
        if self._file is None:
            self._open()
        table = pa.Table.from_batches(self._waiting, self._schema)
        self._file.write_table(table)
        self._waiting = []
        self._waiting_bytes = 0

    def close(self):
        self._close_part()
        if len(self._ends) > 1:
            with open(self._path, "r+b") as file:
                footer.join(file, self._ends)

    def abort(self):
        if self._file is not None:
            self._file.close()
        if self._sink is not None:
            self._sink.close()
