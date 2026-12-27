"""CSV 파일 쓰기. 첫 줄은 열 이름이고, 행을 잇는 일은 line_writing.py가 한다.

글자는 늘 따옴표로 감싼다. 그래야 다시 읽을 때 빈 글자나 줄바꿈이 든 글자를 알아볼 수 있다.
"""

import pyarrow as pa

from gpuprep.arrays import is_array
from gpuprep.errors import FileFormatError
from gpuprep.formats.line_writing import EMPTY, QUOTED, RAW, LineWriter, as_texts


class CsvWriter(LineWriter):
    def __init__(self, path, schema, ends=()):
        self.check(schema)
        names = ['"' + name.replace('"', '""') + '"' for name in schema.names]
        # 열이 하나뿐일 때 빈 값을 비워 두면 빈 줄이 되고, 다시 읽을 때 그 행이 사라진다.
        self._missing = QUOTED if len(names) == 1 else EMPTY
        prefixes = [b"", *[b","] * (len(names) - 1)]
        super().__init__(path, prefixes, b"\n", ends, (",".join(names) + "\n").encode())

    @staticmethod
    def check(schema):
        binary = [field.name for field in schema if pa.types.is_binary(field.type)]
        if binary:
            raise FileFormatError(
                f"CSV에는 바이너리 열({', '.join(binary)})을 저장할 수 없습니다. "
                "select()로 빼거나 .parquet으로 저장해 주세요."
            )
        nested = [field.name for field in schema if pa.types.is_nested(field.type)]
        if nested:
            name = nested[0]
            raise FileFormatError(
                f"CSV의 칸에는 목록이나 객체({', '.join(nested)})를 담을 수 없습니다. "
                ".jsonl이나 .parquet으로 저장하거나, 글자 목록이면 "
                f'{name}=col("{name}").join(", ")처럼 이어 주세요.'
            )
        arrays = [field.name for field in schema if is_array(field.type)]
        if arrays:
            raise FileFormatError(
                f"CSV의 칸에는 배열({', '.join(arrays)})을 담을 수 없습니다. "
                ".parquet으로 저장해 주세요."
            )

    def _values(self, batch):
        found = []
        for column in batch.columns:
            values = as_texts(column, QUOTED if column.type == pa.string() else RAW)
            values.note_missing(column, self._missing)
            found.append(values)
        return found
