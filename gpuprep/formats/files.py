"""파일 여러 개를 하나의 긴 표로 읽는다. 하나하나는 원래 형식의 Reader가 읽는다."""

import glob
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fnmatch import fnmatch
from itertools import accumulate
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from gpuprep.conveyor import undisturbed
from gpuprep.errors import FileFormatError, MissingFileError, OptionError
from gpuprep.formats import READERS, find_reader, kind_of
from gpuprep.gpu.types import missing_types
from gpuprep.json_text import OBJECTS, marked, together_as_json

# 파일을 여는 일은 대부분 디스크를 기다리는 것이라, 파일이 많으면 함께 여는 편이 빠르다.
OPEN_AT_ONCE = 8

# GPU는 파일 하나를 해석하는 데 크기와 상관없이 몇 ms가 든다. 이보다 작은 파일은 CPU가 먼저 끝난다.
SMALL_ON_GPU = 8 * 1024 * 1024


def open_files(where, **options):
    """where가 가리키는 모든 파일을 하나의 표로 읽는 Reader."""
    paths = find_files(where, READERS)
    makes = [find_reader(path) for path in paths]
    first = {make: path for make, path in zip(reversed(makes), reversed(paths), strict=True)}
    known = {name for make in first for name in getattr(make, "OPTIONS", ())}
    unknown = sorted(set(options) - known)
    if unknown:
        able = f"쓸 수 있는 설정: {', '.join(['chunk_size', *sorted(known)])}"
        raise OptionError(
            f"{paths[0].name}을(를) 읽을 때 쓸 수 없는 설정입니다: {', '.join(unknown)}. {able}."
        )

    def open_one(make, where):
        # 형식이 섞여 있으면 저마다 아는 설정만 준다.
        mine = getattr(make, "OPTIONS", ())
        return make(where, **{name: value for name, value in options.items() if name in mine})

    if any(getattr(make, "READS_MANY", False) for make in first):
        if len(first) > 1:
            one, other, *_ = sorted(first.values(), key=paths.index)
            raise FileFormatError(
                f"{one.name}과(와) {other.name}은(는) 형식이 달라 함께 읽을 수 없습니다. "
                f"읽을 것만 '폴더/**/*{kind_of(one)}'처럼 적어 주세요."
            )
        return open_one(makes[0], paths)
    if len(paths) == 1:
        return open_one(makes[0], paths[0])
    return SeveralFiles(open_one, makes, paths)


def find_files(where, kinds):
    """경로, `*`가 든 이름, 폴더, 또는 이것들의 목록이 가리키는 파일들. kinds는 확장자마다의 형식.

    목록은 적힌 순서대로, 나머지는 이름 순서대로 읽는다. 순서가 정해져야 결과도 하나로 정해진다.
    """
    if not isinstance(where, str | os.PathLike):
        found = [path for one in where for path in find_files(one, kinds)]
        if not found:
            raise MissingFileError("읽을 파일이 하나도 없습니다. 목록이 비어 있습니다.")
        return found
    path = Path(where)
    if path.is_dir():
        return _files_in(path, kinds)
    # 이름에 [1] 같은 글자가 정말로 들어 있는 파일도 있다.
    if path.exists():
        return [path]
    if glob.has_magic(str(where)):
        found = [Path(name) for name in glob.glob(str(where), recursive=True)]
        found = sorted((path for path in found if path.is_file()), key=_in_order)
        if found:
            return found
        raise MissingFileError(f"{str(where)!r}에 맞는 파일이 없습니다. 지금 폴더: {Path.cwd()}")
    raise MissingFileError(f"파일이 없습니다: {str(where)!r}. 지금 폴더: {Path.cwd()}")


def _files_in(folder, kinds):
    # 다른 도구는 _SUCCESS처럼 데이터가 아닌 파일을 밑줄이나 점으로 시작하는 이름으로 남긴다.
    found = [
        path
        for path in folder.iterdir()
        if path.is_file() and kind_of(path) in kinds and path.name[0] not in "._"
    ]
    if not found:
        inside = (kind_of(path) for path in folder.rglob("*") if kind_of(path) in kinds)
        example = next(inside, ".csv")
        raise MissingFileError(
            f"{str(folder)!r} 폴더 바로 아래에 읽을 수 있는 파일이 없습니다. 찾는 확장자: "
            f"{', '.join(kinds)}. 더 안쪽 폴더까지 읽으려면 "
            f"'{folder}/**/*{example}'처럼 적어 주세요."
        )
    mixed = sorted({kind_of(path) for path in found})
    if len({kinds[suffix] for suffix in mixed}) > 1:
        raise FileFormatError(
            f"{str(folder)!r} 폴더에 형식이 여러 가지 있습니다: {', '.join(mixed)}. "
            f"읽을 것만 '{folder}/*{mixed[0]}'처럼 적어 주세요."
        )
    return sorted(found, key=_in_order)


def would_read(asked, path, kinds):
    """path에 결과를 저장하면, asked를 다시 읽을 때 그 결과까지 읽게 되는지.

    asked는 find_files()에 준 것이다. 파일 하나를 콕 집어 적은 것은 해당하지 않는다.
    """
    if isinstance(asked, list | tuple):
        return any(would_read(one, path, kinds) for one in asked)
    where, target = Path(asked), path.resolve()
    if where.is_dir():
        is_data = kind_of(target) in kinds and target.name[0] not in "._"
        return is_data and target.parent == where.resolve()
    if where.exists() or not glob.has_magic(str(asked)):
        return False
    parts = where.absolute().parts
    fixed = next(i for i, part in enumerate(parts) if glob.has_magic(part))
    top = Path(*parts[:fixed]).resolve()
    return target.is_relative_to(top) and _fits(target.relative_to(top).parts, parts[fixed:])


def _fits(names, patterns):
    """폴더와 파일의 이름들이 `**`와 `*`가 든 이름에 맞는지. glob과 같은 규칙이다."""
    if not patterns:
        return not names
    if patterns[0] == "**":
        return any(_fits(names[i:], patterns[1:]) for i in range(len(names) + 1))
    if not names or names[0].startswith(".") and not patterns[0].startswith("."):
        return False
    return fnmatch(names[0], patterns[0]) and _fits(names[1:], patterns[1:])


def _in_order(path):
    """part2가 part10보다 앞에 오게, 숫자는 크기로 견준다."""
    pieces = re.split(r"(\d+)", str(path))
    numbers = [(int(piece), piece) if i % 2 else piece for i, piece in enumerate(pieces)]
    return numbers, str(path)


class SeveralFiles:
    """파일을 차례로 이어 읽는 Reader. 어떤 형식인지는 모른다."""

    def __init__(self, open_one, makes, paths):
        pool = ThreadPoolExecutor(OPEN_AT_ONCE)
        try:
            with undisturbed():
                opening = pool.map(open_one, makes, paths)
            readers = list(opening)
        finally:
            pool.shutdown(cancel_futures=True)
        self.paths = paths
        self.name = f"{readers[0].name} 외 {len(readers) - 1}개"
        self.size = sum(reader.size for reader in readers)
        self.rows = sum(getattr(reader, "rows", 0) for reader in readers)
        self.schema = _common_schema(readers)
        self.settings = [getattr(reader, "settings", None) for reader in readers]
        self.as_json = _common_marks(readers)
        wanted = marked(self.schema, self.as_json)
        self._readers = [
            reader.read_as(wanted) if hasattr(reader, "read_as") else reader for reader in readers
        ]

    def open(self, columns, device, reading):
        schema = pa.schema([field for field in self.schema if field.name in columns])
        return SeveralSource(self._readers, schema, device, reading)


@dataclass
class Part:
    """파일 하나의 청크에, 그것을 해석할 Source와 전체에서의 위치를 붙인 것."""

    source: object
    chunk: object
    end: int
    after: tuple

    @property
    def pieces(self):
        return self.chunk.pieces


class SeveralSource:
    def __init__(self, readers, schema, device, reading):
        self._readers = readers
        self._schema = schema
        self._device = device
        self._reading = reading
        self._opened = []
        self._used_cpu = False

    def chunks(self, on_read, after=(0, None)):
        """after는 (몇 번째 파일, 그 파일에서 읽기 시작할 곳)이다."""
        starts = accumulate((reader.size for reader in self._readers), initial=0)
        number, inside = after
        for i, (reader, start) in enumerate(zip(self._readers, starts, strict=False)):
            if i < number:
                continue
            begin = {} if i > number or inside is None else {"after": inside}
            # 읽을 차례가 된 파일만 연다. 한꺼번에 열면 파일이 많을 때 GPU 메모리를 다 쓴다.
            source = self._open(reader)
            self._opened.append(source)
            for chunk in source.chunks(
                lambda position, start=start: on_read(start + position), **begin
            ):
                there = i, getattr(chunk, "after", chunk.end)
                yield Part(source, chunk, start + chunk.end, there)
                del chunk

    def _open(self, reader):
        names = self._schema.names
        uploads = self._device == "gpu" and (
            reader.size < SMALL_ON_GPU or bool(missing_types(reader.schema, names))
        )
        source = reader.open(set(names), "cpu" if uploads else self._device, self._reading)
        mine = [(field.name, field.type) for field in reader.schema if field.name in names]
        if mine != [(field.name, field.type) for field in self._schema]:
            source = Fitted(source, reader.name, self._schema)
        if uploads:
            from gpuprep.gpu.reading import Uploaded

            source = Uploaded(source)
        return source

    def decode(self, part, first, last):
        # 청크는 순서대로 오므로, 이 파일의 청크를 받았으면 앞의 파일들은 다 해석한 것이다.
        while self._opened[0] is not part.source:
            self._close_first()
        return part.source.decode(part.chunk, first, last)

    def _close_first(self):
        source = self._opened.pop(0)
        self._used_cpu |= getattr(source, "used_cpu", False)
        source.close()

    @property
    def used_cpu(self):
        return self._used_cpu or any(getattr(source, "used_cpu", False) for source in self._opened)

    def close(self):
        while self._opened:
            self._close_first()


class Fitted:
    """파일 하나의 Source를, 자료형과 열의 순서가 schema와 같아지게 감싼 것."""

    def __init__(self, source, name, schema):
        self._source = source
        self._name = name
        self._schema = schema
        self.chunks = source.chunks
        self.close = source.close

    @property
    def used_cpu(self):
        return getattr(self._source, "used_cpu", False)

    def decode(self, chunk, first, last):
        rows = self._source.decode(chunk, first, last)
        if isinstance(rows, pa.RecordBatch):
            columns = [self._fit(rows.column(field.name), field) for field in self._schema]
            return pa.record_batch(columns, schema=self._schema)
        from gpuprep.gpu.table import GpuTable

        return GpuTable({f.name: self._fit_on_gpu(rows.columns[f.name], f) for f in self._schema})

    def _fit(self, column, field):
        if column.type == field.type:
            return column
        if pa.types.is_null(column.type):
            return pa.nulls(len(column), field.type)
        try:
            return column.cast(field.type)
        except pa.ArrowInvalid as error:
            raise self._would_change(field.name, pc.min_max(column).as_py().values()) from error

    def _fit_on_gpu(self, column, field):
        if column.type == field.type:
            return column
        import pylibcudf as plc

        from gpuprep.gpu.table import GpuColumn, data_type

        data = column.data
        if pa.types.is_floating(field.type) and pa.types.is_integer(column.type) and data.size():
            ends = [scalar.to_arrow() for scalar in plc.reduce.minmax(data)]
            try:
                pc.cast(pa.array(ends, column.type), field.type)
            except pa.ArrowInvalid as error:
                raise self._would_change(field.name, [end.as_py() for end in ends]) from error
        return GpuColumn(plc.unary.cast(data, data_type(field.type)), field.type)

    def _would_change(self, name, ends):
        """정수를 정확히 담지 못하는 소수로는 바꾸지 않는다. 번호 같은 값이 말없이 달라진다."""
        return FileFormatError(
            f"{self._name}의 {name!r} 열은 다른 파일에 소수가 있어 소수로 읽는데, 그러면 값이 "
            f"달라지는 큰 정수가 있습니다: {max(ends, key=abs)}. 이 파일은 따로 읽어 주세요."
        )


def _common_schema(readers):
    names = dict.fromkeys(name for reader in readers for name in reader.schema.names)
    for i, reader in enumerate(readers):
        lacks = names.keys() - set(reader.schema.names)
        if lacks and not getattr(reader, "keys_can_be_missing", False):
            j = next(j for j, other in enumerate(readers) if lacks & set(other.schema.names))
            raise FileFormatError(_different_columns(readers[min(i, j)], readers[max(i, j)]))
    return pa.schema([(name, _common_type(readers, name)) for name in names])


def _common_marks(readers):
    """열마다, 글자로 읽은 객체를 저장할 때 되돌릴지의 표시(json_text.py)."""
    marks = {}
    for name in dict.fromkeys(name for one in readers for name in getattr(one, "as_json", ())):
        # 값이 없던 파일은 무엇이든 될 수 있으니 다른 파일을 따른다.
        known = [
            getattr(reader, "as_json", {}).get(name)
            for reader in readers
            if name in reader.schema.names and name not in reader.blank
        ]
        marks[name] = together_as_json(known or [OBJECTS])
    return marks


def _different_columns(one, other):
    lines = [f"{one.name}과(와) {other.name}의 열이 다릅니다."]
    for a, b in ((one, other), (other, one)):
        only = [name for name in a.schema.names if name not in b.schema.names]
        if only:
            lines.append(f"{a.name}에만 있는 열: {', '.join(only)}.")
    lines.append("열이 같은 파일끼리 나눠 읽어 주세요.")
    return " ".join(lines)


def holding_all(kinds, guessed):
    """kinds의 값을 모두 담을 자료형. 없으면 None. 짐작한 것이면 글자로 둘 수 있다."""
    if len(set(kinds)) == 1:
        return kinds[0]
    if pa.uint64() not in kinds:  # int64에도 float64에도 다 담을 수 없다.
        if all(map(pa.types.is_integer, kinds)):
            return pa.int64()
        if all(pa.types.is_integer(kind) or pa.types.is_floating(kind) for kind in kinds):
            return pa.float64()
    # Parquet의 목록은 자료형을 바꿔 읽을 수 없어서, 짐작한 것일 때만 안쪽을 맞춘다.
    if guessed and all(map(pa.types.is_list, kinds)):
        return pa.list_(holding_all([kind.value_type for kind in kinds], guessed))
    return pa.string() if guessed else None


def _common_type(readers, name):
    """모든 파일의 값을 바꾸지 않고 담을 자료형.

    청크마다 자료형이 다를 수 없으므로 읽기 전에 정한다. 값이 하나도 없던 파일은 나머지를 따른다.
    """
    having = [reader for reader in readers if name in reader.schema.names]
    typed = [r for r in having if not pa.types.is_null(r.schema.field(name).type)]
    known = [reader for reader in having if name not in reader.blank] or typed or having
    kinds = list(dict.fromkeys(reader.schema.field(name).type for reader in known))
    guessed = all(name in reader.guessed for reader in known)
    found = holding_all(kinds, guessed)
    if found is None:
        places = {reader.schema.field(name).type: reader.name for reader in reversed(known)}
        raise FileFormatError(
            f"{name!r} 열의 자료형이 파일마다 달라 한 열로 이을 수 없습니다: "
            f"{', '.join(f'{places[kind]}은(는) {kind}' for kind in kinds)}. "
            "자료형이 같은 파일끼리 나눠 읽어 주세요."
        )
    # 글로 적힌 파일에서는 아직 못 본 값이 뒤에 나올 수 있다. 숫자라면 어떤 크기든 담게 해 둔다.
    unseen = len(having) < len(readers) or any(
        name in reader.blank and name in reader.guessed for reader in having
    )
    if unseen and pa.types.is_floating(found):
        return pa.float64()
    if unseen and pa.types.is_integer(found) and found != pa.uint64():
        return pa.int64()
    return found
