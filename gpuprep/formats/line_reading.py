"""한 줄이 한 행인 형식(CSV, JSONL)이 함께 쓰는 읽기.

줄의 끝을 찾는 법, 값을 읽는 법, 오류에 적을 말만 형식마다 다르다. 자료형은 파일에 적혀 있지 않아
처음에 한 번 짐작해 정한다(sampling.py). 청크마다 정하면 청크 크기에 따라 결과가 달라진다.
"""

import copy
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from gpuprep.errors import FileFormatError
from gpuprep.exact_sum import LARGEST_EXACT
from gpuprep.formats.blocks import read_blocks
from gpuprep.formats.sampling import LONGEST_RECORD, TYPE_NAMES, innermost

# 메모리가 모자라면 청크 하나를 이만큼까지 나눠 읽는다.
PIECES = 256

# 파일의 맨 앞에 있으면 UTF-8이라는 표시이고, 다른 곳에 있으면 글자다.
BOM = b"\xef\xbb\xbf"


class LineReader:
    """형식마다 정할 것

    body                           첫 행이 시작하는 파일 위치
    ADVICE                         줄이 끝나지 않을 때 무엇을 확인할지
    lines_end(data)                온전히 끝난 마지막 줄의 다음 위치. 없으면 0
    cuts(data, pieces)             data를 줄 사이에서 pieces조각으로 나누는 자리들. 이으면 전체다.
    parse(data, position, schema)  온전한 줄들을 CPU에서 읽은 표. position은 파일에서의 위치다.
    gpu_decoder()                  GPU용 해석기. gpu/reading.py의 LineDecoder다.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.name
        self.size = self.path.stat().st_size
        # 이 파일에서는 소수를 보지 못했는데 다른 파일 때문에 소수로 읽는 열의 이름.
        self.whole = frozenset()

    def read_as(self, schema):
        same = copy.copy(self)
        # 시각처럼 글로 적힌 것만 보고는 알 수 없는 자료형은, 값이 정말 하나도 없는지만 본다.
        same.schema = pa.schema([field.with_type(_written(field.type)) for field in schema])
        sure = {f.name for f in self.schema if innermost(f.type) == pa.float64()} - self.blank
        decimals = {f.name for f in same.schema if innermost(f.type) == pa.float64()}
        same.whole = frozenset(decimals - sure)
        return same

    def open(self, columns, device, reading):
        schema = pa.schema([field for field in self.schema if field.name in columns])
        decoder = self.gpu_decoder() if device == "gpu" else CpuDecoder
        return LineSource(self, decoder(self, schema), reading)

    def unfinished(self, position):
        return FileFormatError(
            f"{self.name}의 {position:,}바이트 위치부터 줄이 끝나지 않습니다. {self.ADVICE}"
        )

    def not_utf8(self, what):
        return FileFormatError(
            f"{self.name}의 {what} UTF-8이 아닙니다. UTF-8로 바꿔 주세요: "
            f"iconv -f CP949 -t UTF-8 {self.name} > utf8{self.path.suffix}"
        )

    def not_empty(self, name, value):
        """다른 파일을 보고 자료형을 정한 열에 값이 있다."""
        return FileFormatError(
            f"{self.name}의 {name!r} 열에는 값이 없는 줄 알았는데 {value}이(가) 나왔습니다. 다른 "
            "파일의 이 열은 글로 적힌 값을 읽을 수 없는 자료형입니다. 이 파일만 먼저 같은 자료형의 "
            ".parquet으로 바꿔 주세요."
        )

    def check_whole(self, name, texts):
        """정수로 적힌 글자 중 소수로 바꾸면 값이 달라질 만큼 큰 것이 있으면 오류를 낸다.

        다른 파일에 소수가 있다는 이유로 이 파일의 번호가 말없이 달라지면 안 된다.
        """
        texts = pc.ascii_trim(texts, " \t")
        texts = texts.filter(pc.match_substring_regex(texts, r"^[+-]?\d+$"))
        digits = pc.ascii_ltrim(texts, "+-0")
        size, limit = pc.binary_length(digits), str(LARGEST_EXACT)
        # 자릿수가 같으면 글자의 순서가 곧 숫자의 순서다.
        same_size = pc.and_(pc.equal(size, len(limit)), pc.greater(digits, limit))
        bad = texts.filter(pc.or_(pc.greater(size, len(limit)), same_size))
        if len(bad):
            raise FileFormatError(
                f"{self.name}의 {name!r} 열은 다른 파일에 소수가 있어 소수로 읽는데, 그러면 값이 "
                f"달라지는 큰 정수가 있습니다: {bad[0]}. 그대로 두려면 "
                f"read(..., types={{{name!r}: str}}), 조금 달라져도 되면 "
                f"types={{{name!r}: float}}로 적어 주세요."
            )


def _written(kind):
    """글로 적힌 값에서 바로 읽을 수 있는 자료형이면 그대로, 아니면 빈 값만 담는 자료형."""
    if pa.types.is_list(kind):
        return pa.list_(_written(kind.value_type))
    return kind if kind in TYPE_NAMES else pa.null()


class Chunk:
    """온전한 줄만 담은 파일의 한 부분."""

    def __init__(self, data, end, cuts):
        self.data = data
        self.end = end
        self.pieces = PIECES if len(data) else 0
        self._find_cuts = cuts
        self._cuts = None

    def part(self, first, last):
        """(그 조각들의 바이트, 시작하는 파일 위치)."""
        begin, stop = 0, len(self.data)
        if (first, last) != (0, self.pieces):
            # 줄의 위치는 메모리가 모자라 나눠야 할 때만 찾는다.
            if self._cuts is None:
                self._cuts = self._find_cuts(self.data, self.pieces)
            begin, stop = self._cuts[first], self._cuts[last]
        return self.data[begin:stop], self.end - len(self.data) + int(begin)


class LineSource:
    def __init__(self, reader, decoder, reading):
        self._reader = reader
        self._decoder = decoder
        self._reading = reading

    def chunks(self, on_read, after=None):
        reader = self._reader

        def split(data, position, at_end):
            if at_end:
                return len(data), None
            used = reader.lines_end(data)
            if not used and len(data) > LONGEST_RECORD:
                raise reader.unfinished(position)
            return used, None

        empty = True
        for data, _, end in read_blocks(
            reader.path,
            after or reader.body,
            self._decoder.allocate,
            self._reading,
            split,
            on_read,
        ):
            empty = False
            yield Chunk(data, end, reader.cuts)
        if empty:
            yield Chunk(np.empty(0, np.uint8), reader.size, reader.cuts)

    def decode(self, chunk, first, last):
        return self._decoder.decode(*chunk.part(first, last))

    @property
    def used_cpu(self):
        """GPU로 읽다가 CPU에 넘긴 것이 있는지."""
        return self._decoder.used_cpu

    def close(self):
        self._decoder.close()


class CpuDecoder:
    used_cpu = True

    def __init__(self, reader, schema):
        self._reader = reader
        self._schema = schema

    def allocate(self, size):
        return np.empty(size, np.uint8)

    def decode(self, data, position):
        return self._reader.parse(data, position, self._schema)

    def close(self):
        pass


def short(text):
    """오류 메시지에 적을 값. 따옴표를 닫지 않은 값은 파일의 나머지 전부일 수도 있다."""
    return repr(text if len(text) <= 80 else f"{text[:80]}...")


def one_batch(table):
    """나눠 읽은 표를 한 덩어리로. 행이 없어도 하나를 준다."""
    columns = [column.combine_chunks() for column in table.columns]
    return pa.record_batch(columns, schema=table.schema)
