"""유전체 염기 서열(FASTQ) 읽기. 서열 하나가 한 행이다.

    @이름 설명
    ACGT...
    +
    IIII...      글자 하나가 염기 하나의 품질이다 (글자의 번호 - 33)

기록 하나가 언제나 네 줄인 파일을 읽는다. 서열을 여러 줄로 나눠 적은 옛 파일은, 품질에도 @와 +가
나올 수 있어 어디서 끝나는지가 앞부터 읽어야만 정해진다. 지금은 거의 쓰지 않는다.
"""

import numpy as np
from numba import njit

from gpuprep.errors import FileFormatError
from gpuprep.formats.fastq import cpu
from gpuprep.formats.records import RecordReader
from gpuprep.threads import over_rows

GET_AGAIN = "받다가 끊긴 파일이면 다시 받아 주세요."

NO_NAME, NO_PLUS, OTHER_LENGTH, BAD_QUALITY = range(1, 5)
PROBLEMS = {
    NO_NAME: "이름이 @로 시작하지 않습니다",
    NO_PLUS: "셋째 줄이 +로 시작하지 않습니다",
    OTHER_LENGTH: "서열과 품질의 길이가 다릅니다",
    BAD_QUALITY: "품질에 쓸 수 없는 글자가 있습니다",
}


class FastqReader(RecordReader):
    PLACES = 5  # 시작하는 자리와, 네 줄이 끝나는 자리(줄바꿈이 있는 곳)
    schema = cpu.SCHEMA

    def __init__(self, path):
        super().__init__(path)
        first = self.first_bytes(1)
        if first not in (b"", b"@", b"\n", b"\r"):
            what = "FASTA처럼 품질이 없는 파일입니다" if first == b">" else "FASTQ 파일이 아닙니다"
            raise FileFormatError(
                f"{self.name}은(는) {what}. 첫 글자가 @인 파일을 읽을 수 있습니다."
            )

    def find(self, data, position, at_end):
        ends = _newlines(data)
        if at_end and len(data) and data[-1] != 10:
            ends = np.append(ends, len(data))
        rows = len(ends) // 4
        places = np.empty((rows, 5), np.int64)
        places[:, 1:] = ends[: 4 * rows].reshape(rows, 4)
        places[:1, 0] = 0
        places[1:, 0] = places[:-1, 4] + 1
        checks = over_rows(
            lambda first, last: _check(data, places[first:last]), rows, len(data) if rows else 0
        )
        # 앞의 조각에 문제가 없을 때만 뒤의 조각까지 본다.
        before = 0
        for checked, problem in checks:
            before += checked
            if problem:
                break
        else:
            problem = 0
        used = int(places[before, 0]) if before < rows else int(places[-1, 4]) + 1 if rows else 0
        used = min(used, len(data))
        if problem or at_end and used < len(data):
            # 파일 끝의 빈 줄은 기록이 아니다. 뒤에 다른 것이 나오는지는 끝까지 읽어 봐야 안다.
            blank = _is_blank(data[used:])
            if not blank:
                problem = PROBLEMS.get(problem, "기록이 네 줄을 채우지 못하고 끝났습니다")
                raise self.broken(
                    position + used,
                    f"시작하는 기록이 잘못됐습니다. {problem}. 서열을 여러 줄로 적은 파일이면 먼저 "
                    f"네 줄로 바꿔 주세요(seqtk seq). {GET_AGAIN}",
                )
            if at_end:
                used = len(data)
        if (data[:used] >= 0x80).any():
            try:
                str(memoryview(data[:used]), "utf-8")
            except UnicodeDecodeError as error:
                raise self.broken(
                    position + error.start,
                    "UTF-8이 아닌 글자가 나왔습니다. 이름에 적힌 글자를 UTF-8로 바꿔 주세요.",
                ) from error
        return used, places[:before]

    def decoder(self, schema, device):
        if device == "cpu":
            return cpu.Decoder(schema)
        from gpuprep.formats.fastq.gpu import Decoder

        return Decoder(schema)


def _newlines(data):
    """줄바꿈이 있는 자리들."""
    parts = over_rows(lambda first, last: _find_newlines(data, first, last), len(data), len(data))
    return np.concatenate(parts)


@njit(cache=True, nogil=True)
def _find_newlines(data, first, last):
    count = 0
    for at in range(first, last):
        count += data[at] == 10
    found = np.empty(count, np.int64)
    number = 0
    for at in range(first, last):
        if data[at] == 10:
            found[number] = at
            number += 1
    return found


@njit(cache=True, nogil=True)
def _is_blank(data):
    for value in data:
        if value != 10 and value != 13:
            return False
    return True


@njit(cache=True, nogil=True)
def _check(data, places):
    """(문제가 없는 앞쪽 기록의 수, 그다음 기록의 문제)."""
    for row in range(len(places)):
        start, end, sequence_end, plus_end, quality_end = places[row]
        if start == end or data[start] != 64:
            return row, NO_NAME
        if sequence_end + 1 == plus_end or data[sequence_end + 1] != 43:
            return row, NO_PLUS
        size = cpu.trimmed(data, end + 1, sequence_end) - end
        if cpu.trimmed(data, plus_end + 1, quality_end) - plus_end != size:
            return row, OTHER_LENGTH
        bad = False
        for at in range(plus_end + 1, plus_end + size):
            bad |= (data[at] < 33) | (data[at] > 126)
        if bad:
            return row, BAD_QUALITY
    return len(places), 0
