"""웹 기록(WARC) 읽기. 기록 하나가 한 행이다.

    WARC/1.0
    WARC-Type: response
    Content-Length: 26414
    ...
    (빈 줄)
    내용 26414바이트. 웹에서 받은 것이면 HTTP 헤더, 빈 줄, 본문이다.
    (빈 줄 둘)

내용이 몇 바이트인지는 헤더를 읽어야 알 수 있어서, 기록의 위치는 처음부터 차례로 찾는다.
"""

import numpy as np
from numba import njit

from gpuprep.errors import FileFormatError
from gpuprep.formats.records import RecordReader
from gpuprep.formats.warc import cpu
from gpuprep.text import MOST_BYTES

GET_AGAIN = "받다가 끊긴 파일이면 다시 받아 주세요."

NOT_A_RECORD, NO_LENGTH = 1, 2
PROBLEMS = {
    NOT_A_RECORD: "기록이 WARC/로 시작하지 않습니다",
    NO_LENGTH: "기록의 길이(Content-Length)를 읽을 수 없습니다",
}


class WarcReader(RecordReader):
    PLACES = 3  # 헤더, 내용, 내용의 끝
    schema = cpu.SCHEMA

    def __init__(self, path):
        super().__init__(path)
        first = self.first_bytes(64).lstrip(b"\r\n")
        if first and not first.startswith(b"WARC/"):
            raise FileFormatError(f"{self.name}은(는) WARC 파일이 아닙니다. {GET_AGAIN}")

    def find(self, data, position, at_end):
        places, used, problem = _find_records(data)
        if problem:
            raise self.broken(position + used, f"{PROBLEMS[problem]}. {GET_AGAIN}")
        if len(places) and (places[:, 2] - places[:, 1]).max() > MOST_BYTES:
            raise self.broken(position, "2GB가 넘는 기록이 있습니다. 그 기록을 빼고 저장해 주세요.")
        if at_end:
            if data[used:].tobytes().strip(b"\r\n"):
                raise self.broken(
                    position + used, f"시작하는 기록이 중간에 끊겼습니다. {GET_AGAIN}"
                )
            used = len(data)
        return used, places

    def decoder(self, schema, device):
        if device == "cpu":
            return cpu.Decoder(schema)
        from gpuprep.formats.warc.gpu import Decoder

        return Decoder(schema)


@njit(cache=True, nogil=True)
def _find_records(data):
    """(온전한 기록마다의 자리들, 그 뒤의 위치, 문제)."""
    found = []
    used = 0
    while True:
        at = used
        while at < len(data) and (data[at] == 10 or data[at] == 13):
            at += 1
        for i, letter in enumerate((87, 65, 82, 67, 47)):  # WARC/
            if at + i < len(data) and data[at + i] != letter:
                return _as_array(found), at, NOT_A_RECORD
        begin, length, ended = at, np.int64(-1), False
        while at < len(data):
            line, end, at = cpu.next_line(data, at, len(data))
            if at > len(data):
                break
            if line == end:
                ended = True
                break
            if length < 0 and end - line > 15 and cpu.is_named(data, line, cpu.LENGTH_NAME):
                length = _number(data, line + 15, end)
                if length < 0:
                    return _as_array(found), begin, NO_LENGTH
        if ended and length < 0:
            return _as_array(found), begin, NO_LENGTH
        if not ended or length > len(data) - at:
            return _as_array(found), used, 0
        found.append((begin, at, at + length))
        used = at + length


@njit(cache=True, nogil=True)
def _as_array(found):
    places = np.empty((len(found), 3), np.int64)
    for i, (begin, block, end) in enumerate(found):
        places[i, 0], places[i, 1], places[i, 2] = begin, block, end
    return places


@njit(cache=True, nogil=True)
def _number(data, begin, end):
    """0 이상의 정수. 아니면 -1."""
    begin, end = cpu.stripped(data, begin, end)
    if not 0 < end - begin <= 18:
        return np.int64(-1)
    value = np.int64(0)
    for at in range(begin, end):
        if not 48 <= data[at] <= 57:
            return np.int64(-1)
        value = value * 10 + (data[at] - 48)
    return value
