"""WARC의 해석. gpu.py와 같은 계산이고, 규칙을 바꿀 때는 함께 고친다."""

import numpy as np
import pyarrow as pa
from numba import njit

from gpuprep.text import gathered, is_utf8
from gpuprep.threads import over_rows

SCHEMA = pa.schema(
    [
        ("type", pa.string()),  # response, request, metadata, warcinfo 등
        ("url", pa.string()),
        ("date", pa.timestamp("ns", "UTC")),
        ("record_id", pa.string()),
        ("content_type", pa.string()),  # 기록의 종류. 웹페이지의 종류는 http_content_type이다.
        ("ip_address", pa.string()),
        ("payload_type", pa.string()),  # 저장한 프로그램이 내용을 보고 정한 종류
        ("headers", pa.binary()),  # 기록의 헤더 전부
        ("http_status", pa.int64()),
        ("http_content_type", pa.string()),
        ("http_headers", pa.binary()),
        ("body", pa.binary()),  # HTTP면 본문, 아니면 내용 전부
    ]
)
# 열마다 찾는 헤더의 이름. 소문자로 견준다. 앞의 것은 기록의 헤더, 마지막은 HTTP의 헤더에 있다.
NAMES = {
    "type": b"warc-type:",
    "url": b"warc-target-uri:",
    "date": b"warc-date:",
    "record_id": b"warc-record-id:",
    "content_type": b"content-type:",
    "ip_address": b"warc-ip-address:",
    "payload_type": b"warc-identified-payload-type:",
    "http_content_type": b"content-type:",
}
# 자리를 적는 표의 줄. 이름으로 찾는 것 다음에 나머지가 온다.
PARTS = [*NAMES, "headers", "http_headers", "body"]
URL, DATE, CONTENT_TYPE = (PARTS.index(name) for name in ("url", "date", "content_type"))
HTTP_TYPE, HEADERS, HTTP_HEADERS, BODY = range(len(NAMES) - 1, len(PARTS))

LETTERS = np.frombuffer(b"".join(NAMES.values()), np.uint8)
LETTER_ENDS = np.cumsum([0, *map(len, NAMES.values())])
LENGTH_NAME = np.frombuffer(b"content-length:", np.uint8)
HTTP = np.frombuffer(b"application/http", np.uint8)

NO_TIME = -(2**63)
NO_STATUS = -1
# 나노초로 담을 수 있는 해.
FIRST_YEAR, LAST_YEAR = 1678, 2261


class Decoder:
    def __init__(self, schema):
        self._schema = schema

    def decode(self, data, places):
        rows = len(places)
        start, size = np.empty((2, len(PARTS), rows), np.int64)
        date, status = np.empty((2, rows), np.int64)

        def work(first, last):
            _decode(
                *(data, places[first:last], LETTERS, LETTER_ENDS, HTTP),
                *(start[:, first:last], size[:, first:last], date[first:last], status[first:last]),
            )

        over_rows(work, rows, 1024 * rows)
        columns = []
        for name, kind in zip(self._schema.names, self._schema.types, strict=True):
            if name == "date":
                columns.append(pa.array(date, mask=date == NO_TIME).cast(kind))
            elif name == "http_status":
                columns.append(pa.array(status, mask=status == NO_STATUS))
            else:
                i = PARTS.index(name)
                known = size[i] >= 0
                columns.append(gathered(data, start[i], np.maximum(size[i], 0), known, kind))
        return pa.record_batch(columns, schema=self._schema)


@njit(inline="always")
def next_line(data, at, stop):
    """(줄의 시작, 줄바꿈 앞의 끝, 다음 줄). 줄바꿈이 없으면 다음 줄은 stop보다 크다."""
    end = at
    while end < stop and data[end] != 10:
        end += 1
    return at, end - 1 if end > at and data[end - 1] == 13 else end, end + 1


@njit(inline="always")
def is_named(data, at, name):
    """at부터 name과 같은지. 대문자는 소문자로 본다. 남은 길이는 부르는 쪽이 확인한다."""
    for i in range(len(name)):
        letter = data[at + i]
        if letter != name[i] and not (65 <= letter <= 90 and letter + 32 == name[i]):
            return False
    return True


@njit(inline="always")
def stripped(data, begin, end):
    while begin < end and (data[begin] == 32 or data[begin] == 9):
        begin += 1
    while begin < end and (data[end - 1] == 32 or data[end - 1] == 9):
        end -= 1
    return begin, end


@njit(cache=True, nogil=True)
def _read_headers(data, at, stop, letters, letter_ends, first, last, start, size, row):
    """빈 줄까지 읽으며 first번째부터의 이름들을 찾는다. 빈 줄의 다음 위치. 빈 줄이 없으면 -1."""
    before = -1
    while at < stop:
        line, end, at = next_line(data, at, stop)
        if line == end:
            return min(at, stop)
        if data[line] == 32 or data[line] == 9:
            # 앞줄에서 이어지는 값이다. 잘린 값을 주지 않고 빈 값으로 둔다.
            if before >= 0:
                size[before, row] = -1
            continue
        before = -1
        for i in range(first, last):
            name = letters[letter_ends[i] : letter_ends[i + 1]]
            if end - line >= len(name) and is_named(data, line, name):
                if start[i, row] < 0:  # 같은 이름이 또 나오면 처음 것을 쓴다.
                    begin, end = stripped(data, line + len(name), end)
                    start[i, row], size[i, row] = begin, end - begin
                    before = i
                break
    return -1


@njit(cache=True, nogil=True)
def _decode(data, places, letters, letter_ends, http, start, size, date, status):
    for row in range(len(places)):
        begin, block, stop = places[row]
        for i in range(len(start)):
            start[i, row] = size[i, row] = -1
        _read_headers(data, begin, block, letters, letter_ends, 0, HTTP_TYPE, start, size, row)
        start[HEADERS, row], size[HEADERS, row] = begin, block - begin
        if size[URL, row] >= 2:
            # 옛 프로그램은 주소를 < >로 감쌌다.
            at, end = start[URL, row], start[URL, row] + size[URL, row]
            if data[at] == 60 and data[end - 1] == 62:
                start[URL, row] += 1
                size[URL, row] -= 2
        date[row] = _read_date(data, start[DATE, row], size[DATE, row])
        status[row] = NO_STATUS
        body = block
        at = start[CONTENT_TYPE, row]
        if size[CONTENT_TYPE, row] >= len(http) and is_named(data, at, http):
            status[row] = _read_status(data, block, stop)
            body = _read_headers(
                *(data, block, stop, letters, letter_ends, HTTP_TYPE, HTTP_TYPE + 1),
                *(start, size, row),
            )
            body = stop if body < 0 else body
            start[HTTP_HEADERS, row], size[HTTP_HEADERS, row] = block, body - block
        start[BODY, row], size[BODY, row] = body, stop - body
        for i in range(HTTP_TYPE + 1):
            if size[i, row] > 0:
                at = start[i, row]
                if not is_utf8(data, at, at + size[i, row]):
                    size[i, row] = -1


@njit(cache=True, nogil=True)
def _read_status(data, at, stop):
    """`HTTP/1.1 200 OK`의 200. 그런 모양이 아니면 NO_STATUS."""
    line, end, _ = next_line(data, at, stop)
    if end - line < 5 or not (data[line] == 72 and data[line + 4] == 47):  # H, /
        return NO_STATUS
    while line < end and data[line] != 32:
        line += 1
    while line < end and data[line] == 32:
        line += 1
    if end - line < 3 or end - line > 3 and data[line + 3] != 32:
        return NO_STATUS
    value = 0
    for i in range(3):
        if not 48 <= data[line + i] <= 57:
            return NO_STATUS
        value = value * 10 + (data[line + i] - 48)
    return value


@njit(cache=True, nogil=True)
def _digits(data, at, count):
    value = np.int64(0)
    for i in range(count):
        if not 48 <= data[at + i] <= 57:
            return np.int64(-1)
        value = value * 10 + (data[at + i] - 48)
    return value


@njit(cache=True, nogil=True)
def _read_date(data, at, size):
    """`2024-02-20T21:10:55.123Z`를 나노초로. 초까지 적히지 않은 것과 잘못된 것은 NO_TIME이다."""
    if size < 20 or size > 30 or data[at + size - 1] != 90:
        return NO_TIME
    if data[at + 4] != 45 or data[at + 7] != 45 or data[at + 10] != 84:
        return NO_TIME
    if data[at + 13] != 58 or data[at + 16] != 58:
        return NO_TIME
    year, month, day = _digits(data, at, 4), _digits(data, at + 5, 2), _digits(data, at + 8, 2)
    hour, minute = _digits(data, at + 11, 2), _digits(data, at + 14, 2)
    second = _digits(data, at + 17, 2)
    if not (FIRST_YEAR <= year <= LAST_YEAR and 1 <= month <= 12):
        return NO_TIME
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    longest = 28 + leap if month == 2 else 30 + (month + month // 8) % 2
    if not (1 <= day <= longest and 0 <= hour < 24 and 0 <= minute < 60 and 0 <= second < 60):
        return NO_TIME
    fraction = np.int64(0)
    if size > 20:
        written = size - 21
        fraction = _digits(data, at + 20, written) if data[at + 19] == 46 and written else -1
        if fraction < 0:
            return NO_TIME
        for _ in range(9 - written):
            fraction *= 10
    # 3월을 한 해의 첫 달로 보면 윤일이 맨 끝에 온다.
    years = year - (month <= 2)
    days = 365 * years + years // 4 - years // 100 + years // 400
    days += (153 * ((month + 9) % 12) + 2) // 5 + day - 1 - 719468
    return (
        ((days * 24 + hour) * 60 + minute) * 60 * 1_000_000_000 + second * 1_000_000_000 + fraction
    )
