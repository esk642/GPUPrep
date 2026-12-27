"""cpu.py와 같은 계산. 규칙을 바꿀 때는 함께 고친다."""

import cupy as cp
import numpy as np
import pyarrow as pa

from gpuprep.formats.warc import cpu
from gpuprep.formats.warc.cpu import PARTS
from gpuprep.gpu.columns import Text, number_column, pack_masks, text_columns
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.reading import READING
from gpuprep.gpu.table import GpuTable

NUMBERS = {
    "PARTS": len(PARTS),
    "URL": cpu.URL,
    "DATE": cpu.DATE,
    "CONTENT_TYPE": cpu.CONTENT_TYPE,
    "HTTP_TYPE": cpu.HTTP_TYPE,
    "HEADERS": cpu.HEADERS,
    "HTTP_HEADERS": cpu.HTTP_HEADERS,
    "BODY": cpu.BODY,
    "FIRST_YEAR": cpu.FIRST_YEAR,
    "LAST_YEAR": cpu.LAST_YEAR,
}
KERNELS = Kernels(
    READING
    + f"enum {{ {', '.join(f'{name} = {value}' for name, value in NUMBERS.items())} }};\n"
    + r"""
struct Names { const u8 *letters; const i64 *ends; const u8 *http; i64 http_size; };

__device__ i64 next_line(const u8 *data, i64 at, i64 stop, i64 *end) {
    *end = at;
    while (*end < stop && data[*end] != 10) ++*end;
    const i64 next = *end + 1;
    if (*end > at && data[*end - 1] == 13) --*end;
    return next;
}
__device__ bool is_named(const u8 *data, i64 at, const u8 *name, i64 size) {
    for (i64 i = 0; i < size; ++i) {
        const u8 letter = data[at + i];
        if (letter != name[i] && !(letter >= 65 && letter <= 90 && letter + 32 == name[i]))
            return false;
    }
    return true;
}
// 빈 줄까지 읽으며 first번째부터의 이름들을 찾는다. 빈 줄의 다음 위치. 빈 줄이 없으면 -1.
__device__ i64 read_headers(
    const u8 *data, i64 at, i64 stop, const Names &names, int first, int last,
    i64 *start, i64 *size)
{
    int before = -1;
    while (at < stop) {
        const i64 line = at;
        i64 end;
        at = next_line(data, at, stop, &end);
        if (line == end) return at < stop ? at : stop;
        if (data[line] == 32 || data[line] == 9) {
            if (before >= 0) size[before] = -1;
            continue;
        }
        before = -1;
        for (int i = first; i < last; ++i) {
            const i64 length = names.ends[i + 1] - names.ends[i];
            if (end - line < length || !is_named(data, line, names.letters + names.ends[i], length))
                continue;
            if (start[i] < 0) {
                i64 begin = line + length;
                while (begin < end && (data[begin] == 32 || data[begin] == 9)) ++begin;
                while (begin < end && (data[end - 1] == 32 || data[end - 1] == 9)) --end;
                start[i] = begin;
                size[i] = end - begin;
                before = i;
            }
            break;
        }
    }
    return -1;
}
__device__ i64 digits(const u8 *data, i64 at, i64 count) {
    i64 value = 0;
    for (i64 i = 0; i < count; ++i) {
        if (!digit(data[at + i])) return -1;
        value = value * 10 + (data[at + i] - 48);
    }
    return value;
}
__device__ bool read_status(const u8 *data, i64 line, i64 stop, i64 *out) {
    i64 end;
    next_line(data, line, stop, &end);
    if (end - line < 5 || data[line] != 72 || data[line + 4] != 47) return false;
    while (line < end && data[line] != 32) ++line;
    while (line < end && data[line] == 32) ++line;
    if (end - line < 3 || (end - line > 3 && data[line + 3] != 32)) return false;
    *out = digits(data, line, 3);
    return *out >= 0;
}
__device__ bool read_date(const u8 *s, i64 size, i64 *out) {
    if (size < 20 || size > 30 || s[size - 1] != 90) return false;
    if (s[4] != 45 || s[7] != 45 || s[10] != 84 || s[13] != 58 || s[16] != 58) return false;
    const i64 year = digits(s, 0, 4), month = digits(s, 5, 2), day = digits(s, 8, 2);
    const i64 hour = digits(s, 11, 2), minute = digits(s, 14, 2), second = digits(s, 17, 2);
    if (year < FIRST_YEAR || year > LAST_YEAR || month < 1 || month > 12) return false;
    const bool leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    const i64 longest = month == 2 ? 28 + leap : 30 + (month + month / 8) % 2;
    if (day < 1 || day > longest || hour < 0 || hour > 23) return false;
    if (minute < 0 || minute > 59 || second < 0 || second > 59) return false;
    i64 fraction = 0;
    if (size > 20) {
        const i64 written = size - 21;
        if (s[19] != 46 || !written) return false;
        fraction = digits(s, 20, written);
        if (fraction < 0) return false;
        for (i64 i = written; i < 9; ++i) fraction *= 10;
    }
    const i64 years = year - (month <= 2);
    i64 days = 365 * years + years / 4 - years / 100 + years / 400;
    days += (153 * ((month + 9) % 12) + 2) / 5 + day - 1 - 719468;
    *out = (((days * 24 + hour) * 60 + minute) * 60 + second) * 1000000000 + fraction;
    return true;
}
extern "C" __global__ void decode(
    const u8 *data, const i64 *places, i64 rows,
    const u8 *letters, const i64 *ends, const u8 *http, i64 http_size,
    i64 *starts, i64 *sizes, u8 *valid, i64 *date, i64 *status)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    const Names names = {letters, ends, http, http_size};
    const i64 begin = places[3 * row], block = places[3 * row + 1], stop = places[3 * row + 2];
    i64 start[PARTS], size[PARTS];
    for (int i = 0; i < PARTS; ++i) start[i] = size[i] = -1;
    read_headers(data, begin, block, names, 0, HTTP_TYPE, start, size);
    start[HEADERS] = begin;
    size[HEADERS] = block - begin;
    if (size[URL] >= 2 && data[start[URL]] == 60 && data[start[URL] + size[URL] - 1] == 62) {
        start[URL] += 1;
        size[URL] -= 2;
    }
    date[row] = status[row] = 0;
    valid[PARTS * rows + row] = read_date(data + start[DATE], size[DATE], date + row);
    valid[(PARTS + 1) * rows + row] = false;
    i64 body = block;
    if (size[CONTENT_TYPE] >= http_size && is_named(data, start[CONTENT_TYPE], http, http_size)) {
        i64 found = 0;
        const bool known = read_status(data, block, stop, &found);
        valid[(PARTS + 1) * rows + row] = known;
        status[row] = known ? found : 0;
        body = read_headers(data, block, stop, names, HTTP_TYPE, HTTP_TYPE + 1, start, size);
        if (body < 0) body = stop;
        start[HTTP_HEADERS] = block;
        size[HTTP_HEADERS] = body - block;
    }
    start[BODY] = body;
    size[BODY] = stop - body;
    for (int i = 0; i < PARTS; ++i) {
        if (i <= HTTP_TYPE && size[i] > 0 && !is_utf8(data + start[i], size[i])) size[i] = -1;
        const bool known = size[i] >= 0;
        valid[i * rows + row] = known;
        starts[i * rows + row] = known ? start[i] : 0;
        sizes[i * rows + row] = known ? size[i] : 0;
    }
}
"""
)


class Decoder:
    def __init__(self, schema):
        self._schema = schema
        self._names = [cp.asarray(np.array(names)) for names in (cpu.LETTERS, cpu.LETTER_ENDS)]
        self._http = cp.asarray(np.array(cpu.HTTP))

    def decode(self, data, places):
        rows = len(places)
        if not rows:
            return GpuTable.from_arrow(pa.RecordBatch.from_pylist([], schema=self._schema))
        data = cp.asarray(data)
        start, size = cp.empty((2, len(PARTS), rows), cp.int64)
        numbers = cp.empty((2, rows), cp.int64)
        valids = cp.empty((len(PARTS) + 2, rows), cp.uint8)
        launch(
            KERNELS["decode"],
            rows,
            *(data, cp.asarray(places), cp.int64(rows)),
            *(*self._names, self._http, cp.int64(len(self._http))),
            *(start, size, valids, numbers[0], numbers[1]),
        )
        masks, nulls, _ = pack_masks(valids)
        columns, texts = {}, {}
        for field in self._schema:
            if field.name in PARTS and field.name != "date":
                i = PARTS.index(field.name)
                texts[field.name] = Text(data, start[i], size[i], field.type, masks[i], nulls[i])
            else:
                i = 0 if field.name == "date" else 1
                missing = masks[len(PARTS) + i], nulls[len(PARTS) + i]
                columns[field.name] = number_column(numbers[i], field.type, *missing)
        columns |= zip(texts, text_columns(list(texts.values())), strict=True)
        return GpuTable({name: columns[name] for name in self._schema.names})
