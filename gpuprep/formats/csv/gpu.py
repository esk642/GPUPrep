"""CSV를 GPU에서 읽는다. 결과는 CPU(Arrow)와 완전히 같아야 한다.

libcudf에도 CSV 읽기가 있지만 쓰지 않는다. 소수의 끝자리가 정확하지 않고, 칸의 수가 맞지 않는
파일을 오류 없이 넘기기 때문이다.

확실히 읽을 수 있는 모양만 여기서 읽는다. 그렇지 않은 값이 하나라도 있으면 그 덩어리는
CPU로 읽는다. 드문 표기법과 오류까지 두 번 만들지 않으면서 결과가 갈릴 일이 없다.
"""

import cupy as cp
import pyarrow as pa
import pylibcudf as plc

from gpuprep.gpu.columns import Text, number_column, pack_masks, running_total, text_columns
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.reading import READING, LineDecoder, value_places
from gpuprep.gpu.table import GpuColumn, GpuTable

KERNELS = Kernels(
    READING
    + r"""

// ---------------------------------------------------------------- 줄 찾기
// 앞쪽 따옴표의 수가 짝수인 줄바꿈이 줄의 끝이다. 구간마다 따옴표를 센 뒤에야 짝수인지 알 수
// 있으므로, 두 경우의 줄 수를 모두 세어 두었다가 고른다.
__device__ bool breaks(const u8 *data, i64 size, i64 at) {
    return data[at] == '\n' || (data[at] == '\r' && (at + 1 == size || data[at + 1] != '\n'));
}
extern "C" __global__ void count_lines(
    const u8 *data, i64 size, i64 span, i64 spans, i64 *quotes, i64 *lines)
{
    const i64 me = THREAD;
    if (me >= spans) return;
    i64 found[2] = {0, 0}, seen = 0;
    for (i64 at = me * span; at < size && at < (me + 1) * span; ++at) {
        if (data[at] == '"') ++seen;
        else if (breaks(data, size, at)) ++found[seen & 1];
    }
    quotes[me] = seen;
    lines[2 * me] = found[0];
    lines[2 * me + 1] = found[1];
}
// quoted_before는 이 구간까지 포함해 센 따옴표의 수.
extern "C" __global__ void choose_lines(
    const i64 *quotes, const i64 *quoted_before, const i64 *lines, i64 spans,
    u8 *inside, i64 *found)
{
    const i64 me = THREAD;
    if (me >= spans) return;
    inside[me] = (quoted_before[me] - quotes[me]) & 1;
    found[me] = lines[2 * me + inside[me]];
}
extern "C" __global__ void find_lines(
    const u8 *data, i64 size, i64 span, i64 spans, const u8 *inside, const i64 *offset, i64 *ends)
{
    const i64 me = THREAD;
    if (me >= spans) return;
    i64 next = me ? offset[me - 1] : 0;
    int quoted = inside[me];
    for (i64 at = me * span; at < size && at < (me + 1) * span; ++at) {
        if (data[at] == '"') quoted ^= 1;
        else if (!quoted && breaks(data, size, at)) ends[next++] = at;
    }
}

// 줄바꿈의 위치를 줄의 (시작, 끝)으로 바꾼다. \r\n으로 끝나면 \r도 뺀다. 마지막 줄은 줄바꿈 없이
// 끝날 수 있어서 하나 더 본다. counts에는 빈 줄의 수와, 그 마지막 줄이 있는지를 남긴다.
extern "C" __global__ void trim_lines(
    const u8 *data, i64 size, const i64 *breaks, i64 lines,
    i64 *begins, i64 *ends, u8 *filled, int *counts)
{
    const i64 me = THREAD;
    if (me > lines) return;
    const i64 begin = me ? breaks[me - 1] + 1 : 0;
    i64 end = me < lines ? breaks[me] : size;
    if (me == lines && begin < size) counts[1] = 1;
    if (end > begin && end < size && data[end - 1] == '\r' && data[end] == '\n') --end;
    begins[me] = begin;
    ends[me] = end;
    filled[me] = end > begin;
    if (me < lines && end <= begin) atomicAdd(counts, 1);
}

// ---------------------------------------------------------------- 칸 나누기
enum { UNSURE = 1, ESCAPED = 2 };
#define ESCAPE_BIT 0x80000000u

// slot은 파일의 열 번호 → 요청한 열의 번호(없으면 -1). size의 맨 위 비트는 ""가 있다는 표시다.
extern "C" __global__ void split_fields(
    const u8 *data, const i64 *begins, const i64 *ends, i64 rows, u8 separator,
    int columns, const int *slot, const u8 *is_text, u32 *start, u32 *size, int *notes)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    i64 at = begins[row];
    const i64 end = ends[row];
    int column = 0, note = 0;
    for (;;) {
        i64 from = at, to;
        bool escaped = false, high = false;
        if (at < end && data[at] == '"') {
            from = ++at;
            for (;; ++at) {
                if (at >= end) { note |= UNSURE; break; }
                if (data[at] == '"') {
                    if (at + 1 >= end || data[at + 1] != '"') break;
                    escaped = true;
                    ++at;
                }
                high |= data[at] >= 0x80;
            }
            to = at++;
            if (at < end && data[at] != separator) note |= UNSURE;
        } else {
            for (; at < end && data[at] != separator; ++at) {
                if (data[at] == '"') note |= UNSURE;
                high |= data[at] >= 0x80;
            }
            to = at;
        }
        const int mine = column < columns ? slot[column] : -1;
        if (mine >= 0) {
            start[mine * rows + row] = (u32)from;
            size[mine * rows + row] = (u32)(to - from) | (escaped ? ESCAPE_BIT : 0);
            if (escaped) note |= ESCAPED;
            if (high && is_text[mine] && !is_utf8(data + from, to - from)) note |= UNSURE;
        }
        ++column;
        if (at >= end || (note & UNSURE)) break;
        ++at;
    }
    if (column != columns) note |= UNSURE;
    if (note) atomicOr(notes, note);
}

// ---------------------------------------------------------------- 값 읽기
__device__ bool is_null(const u8 *s, i64 n) {
    if (!n) return true;
    if (n > 9) return false;
    return same(s, n, "NA") || same(s, n, "N/A") || same(s, n, "NULL") || same(s, n, "null")
        || same(s, n, "NaN") || same(s, n, "nan") || same(s, n, "n/a") || same(s, n, "-NaN")
        || same(s, n, "-nan") || same(s, n, "#N/A") || same(s, n, "#NA") || same(s, n, "#N/A N/A")
        || same(s, n, "1.#IND") || same(s, n, "-1.#IND") || same(s, n, "1.#QNAN")
        || same(s, n, "-1.#QNAN");
}
__device__ void trim(const u8 *&s, i64 &n) {
    while (n && (*s == ' ' || *s == '\t')) { ++s; --n; }
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t')) --n;
}
extern "C" __global__ void read_values(
    const u8 *data, const u32 *start, const u32 *size, i64 rows, const u64 *powers,
    int columns, const Values *values, u8 *valid, int *notes)
{
    const i64 me = THREAD;
    if (me >= rows * columns) return;
    const Values &column = values[me / rows];
    const i64 row = me % rows;
    const i64 kind = column.kind;
    void *out = column.out;
    start += column.field * rows;
    size += column.field * rows;
    valid += me - row;
    const u8 *s = data + start[row];
    i64 n = size[row] & ~ESCAPE_BIT;
    bool good = !(size[row] & ESCAPE_BIT);
    valid[row] = good && !is_null(s, n);
    if (good && valid[row]) {
        trim(s, n);
        if (kind == AS_INT) {
            // 정수라고 짐작한 열의 00123은 숫자로 읽으면 앞의 0이 사라진다.
            good = !(column.strict && n > 1 && s[0] == '0') && read_int(s, n, (i64 *)out + row);
        } else if (kind == AS_FLOAT) {
            double *to = (double *)out + row;
            good = read_float(s, n, powers, to) && !(column.strict && !is_exact(*to));
        } else {
            const bool yes = same(s, n, "true") || same(s, n, "True") || same(s, n, "TRUE")
                          || same(s, n, "1");
            const bool no = same(s, n, "false") || same(s, n, "False") || same(s, n, "FALSE")
                         || same(s, n, "0");
            good = yes || no;
            ((u8 *)out)[row] = yes;
        }
    } else {
        if (kind == AS_BOOL) ((u8 *)out)[row] = 0; else ((i64 *)out)[row] = 0;
    }
    if (!good) atomicOr(notes, UNSURE);
}

// ---------------------------------------------------------------- ""를 "로
extern "C" __global__ void unescaped_sizes(
    const u8 *data, const u32 *start, const u32 *size, i64 rows, i64 *out)
{
    if (THREAD > rows) return;
    const i64 row = THREAD - 1;
    if (row < 0) { out[0] = 0; return; }
    const u8 *s = data + start[row];
    const i64 n = size[row] & ~ESCAPE_BIT;
    i64 kept = n;
    if (size[row] & ESCAPE_BIT)
        for (i64 i = 0; i < n; ++i) if (s[i] == '"') { --kept; ++i; }
    out[row + 1] = kept;
}
extern "C" __global__ void copy_unescaped(
    const u8 *data, const u32 *start, const u32 *size, const i64 *offsets, i64 rows, u8 *out)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    const u8 *s = data + start[row];
    const i64 n = size[row] & ~ESCAPE_BIT;
    u8 *to = out + offsets[row];
    for (i64 i = 0; i < n; ++i) {
        *to++ = s[i];
        if (s[i] == '"') ++i;
    }
}
"""
)

UNSURE, ESCAPED = 1, 2
ESCAPE_BIT = 1 << 31
SPAN = 1024


class GpuDecoder(LineDecoder):
    def __init__(self, reader, schema):
        super().__init__(reader, schema)
        slots = [schema.get_field_index(name) for name in reader.names]
        self._slots = cp.array(slots, cp.int32)
        self._is_text = cp.array([kind == pa.string() for kind in schema.types], cp.uint8)
        strict = reader.guessed_integers(schema) | reader.whole
        self._strict = [name in strict for name in schema.names]

    def _read(self, data):
        """읽은 표. 확실하지 않은 값이 있으면 None."""
        text = cp.asarray(data)
        begins, ends = self._find_lines(text)
        rows = len(ends)
        notes = cp.zeros(1, cp.int32)
        start, size = cp.empty((2, len(self._schema), rows), cp.uint32)
        launch(
            KERNELS["split_fields"],
            rows,
            *(text, begins, ends, cp.int64(rows), cp.uint8(ord(self._reader.separator))),
            *(cp.int32(len(self._slots)), self._slots, self._is_text, start, size, notes),
        )
        del begins, ends
        found = int(notes[0])
        if found & UNSURE or not rows:
            return None

        fields, outputs, values = value_places(self._schema.types, self._strict, rows)
        columns = {}
        if fields:
            valids = cp.empty((len(fields), rows), cp.uint8)
            notes = cp.zeros(len(fields) + 1, cp.int32)
            launch(
                KERNELS["read_values"],
                rows * len(fields),
                *(text, start, size, cp.int64(rows), self._powers, cp.int32(len(fields))),
                *(values, valids, notes[len(fields) :]),
            )
            masks, nulls, [found_later] = pack_masks(valids, notes)
            if found_later & UNSURE:
                return None
            for at, i in enumerate(fields):
                kind = self._schema.field(i).type
                columns[i] = number_column(outputs[at], kind, masks[at], nulls[at])

        texts = [i for i in range(len(self._schema)) if i not in columns]
        columns |= zip(texts, self._texts(text, start, size, texts, found & ESCAPED), strict=True)
        return GpuTable({field.name: columns[i] for i, field in enumerate(self._schema)})

    def _find_lines(self, text):
        """빈 줄을 뺀 줄마다의 (시작, 끝). 줄바꿈 글자는 넣지 않는다."""
        size, spans = len(text), (len(text) + SPAN - 1) // SPAN
        quotes, lines = cp.empty(spans, cp.int64), cp.empty((spans, 2), cp.int64)
        shape = cp.int64(size), cp.int64(SPAN), cp.int64(spans)
        launch(KERNELS["count_lines"], spans, text, *shape, quotes, lines)
        inside, found = cp.empty(spans, cp.uint8), cp.empty(spans, cp.int64)
        launch(
            KERNELS["choose_lines"],
            spans,
            *(quotes, running_total(quotes), lines, cp.int64(spans), inside, found),
        )
        offset = running_total(found)
        count = int(offset[-1])
        breaks = cp.empty(max(count, 1), cp.int64)
        launch(KERNELS["find_lines"], spans, text, *shape, inside, offset, breaks)

        begins, ends = cp.empty(count + 1, cp.int64), cp.empty(count + 1, cp.int64)
        filled, counts = cp.empty(count + 1, cp.uint8), cp.zeros(2, cp.int32)
        launch(
            KERNELS["trim_lines"],
            count + 1,
            *(text, cp.int64(size), breaks, cp.int64(count), begins, ends, filled, counts),
        )
        blank, unfinished = counts.tolist()
        count += unfinished
        begins, ends = begins[:count], ends[:count]
        if blank:
            lines = [GpuColumn.from_values(x, pa.int64()).data for x in (begins, ends)]
            keep = GpuColumn.from_values(filled[:count], pa.bool_()).data
            kept = plc.stream_compaction.apply_retention_mask(plc.Table(lines), keep)
            begins, ends = (GpuColumn(x, pa.int64()).values() for x in kept.columns())
        return begins, ends

    def _texts(self, text, start, size, fields, escaped):
        if not escaped:
            return text_columns([Text(text, start[i], size[i], pa.string()) for i in fields])
        columns = []
        rows = start.shape[1]
        for i in fields:
            where = text, start[i], size[i]
            kept = cp.empty(rows + 1, cp.int64)
            launch(KERNELS["unescaped_sizes"], rows + 1, *where, cp.int64(rows), kept)
            ends = running_total(kept)
            content = cp.empty(max(int(ends[-1]), 1), cp.uint8)
            launch(KERNELS["copy_unescaped"], rows, *where, ends, cp.int64(rows), content)
            if len(content) < 2**31:
                ends = ends.astype(cp.int32)
            columns.append(GpuColumn.from_bytes(content, ends, pa.string()))
        return columns
