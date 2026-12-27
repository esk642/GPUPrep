"""gpuprep/json_text.py와 같은 계산. 규칙을 바꿀 때는 함께 고친다."""

import cupy as cp
import numpy as np
import pyarrow as pa

from gpuprep import json_text
from gpuprep.gpu.columns import pack_masks, running_total
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.reading import READING
from gpuprep.gpu.table import GpuColumn
from gpuprep.json_text import ESCAPED, FALSE, INTEGER, MISSING, NESTED, PLAIN, REAL, TRUE

UNSURE, HAS_ESCAPES = 1, 2

# JSON의 문법. JSONL을 읽는 코드도 앞에 붙여 쓴다. 줄바꿈도 빈칸으로 보는데, JSONL은 이미 줄마다
# 나눈 뒤라서 상관이 없다.
GRAMMAR = (
    READING + f"enum {{ MISSING = {MISSING}, INTEGER = {INTEGER}, REAL = {REAL}, TRUE = {TRUE}, "
    f"FALSE = {FALSE}, PLAIN = {PLAIN}, ESCAPED = {ESCAPED}, NESTED = {NESTED} }};\n"
    f"enum {{ UNSURE = {UNSURE}, HAS_ESCAPES = {HAS_ESCAPES} }};\n"
    + r"""
__device__ i64 skip_space(const u8 *s, i64 at, i64 end) {
    while (at < end && (s[at] == ' ' || s[at] == '\t' || s[at] == '\r' || s[at] == '\n')) ++at;
    return at;
}
__device__ int hex(u8 c) {
    if (digit(c)) return c - '0';
    c |= 32;
    return c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
}
__device__ int simple_escape(u8 c) {
    switch (c) {
        case '"': case '\\': case '/': return c;
        case 'n': return '\n';
        case 't': return '\t';
        case 'r': return '\r';
        case 'b': return '\b';
        case 'f': return '\f';
    }
    return -1;
}
__device__ i64 string_end(const u8 *s, i64 at, i64 end, bool *escaped) {
    if (at >= end || s[at] != '"') return -1;
    *escaped = false;
    for (++at; at < end;) {
        u8 c = s[at];
        if (c == '"') return at + 1;
        if (c < 32) return -1;
        ++at;
        if (c != '\\') continue;
        *escaped = true;
        if (at >= end) return -1;
        c = s[at++];
        if (c == 'u') {
            if (at + 4 > end) return -1;
            for (int i = 0; i < 4; ++i) if (hex(s[at + i]) < 0) return -1;
            at += 4;
        } else if (simple_escape(c) < 0) return -1;
    }
    return -1;
}
__device__ i64 digits_end(const u8 *s, i64 at, i64 end) {
    while (at < end && digit(s[at])) ++at;
    return at;
}
__device__ i64 scalar_end(const u8 *s, i64 at, i64 end, int *kind) {
    if (at >= end) return -1;
    if (s[at] == '"') {
        bool escaped;
        at = string_end(s, at, end, &escaped);
        *kind = escaped ? ESCAPED : PLAIN;
        return at;
    }
    const i64 left = end - at;
    if (left >= 4 && same(s + at, 4, "true")) { *kind = TRUE; return at + 4; }
    if (left >= 5 && same(s + at, 5, "false")) { *kind = FALSE; return at + 5; }
    if (left >= 4 && same(s + at, 4, "null")) { *kind = MISSING; return at + 4; }
    // NaN과 Infinity는 드물어서 CPU에 맡긴다.
    if (s[at] == '-') ++at;
    i64 first = at;
    at = digits_end(s, at, end);
    if (at == first || (s[first] == '0' && at > first + 1)) return -1;
    *kind = INTEGER;
    if (at < end && s[at] == '.') {
        first = at + 1;
        at = digits_end(s, first, end);
        *kind = REAL;
        if (at == first) return -1;
    }
    if (at < end && (s[at] | 32) == 'e') {
        ++at;
        if (at < end && (s[at] == '+' || s[at] == '-')) ++at;
        first = at;
        at = digits_end(s, first, end);
        *kind = REAL;
        if (at == first) return -1;
    }
    return at;
}
__device__ i64 value_end(const u8 *s, i64 at, i64 end, int *kind) {
    if (at < end && s[at] != '{' && s[at] != '[') return scalar_end(s, at, end, kind);
    // 열려 있는 것마다 객체인지를 비트 하나로 적는다. 64겹보다 깊으면 CPU에 맡긴다.
    u64 inside = 0;
    int depth = 0;
    for (;;) {
        at = skip_space(s, at, end);
        if (at >= end) return -1;
        bool opened = s[at] == '{' || s[at] == '[';
        if (opened) {
            if (depth == 64) return -1;
            inside = inside << 1 | (s[at] == '{');
            ++depth;
            at = skip_space(s, at + 1, end);
        } else {
            int ignored;
            at = scalar_end(s, at, end, &ignored);
            if (at < 0) return -1;
        }
        for (;;) {
            at = skip_space(s, at, end);
            if (at >= end) return -1;
            if (s[at] == (inside & 1 ? '}' : ']')) {
                ++at;
                --depth;
                inside >>= 1;
                opened = false;
                if (!depth) { *kind = NESTED; return at; }
                continue;
            }
            if (!opened) {
                if (s[at] != ',') return -1;
                at = skip_space(s, at + 1, end);
            }
            if (inside & 1) {
                bool ignored;
                at = string_end(s, at, end, &ignored);
                if (at < 0) return -1;
                at = skip_space(s, at, end);
                if (at >= end || s[at] != ':') return -1;
                ++at;
            }
            break;
        }
    }
}

// ---------------------------------------------------------------- \n, \u 풀기
__device__ int unit(const u8 *s) {
    return hex(s[0]) << 12 | hex(s[1]) << 8 | hex(s[2]) << 4 | hex(s[3]);
}
__device__ int decode(const u8 *s, i64 *position, i64 end, u8 *out) {
    i64 at = *position;
    if (s[at] != '\\') { out[0] = s[at]; *position = at + 1; return 1; }
    if (s[at + 1] != 'u') { out[0] = simple_escape(s[at + 1]); *position = at + 2; return 1; }
    int letter = unit(s + at + 2);
    at += 6;
    if (letter >= 0xD800 && letter < 0xE000) {
        const bool paired = letter < 0xDC00 && at + 6 <= end && s[at] == '\\' && s[at + 1] == 'u';
        const int low = paired ? unit(s + at + 2) : 0;
        if (low >= 0xDC00 && low < 0xE000) {
            letter = 0x10000 + ((letter - 0xD800) << 10) + (low - 0xDC00);
            at += 6;
        } else letter = 0xFFFD;
    }
    *position = at;
    const int count = letter < 0x80 ? 1 : letter < 0x800 ? 2 : letter < 0x10000 ? 3 : 4;
    for (int i = count - 1; i > 0; --i) { out[i] = 0x80 | (letter & 0x3F); letter >>= 6; }
    out[0] = count == 1 ? letter : (0xF00 >> count & 0xFF) | letter;
    return count;
}
__device__ bool same_name(
    const u8 *s, i64 at, i64 end, bool escaped, const u8 *name, i64 size)
{
    if (!escaped) {
        if (end - at != size) return false;
        for (i64 i = 0; i < size; ++i) if (s[at + i] != name[i]) return false;
        return true;
    }
    i64 seen = 0;
    while (at < end) {
        u8 letter[4];
        const int count = decode(s, &at, end, letter);
        if (seen + count > size) return false;
        for (int i = 0; i < count; ++i) if (letter[i] != name[seen + i]) return false;
        seen += count;
    }
    return seen == size;
}

"""
)

KERNELS = Kernels(
    GRAMMAR
    + r"""
// out이 없으면 크기만 잰다.
extern "C" __global__ void decode_texts(
    const u8 *data, const void *start, const void *size, int wide,
    const u8 *kinds, i64 rows, i64 *sizes, const i64 *ends, u8 *out)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    i64 at = wide ? ((const i64 *)start)[row] : ((const u32 *)start)[row], total = 0;
    const i64 bytes = wide ? ((const i64 *)size)[row] : ((const u32 *)size)[row], end = at + bytes;
    u8 *to = out ? out + (row ? ends[row - 1] : 0) : 0;
    if (kinds[row] != ESCAPED) {
        if (out) for (; at < end; ++at) *to++ = data[at];
        else sizes[row] = bytes;
        return;
    }
    while (at < end) {
        u8 letter[4];
        const int count = decode(data, &at, end, letter);
        if (out) for (int i = 0; i < count; ++i) *to++ = letter[i];
        total += count;
    }
    if (!out) sizes[row] = total;
}

// 목록에 든 항목의 수. 문법은 이미 확인한 값이다.
extern "C" __global__ void count_items(
    const u8 *s, const u32 *start, const u32 *size, const u8 *kinds, i64 rows,
    i64 *counts, int *notes)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    counts[row] = 0;
    if (kinds[row] == MISSING) return;
    i64 at = start[row];
    const i64 end = at + size[row];
    if (kinds[row] != NESTED || s[at] != '[') { atomicOr(notes, UNSURE); return; }
    at = skip_space(s, at + 1, end);
    while (at < end && s[at] != ']') {
        int kind = MISSING;
        at = value_end(s, at, end, &kind);
        if (at < 0) { atomicOr(notes, UNSURE); return; }
        at = skip_space(s, at, end);
        if (s[at] == ',') at = skip_space(s, at + 1, end);
        ++counts[row];
    }
}
extern "C" __global__ void find_items(
    const u8 *s, const u32 *start, const u32 *size, i64 rows, const i64 *totals,
    u32 *starts, u32 *sizes, u8 *kinds, int *ends, int *notes)
{
    const i64 row = THREAD;
    if (row > rows) return;
    i64 item = row ? totals[row - 1] : 0;
    ends[row] = (int)item;
    if (row == rows || item == totals[row]) return;
    i64 at = (i64)start[row] + 1;
    const i64 end = (i64)start[row] + size[row];
    int note = 0;
    for (; item < totals[row]; ++item) {
        at = skip_space(s, at, end);
        int kind = MISSING;
        const i64 after = value_end(s, at, end, &kind);
        const bool quoted = kind == PLAIN || kind == ESCAPED;
        kinds[item] = kind;
        starts[item] = kind == MISSING ? 0 : at + quoted;
        sizes[item] = kind == MISSING ? 0 : after - at - 2 * quoted;
        if (kind == ESCAPED) note = HAS_ESCAPES;
        at = skip_space(s, after, end) + 1;
    }
    if (note) atomicOr(notes, note);
}

// 행마다 key의 값의 자리. 하나라도 이상하면 CPU가 다시 읽는다.
extern "C" __global__ void find_key(
    const u8 *s, const void *ends, int wide, const u8 *valid, i64 rows, const u8 *key, i64 length,
    i64 *starts, i64 *sizes, u8 *kinds, int *notes)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    starts[row] = sizes[row] = 0;
    kinds[row] = MISSING;
    if (!valid[row]) return;
    i64 at = wide ? ((const i64 *)ends)[row] : ((const int *)ends)[row];
    const i64 end = wide ? ((const i64 *)ends)[row + 1] : ((const int *)ends)[row + 1];
    at = skip_space(s, at, end);
    if (at >= end || s[at] != '{') return;
    at = skip_space(s, at + 1, end);
    bool closed = at < end && s[at] == '}', escaped;
    at += closed;
    while (!closed) {
        const i64 name = at;
        at = string_end(s, at, end, &escaped);
        if (at < 0) goto unsure;
        const bool wanted = same_name(s, name + 1, at - 1, escaped, key, length);
        at = skip_space(s, at, end);
        if (at >= end || s[at] != ':') goto unsure;
        at = skip_space(s, at + 1, end);
        int kind = MISSING;
        const i64 after = value_end(s, at, end, &kind);
        if (after < 0) goto unsure;
        if (wanted) {
            const bool quoted = kind == PLAIN || kind == ESCAPED;
            kinds[row] = kind;
            starts[row] = kind == MISSING ? 0 : at + quoted;
            sizes[row] = kind == MISSING ? 0 : after - at - 2 * quoted;
        }
        at = skip_space(s, after, end);
        if (at >= end || (s[at] != ',' && s[at] != '}')) goto unsure;
        closed = s[at++] == '}';
        if (!closed) at = skip_space(s, at, end);
    }
    if (skip_space(s, at, end) >= end) return;
unsure:
    atomicOr(notes, UNSURE);
}
"""
)


def field(column, key):
    """글로 적힌 객체에서 key의 값."""
    rows = column.data.size()
    if not rows:
        return column
    content, ends = column.bytes()
    word = key.encode()
    start, size = cp.empty((2, rows), cp.int64)
    kinds = cp.empty((1, rows), cp.uint8)
    notes = cp.zeros(2, cp.int32)
    launch(
        KERNELS["find_key"],
        rows,
        *(content, ends, cp.int32(ends.dtype == cp.int64), column.valid(), cp.int64(rows)),
        *(cp.asarray(np.frombuffer(word or b"\0", np.uint8)), cp.int64(len(word))),
        *(start, size, kinds, notes[1:]),
    )
    [mask], [nulls], [unsure] = pack_masks(kinds, notes)
    if unsure:
        return GpuColumn.from_arrow(json_text.field(column.to_arrow(), key))
    return decoded(content, start, size, kinds[0], mask, nulls)


def split_lists(text, start, size, kinds):
    """모든 항목의 (자리, 크기, 종류, 행마다의 경계, 풀 글자가 있는지).

    목록이 아닌 것이 있으면 None이다.
    """
    rows = len(start)
    notes = cp.zeros(1, cp.int32)
    counts = cp.empty(rows, cp.int64)
    shape = text, start, size
    launch(KERNELS["count_items"], rows, *shape, kinds, cp.int64(rows), counts, notes)
    totals = running_total(counts)
    if int(notes[0]):
        return None
    total = int(totals[-1])
    starts, sizes = cp.empty((2, 1, total), cp.uint32)
    found, ends = cp.empty((1, total), cp.uint8), cp.empty(rows + 1, cp.int32)
    launch(
        KERNELS["find_items"],
        rows + 1,
        *(*shape, cp.int64(rows), totals, starts, sizes, found, ends, notes),
    )
    return starts, sizes, found, ends, bool(int(notes[0]))


def decoded(text, start, size, kinds, mask, nulls):
    """\\n, \\u로 적힌 글자를 푼 글자 열."""
    rows = len(start)
    where = text, start, size, cp.int32(start.dtype == cp.int64), kinds, cp.int64(rows)
    none = np.uint64(0)
    sizes = cp.empty(rows, cp.int64)
    launch(KERNELS["decode_texts"], rows, *where, sizes, none, none)
    ends = running_total(sizes)
    total = int(ends[-1])
    content = cp.empty(max(total, 1), cp.uint8)
    launch(KERNELS["decode_texts"], rows, *where, none, ends, content)
    new_ends = cp.zeros(rows + 1, cp.int32 if total < 2**31 else cp.int64)
    new_ends[1:] = ends
    return GpuColumn.from_bytes(content, new_ends, pa.string(), mask, nulls)
