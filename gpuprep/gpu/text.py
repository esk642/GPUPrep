"""gpuprep/text.py와 같은 계산. 규칙을 바꿀 때는 함께 고친다."""

import cupy as cp
import numpy as np
import pyarrow as pa
import pylibcudf as plc

from gpuprep import text
from gpuprep.arrays import numpy_type
from gpuprep.dates import missing_words
from gpuprep.gpu.columns import Text, number_column, pack_masks, running_total, text_columns
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.reading import READING, powers_of_five
from gpuprep.gpu.table import GpuColumn, NotOnGpu
from gpuprep.patterns import AT_BEGIN, AT_END, BEFORE_LAST_NEWLINE
from gpuprep.text import SPACES, case_table

KERNELS = Kernels(
    f"#define AT_BEGIN {AT_BEGIN}\n#define AT_END {AT_END}\n"
    f"#define BEFORE_LAST_NEWLINE {BEFORE_LAST_NEWLINE}\n"
    + r"""
typedef unsigned char u8;
typedef unsigned short u16;
typedef long long i64;
#define THREAD ((i64)blockIdx.x * blockDim.x + threadIdx.x)

struct Texts { const u8 *content; const void *ends; const u8 *valid; i64 rows, wide; };
struct Rules {
    const u16 *kinds, *next, *before;
    const u8 *found, *starts;
    i64 last_letter, places, kind_count;
};

__device__ i64 edge(const Texts &texts, i64 row) {
    return texts.wide ? ((const i64 *)texts.ends)[row] : ((const int *)texts.ends)[row];
}
__device__ int read(const u8 *content, i64 at, i64 end, int *letter) {
    const int first = content[at];
    if (first < 0x80) { *letter = first; return 1; }
    int size = first < 0xE0 ? 2 : first < 0xF0 ? 3 : 4;
    if (size > end - at) size = end - at;
    int found = first & (0x7F >> size);
    for (int i = 1; i < size; ++i) found = found << 6 | (content[at + i] & 0x3F);
    *letter = found;
    return size;
}
__device__ int kind_of(const Rules &rules, int letter) {
    return rules.kinds[letter < rules.last_letter ? letter : rules.last_letter];
}
__device__ int place_of(const Rules &rules, const u8 *content, i64 begin, i64 at, i64 end) {
    if (rules.places == 1) return 0;
    const int place = at == begin ? AT_BEGIN : 0;
    if (at == end) return place + AT_END;
    return place + (at == end - 1 && content[at] == 10 ? BEFORE_LAST_NEWLINE : 0);
}
extern "C" __global__ void contains(const Texts *texts, const Rules *given, u8 *out) {
    const i64 row = THREAD;
    if (row >= texts->rows) return;
    out[row] = 0;
    if (!texts->valid[row]) return;
    const Rules rules = *given;
    const u8 *content = texts->content;
    const i64 begin = edge(*texts, row), end = edge(*texts, row + 1);
    i64 at = begin, state = 1;
    while (state) {
        const i64 spot = state * rules.places + place_of(rules, content, begin, at, end);
        if (rules.found[spot]) { out[row] = 1; return; }
        if (at == end) return;
        int letter;
        at += read(content, at, end, &letter);
        state = rules.next[spot * rules.kind_count + kind_of(rules, letter)];
    }
}
// after부터 처음으로 맞는 곳. 없으면 거짓이다.
__device__ bool next_match(
    const Rules &rules, const u8 *content, i64 begin, i64 after, i64 end, i64 *first, i64 *last)
{
    i64 at = after, state = 1, letter_end = -1, letter_begin = -1;
    int letter;
    while (state) {
        const i64 spot = state * rules.places + place_of(rules, content, begin, at, end);
        if (rules.found[spot]) letter_end = at;
        if (at == end) break;
        at += read(content, at, end, &letter);
        state = rules.next[spot * rules.kind_count + kind_of(rules, letter)];
    }
    if (letter_end < 0) return false;
    at = letter_end;
    state = 1;
    while (state) {
        const i64 spot = state * rules.places + place_of(rules, content, begin, at, end);
        if (rules.starts[spot]) letter_begin = at;
        if (at == after) break;
        --at;
        while (at > after && (content[at] & 0xC0) == 0x80) --at;
        read(content, at, end, &letter);
        state = rules.before[spot * rules.kind_count + kind_of(rules, letter)];
    }
    *first = letter_begin;
    *last = letter_end;
    // UTF-8이 깨진 글에서는 앞으로 읽은 것과 거꾸로 읽은 것이 어긋날 수 있다.
    return letter_begin >= 0 && letter_begin <= letter_end;
}
extern "C" __global__ void find_match(
    const Texts *texts, const Rules *given, i64 *starts, i64 *sizes, u8 *exists)
{
    const i64 row = THREAD;
    if (row >= texts->rows) return;
    starts[row] = sizes[row] = 0;
    exists[row] = false;
    if (!texts->valid[row]) return;
    const i64 begin = edge(*texts, row), end = edge(*texts, row + 1);
    i64 first, last;
    if (next_match(*given, texts->content, begin, begin, end, &first, &last)) {
        starts[row] = first;
        sizes[row] = last - first;
        exists[row] = true;
    }
}
extern "C" __global__ void copy_matches(
    const Texts *texts, const i64 *starts, const i64 *sizes, const i64 *ends, u8 *changed)
{
    const i64 row = THREAD;
    if (row >= texts->rows) return;
    const i64 target = row ? ends[row - 1] : 0;
    for (i64 i = 0; i < sizes[row]; ++i) changed[target + i] = texts->content[starts[row] + i];
}
// changed가 없으면 크기만 잰다.
extern "C" __global__ void replace(
    const Texts *texts, const Rules *given, const u8 *word, i64 word_size, i64 *sizes,
    const i64 *new_ends, u8 *changed)
{
    const i64 row = THREAD;
    if (row >= texts->rows) return;
    if (!changed) sizes[row] = 0;
    if (!texts->valid[row]) return;
    const Rules rules = *given;
    const u8 *content = texts->content;
    const i64 begin = edge(*texts, row), end = edge(*texts, row + 1);
    i64 at = begin, size = end - begin;
    u8 *to = changed ? changed + (row ? new_ends[row - 1] : 0) : 0;
    while (at < end) {
        i64 first, last;
        // 깨진 UTF-8에서 빈 일치가 나와도 제자리에 머물지 않게 한다. text.py의 _replace와 같다.
        const bool more =
            next_match(rules, content, begin, at, end, &first, &last) && first < last;
        if (!more) first = last = end;
        if (changed) {
            for (i64 i = at; i < first; ++i) *to++ = content[i];
            if (more) for (i64 i = 0; i < word_size; ++i) *to++ = word[i];
        } else if (more) {
            size += word_size - (last - first);
        }
        at = last;
    }
    if (!changed) sizes[row] = size;
}
__device__ int width(int letter) {
    return letter < 0x80 ? 1 : letter < 0x800 ? 2 : letter < 0x10000 ? 3 : 4;
}
extern "C" __global__ void change_case(
    const Texts *texts, const int *table, i64 table_size, i64 *sizes, const i64 *new_ends,
    u8 *changed)
{
    const i64 row = THREAD;
    if (row >= texts->rows) return;
    if (!changed) sizes[row] = 0;
    if (!texts->valid[row]) return;
    const i64 end = edge(*texts, row + 1);
    i64 size = 0;
    u8 *to = changed ? changed + (row ? new_ends[row - 1] : 0) : 0;
    for (i64 at = edge(*texts, row); at < end;) {
        int letter;
        at += read(texts->content, at, end, &letter);
        if (letter < table_size) letter = table[letter];
        const int bytes = width(letter);
        if (!changed) { size += bytes; continue; }
        for (int i = bytes - 1; i > 0; --i) { to[i] = 0x80 | (letter & 0x3F); letter >>= 6; }
        to[0] = bytes == 1 ? letter : (0xF00 >> bytes & 0xFF) | letter;
        to += bytes;
    }
    if (!changed) sizes[row] = size;
}
"""
)

TEXTS = np.dtype([(name, np.uint64) for name in ("content", "ends", "valid", "rows", "wide")])
RULES = np.dtype(
    [
        (name, np.uint64)
        for name in ("kinds", "next", "before", "found", "starts")
        + ("last_letter", "places", "kind_count")
    ]
)
NUMBERS = Kernels(
    READING
    + r"""
__device__ i64 edge(const void *ends, int wide, i64 row) {
    return wide ? ((const i64 *)ends)[row] : ((const int *)ends)[row];
}
extern "C" __global__ void check_utf8(
    const u8 *content, const void *ends, int wide, const u8 *valid, i64 rows,
    i64 *start, i64 *size, u8 *known)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    start[row] = edge(ends, wide, row);
    size[row] = edge(ends, wide, row + 1) - start[row];
    known[row] = valid[row] && is_utf8(content + start[row], size[row]);
    if (!known[row]) size[row] = 0;
}
__device__ bool missing(const u8 *s, i64 size, const u8 *words, const int *ends, int count) {
    for (int i = 0; i < count; ++i) {
        bool equal = ends[i + 1] - ends[i] == size;
        for (i64 at = 0; equal && at < size; ++at) equal = s[at] == words[ends[i] + at];
        if (equal) return true;
    }
    return false;
}
// 확실히 읽을 수 없는 값이 하나라도 있으면 unsure를 남기고, CPU가 다시 읽는다.
extern "C" __global__ void to_number(
    const u8 *content, const void *ends, int wide, const u8 *valid, i64 rows,
    const u8 *words, const int *word_ends, int word_count, const u64 *powers, int real,
    i64 *out, u8 *found, int *unsure)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    out[row] = 0;
    found[row] = false;
    if (!valid[row]) return;
    const u8 *s = content + edge(ends, wide, row);
    i64 size = edge(ends, wide, row + 1) - edge(ends, wide, row);
    while (size && (*s == ' ' || *s == '\t')) { ++s; --size; }
    while (size && (s[size - 1] == ' ' || s[size - 1] == '\t')) --size;
    if (missing(s, size, words, word_ends, word_count)) return;
    if (size > 1 && *s == '+' && s[1] != '-') { ++s; --size; }
    found[row] = real ? read_float(s, size, powers, (double *)out + row)
                      : read_int(s, size, out + row);
    if (!found[row]) *unsure = 1;
}
"""
)

# 경계가 이보다 크면 64비트로 둔다.
LARGEST_INT32 = 2**31 - 1


def strip(column):
    spaces = plc.Scalar.from_arrow(pa.scalar(SPACES))
    kept = plc.strings.strip.strip(column.data, plc.strings.SideType.BOTH, spaces)
    return GpuColumn(kept, column.type)


def length(column):
    letters = plc.strings.attributes.count_characters(column.data)
    return GpuColumn(plc.unary.cast(letters, plc.DataType(plc.TypeId.INT64)), pa.int64())


def part(column, start, stop):
    if min(start or 0, stop or 0) < 0:
        raise NotOnGpu(start, stop)  # 뒤에서부터 세는 자리는 libcudf의 문서에 없다.
    kept = plc.strings.slice.slice_strings(column.data, start or 0, stop)
    return GpuColumn(kept, column.type)


def from_values(column):
    if column.type == pa.bool_():
        words = (plc.Scalar.from_arrow(pa.scalar(word)) for word in ("true", "false"))
        texts = plc.strings.convert.convert_booleans.from_booleans(column.data, *words)
    elif pa.types.is_integer(column.type):
        texts = plc.strings.convert.convert_integers.from_integers(column.data)
    else:
        raise NotOnGpu(column.type)  # 소수와 시각은 적는 방법이 Arrow와 다르다.
    return GpuColumn(texts, pa.string())


def from_bytes(column):
    rows = column.data.size()
    if not rows:
        return GpuColumn.from_arrow(pa.array([], pa.string()))
    content, ends = column.bytes()
    start, size = cp.empty((2, rows), cp.int64)
    known = cp.empty((1, rows), cp.uint8)
    launch(
        NUMBERS["check_utf8"],
        rows,
        *(content, ends, cp.int32(ends.dtype == cp.int64), column.valid(), cp.int64(rows)),
        *(start, size, known),
    )
    [mask], [nulls], _ = pack_masks(known)
    if nulls == column.data.null_count():
        return GpuColumn(column.data, pa.string())
    return text_columns([Text(content, start, size, pa.string(), mask, nulls)])[0]


def to_number(column, kind):
    rows = column.data.size()
    if not rows:
        return GpuColumn.from_arrow(pa.array([], kind))
    content, ends = column.bytes()
    out, found = cp.empty(rows, numpy_type(kind)), cp.empty((1, rows), cp.uint8)
    words, word_ends = missing_words()
    notes = cp.zeros(2, cp.int32)
    launch(
        NUMBERS["to_number"],
        rows,
        *(content, ends, cp.int32(ends.dtype == cp.int64), column.valid(), cp.int64(rows)),
        *(cp.asarray(words), cp.asarray(word_ends), cp.int32(len(word_ends) - 1)),
        *(cp.asarray(powers_of_five()), cp.int32(kind == pa.float64()), out, found, notes[1:]),
    )
    [mask], [nulls], [unsure] = pack_masks(found, notes)
    if unsure:
        return GpuColumn.from_arrow(text.to_number(column.to_arrow(), kind))
    return number_column(out, kind, mask, nulls)


class Uploaded:
    """커널에 주소로 넘기는 배열들. 커널이 끝날 때까지 붙들고 있어야 한다."""

    def __init__(self, shape, arrays, **numbers):
        self._arrays = {name: cp.asarray(array) for name, array in arrays.items()}
        described = np.zeros(1, shape)
        for name, array in self._arrays.items():
            described[name] = array.data.ptr if array.size else 0
        for name, number in numbers.items():
            described[name] = number
        self.address = cp.asarray(described.view(np.uint8))


def _texts(column):
    content, ends = column.bytes()
    arrays = {"content": content, "ends": ends, "valid": column.valid()}
    return Uploaded(TEXTS, arrays, rows=column.data.size(), wide=ends.dtype == cp.int64)


def _rules(pattern):
    following, found = pattern.forward
    arrays = {"kinds": pattern.kinds, "next": following, "found": found}
    if pattern.backward is not None:  # 찾기만 하는 패턴에는 없다.
        arrays["before"], arrays["starts"] = pattern.backward
    _, places, kinds = following.shape
    last = len(pattern.kinds) - 1
    return Uploaded(RULES, arrays, last_letter=last, places=places, kind_count=kinds)


def contains(column, pattern):
    rows = column.data.size()
    if not rows:
        return GpuColumn.from_arrow(pa.array([], pa.bool_()))
    texts, rules = _texts(column), _rules(pattern)
    found = cp.empty(rows, cp.bool_)
    launch(KERNELS["contains"], rows, texts.address, rules.address, found)
    return GpuColumn.from_values(
        found, pa.bool_(), column.valid() if column.data.null_count() else None
    )


def find(column, pattern):
    rows = column.data.size()
    if not rows:
        return GpuColumn.from_arrow(pa.array([], pa.string()))
    texts, rules = _texts(column), _rules(pattern)
    starts, sizes, exists = (
        cp.empty(rows, cp.int64),
        cp.empty(rows, cp.int64),
        cp.empty(rows, cp.bool_),
    )
    launch(KERNELS["find_match"], rows, texts.address, rules.address, starts, sizes, exists)
    ends = running_total(sizes)
    total = int(ends[-1])
    changed = cp.empty(max(total, 1), cp.uint8)
    launch(KERNELS["copy_matches"], rows, texts.address, starts, sizes, ends, changed)
    kind = cp.int32 if total <= LARGEST_INT32 else cp.int64
    new_ends = cp.zeros(rows + 1, kind)
    new_ends[1:] = ends
    missing = plc.transform.bools_to_mask(GpuColumn.from_values(exists, pa.bool_()).data)
    return GpuColumn.from_bytes(changed, new_ends, pa.string(), *missing)


def replace(column, pattern, new):
    word = cp.asarray(np.frombuffer(new.encode() or b"\0", np.uint8))
    size = cp.int64(len(new.encode()))
    rules = _rules(pattern)
    return _rewritten(column, "replace", rules.address, word, size)


def change_case(column, kind):
    table = cp.asarray(case_table(kind))
    return _rewritten(column, "change_case", table, cp.int64(len(table)))


def _rewritten(column, kernel, *arguments):
    """행마다 길이가 달라지는 글자 열. 같은 커널로 크기를 먼저 재고 자리를 잡아 쓴다."""
    rows = column.data.size()
    if not rows:
        return column
    texts = _texts(column)
    none = np.uint64(0)
    sizes = cp.empty(rows, cp.int64)
    launch(KERNELS[kernel], rows, texts.address, *arguments, sizes, none, none)
    ends = running_total(sizes)
    total = int(ends[-1])
    changed = cp.empty(max(total, 1), cp.uint8)
    launch(KERNELS[kernel], rows, texts.address, *arguments, none, ends, changed)
    kind = cp.int32 if total <= LARGEST_INT32 else cp.int64
    new_ends = cp.zeros(rows + 1, kind)
    new_ends[1:] = ends
    missing = ()
    if column.data.null_count():
        missing = plc.transform.bools_to_mask(
            GpuColumn.from_values(column.valid(), pa.bool_()).data
        )
    return GpuColumn.from_bytes(changed, new_ends, column.type, *missing)
