"""JSONL을 GPU에서 읽는다. 규칙은 cpu.py와 같으니 함께 고친다.

확실히 읽을 수 있는 모양만 여기서 읽는다. 빈 줄, 잘못된 줄, 자료형과 다른 값, 드문 숫자가 하나라도
있으면 그 덩어리는 CPU로 읽는다. 그래서 오류 메시지까지 같다.
"""

import cupy as cp
import pyarrow as pa

from gpuprep.formats.jsonl.reader import Names
from gpuprep.formats.sampling import innermost
from gpuprep.gpu.columns import Text, number_column, pack_masks, running_total, text_columns
from gpuprep.gpu.json_text import GRAMMAR, HAS_ESCAPES, UNSURE, decoded, split_lists
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.reading import LineDecoder, value_places
from gpuprep.gpu.table import GpuColumn, GpuTable

KERNELS = Kernels(
    GRAMMAR
    + r"""
extern "C" __global__ void count_lines(
    const u8 *data, i64 size, i64 span, i64 spans, i64 *found)
{
    const i64 me = THREAD;
    if (me >= spans) return;
    i64 count = 0;
    for (i64 at = me * span; at < size && at < (me + 1) * span; ++at) count += data[at] == '\n';
    found[me] = count;
}
// begins[0]은 0이고, 그 뒤는 줄바꿈의 다음 위치다.
extern "C" __global__ void find_lines(
    const u8 *data, i64 size, i64 span, i64 spans, const i64 *total, i64 *begins)
{
    const i64 me = THREAD;
    if (me >= spans) return;
    if (!me) begins[0] = 0;
    i64 next = (me ? total[me - 1] : 0) + 1;
    for (i64 at = me * span; at < size && at < (me + 1) * span; ++at)
        if (data[at] == '\n') begins[next++] = at + 1;
}

extern "C" __global__ void read_lines(
    const u8 *s, i64 bytes, const i64 *begins, i64 rows,
    const u8 *names, const i64 *name_ends, const i64 *slots, int name_count, int strict,
    int columns, const u8 *is_text, u32 *start, u32 *size, u8 *kinds, int *notes)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    for (int i = 0; i < columns; ++i) {
        kinds[i * rows + row] = MISSING;
        start[i * rows + row] = size[i * rows + row] = 0;
    }
    int note = UNSURE;
    const i64 end = row + 1 < rows ? begins[row + 1] - 1 : bytes;
    i64 at = skip_space(s, begins[row], end);
    if (at >= end || s[at] != '{') goto done;
    {
        at = skip_space(s, at + 1, end);
        bool closed = at < end && s[at] == '}', escaped;
        at += closed;
        int expected = 0;
        while (!closed) {
            const i64 key = at;
            at = string_end(s, at, end, &escaped);
            if (at < 0) goto done;
            int name = -1;
            for (int i = 0; i < name_count && name < 0; ++i) {
                int maybe = expected + i;
                if (maybe >= name_count) maybe -= name_count;
                const i64 first = name_ends[maybe], length = name_ends[maybe + 1] - first;
                if (same_name(s, key + 1, at - 1, escaped, names + first, length))
                    name = maybe;
            }
            if (name < 0 && strict) goto done;
            expected = name + 1;
            at = skip_space(s, at, end);
            if (at >= end || s[at] != ':') goto done;
            at = skip_space(s, at + 1, end);
            int kind = MISSING;
            const i64 after = value_end(s, at, end, &kind);
            if (after < 0) goto done;
            const i64 mine = name >= 0 ? slots[name] : -1;
            if (mine >= 0) {
                const bool quoted = kind == PLAIN || kind == ESCAPED;
                const i64 place = mine * rows + row;
                kinds[place] = kind;
                start[place] = kind == MISSING ? 0 : at + quoted;
                size[place] = kind == MISSING ? 0 : after - at - 2 * quoted;
            }
            at = skip_space(s, after, end);
            if (at >= end || (s[at] != ',' && s[at] != '}')) goto done;
            closed = s[at++] == '}';
            if (!closed) at = skip_space(s, at, end);
        }
        if (skip_space(s, at, end) < end) goto done;
        note = 0;
        for (int i = 0; i < columns; ++i) {
            const i64 place = i * rows + row;
            if (!is_text[i]) continue;
            if (kinds[place] == ESCAPED) note |= HAS_ESCAPES;
            if (!is_utf8(s + start[place], size[place])) note |= UNSURE;
        }
    }
done:
    if (note) atomicOr(notes, note);
}

// ---------------------------------------------------------------- 값 읽기
extern "C" __global__ void read_values(
    const u8 *data, const u32 *start, const u32 *size, const u8 *kinds, i64 rows,
    const u64 *powers, int columns, const Values *values, int *notes)
{
    const i64 me = THREAD;
    if (me >= rows * columns) return;
    const Values &column = values[me / rows];
    const i64 row = me % rows, place = column.field * rows + row;
    const int kind = kinds[place];
    const u8 *s = data + start[place];
    bool good = true;
    if (column.kind == AS_TEXT) {
        // 숫자와 참/거짓만 있다고 본 열이다. 글자가 섞이면 저장할 때 어느 것이 글자였는지 모른다.
        good = kind != PLAIN && kind != ESCAPED && kind != NESTED;
    } else if (column.kind == AS_BOOL) {
        ((u8 *)column.out)[row] = kind == TRUE;
        good = kind == MISSING || kind == TRUE || kind == FALSE;
    } else {
        ((i64 *)column.out)[row] = 0;
        if (kind == INTEGER && column.kind == AS_INT)
            good = read_int(s, size[place], (i64 *)column.out + row);
        else if (kind != MISSING) {
            double *to = (double *)column.out + row;
            good = column.kind == AS_FLOAT && (kind == INTEGER || kind == REAL)
                && read_float(s, size[place], powers, to)
                && !(column.strict && kind == INTEGER && !is_exact(*to));
        }
    }
    if (!good) atomicOr(notes, UNSURE);
}

"""
)

SPAN = 1024


class GpuDecoder(LineDecoder):
    def __init__(self, reader, schema):
        super().__init__(reader, schema)
        names = Names(reader.schema, schema)
        self._tables = [cp.array(table) for table in names.tables]
        self._known = cp.int32(len(reader.schema)), cp.int32(names.wants_all)
        self._is_text = cp.array([innermost(kind) == pa.string() for kind in schema.types], "u1")
        strict = reader.whole | reader.wordless
        self._strict = [name in strict for name in schema.names]

    def _read(self, data):
        """읽은 표. 확실하지 않은 줄이나 값이 있으면 None."""
        text = cp.asarray(data)
        ends_with_newline = data[-1] == ord("\n")
        begins = self._find_lines(text)
        if ends_with_newline:
            begins = begins[:-1]
        rows, count = len(begins), len(self._schema)
        start, size = cp.empty((2, count, rows), cp.uint32)
        kinds = cp.empty((count, rows), cp.uint8)
        notes = cp.zeros(count + 1, cp.int32)
        launch(
            KERNELS["read_lines"],
            rows,
            *(text, cp.int64(len(text) - ends_with_newline), begins, cp.int64(rows), *self._tables),
            *(*self._known, cp.int32(count), self._is_text, start, size, kinds, notes[count:]),
        )
        del begins
        # 0이 MISSING이라 종류를 그대로 "값이 있다"는 표시로 쓴다.
        masks, nulls, [found] = pack_masks(kinds, notes)
        if found & UNSURE:
            return None

        places = start, size, kinds, masks, nulls, found & HAS_ESCAPES
        columns = self._columns(text, *places, self._schema.types, self._strict)
        return columns and GpuTable(dict(zip(self._schema.names, columns, strict=True)))

    def _columns(self, text, start, size, kinds, masks, nulls, escaped, types, strict):
        """값의 자리마다 읽은 열들. start 등은 (열, 행) 모양이다. 읽을 수 없는 값이 있으면 None."""
        rows, columns = start.shape[1], {}
        fields, outputs, values = value_places(types, strict, rows)
        if fields:
            notes = cp.zeros(1, cp.int32)
            launch(
                KERNELS["read_values"],
                rows * len(fields),
                *(text, start, size, kinds, cp.int64(rows), self._powers),
                *(cp.int32(len(fields)), values, notes),
            )
            if int(notes[0]):
                return None
            for output, i in zip(outputs, fields, strict=True):
                if output is not None:
                    columns[i] = number_column(output, types[i], masks[i], nulls[i])

        for i, kind in enumerate(types):
            if pa.types.is_list(kind):
                items = self._items(text, start[i], size[i], kinds[i], kind.value_type, strict[i])
                if items is None:
                    return None
                columns[i] = GpuColumn.from_items(*items, masks[i], nulls[i])

        texts = [i for i in range(len(types)) if i not in columns]
        if escaped:
            for i in texts:
                columns[i] = decoded(text, start[i], size[i], kinds[i], masks[i], nulls[i])
        else:
            pieces = [Text(text, start[i], size[i], pa.string(), masks[i], nulls[i]) for i in texts]
            columns |= zip(texts, text_columns(pieces), strict=True)
        return [columns[i] for i in range(len(types))]

    def _items(self, text, start, size, kinds, kind, strict):
        """목록 열 하나에 든 (모든 항목의 열, 행마다의 경계)."""
        found = split_lists(text, start, size, kinds)
        if found is None:
            return None
        *items, ends, escaped = found
        if not items[0].size:
            return GpuColumn.from_arrow(pa.array([], kind)), ends
        masks, nulls, _ = pack_masks(items[2])
        columns = self._columns(text, *items, masks, nulls, escaped, [kind], [strict])
        return columns and (columns[0], ends)

    def _find_lines(self, text):
        """줄마다의 시작 위치. JSON 글자 속의 줄바꿈은 \\n으로 적으므로 줄바꿈은 늘 줄의 끝이다."""
        spans = (len(text) + SPAN - 1) // SPAN
        shape = cp.int64(len(text)), cp.int64(SPAN), cp.int64(spans)
        found = cp.empty(spans, cp.int64)
        launch(KERNELS["count_lines"], spans, text, *shape, found)
        total = running_total(found)
        begins = cp.empty(int(total[-1]) + 1, cp.int64)
        launch(KERNELS["find_lines"], spans, text, *shape, total, begins)
        return begins
