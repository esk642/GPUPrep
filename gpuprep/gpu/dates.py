"""글자나 숫자로 적힌 날짜를 GPU에서 읽는다. 규칙은 gpuprep/dates.py와 같으니 함께 고친다."""

import cupy as cp
import pyarrow as pa
import pylibcudf as plc

from gpuprep.dates import (
    MAY_END,
    MONTHS,
    T_OR_SPACE,
    missing_words,
    outside,
    result_type,
    unreadable,
)
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.table import GpuColumn, NotOnGpu, data_type

KERNELS = Kernels(
    f"#define T_OR_SPACE {T_OR_SPACE}\n#define MAY_END {MAY_END}\n"
    + f'__constant__ char MONTHS[] = "{MONTHS.decode()}";\n'
    + r"""
typedef unsigned char u8;
typedef long long i64;

__device__ bool blank(u8 letter) { return letter == 9 || letter == 32; }

__device__ i64 digits(const u8 *text, i64 size, i64 at, int most, int *found) {
    i64 number = 0;
    int count = 0;
    while (count < most && at + count < size && text[at + count] >= '0' && text[at + count] <= '9')
        number = number * 10 + text[at + count++] - '0';
    *found = count;
    return number;
}

__device__ bool parse(const u8 *text, i64 length, const int *codes, int count, i64 *out) {
    i64 year = 1, month = 1, day = 1, hour = 0, minute = 0, second = 0, micro = 0, shift = 0;
    bool afternoon = false;
    i64 at = 0;
    for (int step = 0; step < count; ++step) {
        const int code = codes[step];
        if (code == MAY_END) {
            if (at == length) break;
            continue;
        }
        if (at >= length) return false;
        if (code < 256 || code == T_OR_SPACE) {
            const u8 letter = text[at++];
            if (letter != code && !(code == T_OR_SPACE && (letter == ' ' || letter == 'T')))
                return false;
            continue;
        }
        int size = 0;
        if (code == 264) {
            micro = digits(text, length, at, 6, &size);
            at += size;
            for (int i = size; i < 6; ++i) micro *= 10;
            while (size == 6 && at < length && text[at] == '0') ++at;
        } else if (code == 265) {
            if (at + 2 > length || (text[at + 1] | 32) != 'm') return false;
            const u8 letter = text[at] | 32;
            size = letter == 'a' || letter == 'p' ? 2 : 0;
            afternoon = letter == 'p';
            at += 2;
        } else if (code == 266) {
            month = 0;
            for (int i = 0; i < 12 && at + 3 <= length; ++i) {
                bool same = true;
                for (int k = 0; k < 3; ++k) same &= (text[at + k] | 32) == MONTHS[3 * i + k];
                if (same) { month = i + 1; size = 3; }
            }
            at += 3;
        } else if (code == 267) {
            const u8 sign = text[at++];
            size = 1;
            if (sign == '+' || sign == '-') {
                int first, second_size;
                const i64 hours = digits(text, length, at, 2, &first);
                at += first;
                if (at < length && text[at] == ':') ++at;
                const i64 minutes = digits(text, length, at, 2, &second_size);
                at += second_size;
                if (first != 2 || second_size != 2 || hours > 23 || minutes > 59) return false;
                shift = (sign == '+' ? 1 : -1) * (hours * 60 + minutes);
            } else if (sign != 'Z') return false;
        } else {
            const i64 number = digits(text, length, at, code == 256 ? 4 : 2, &size);
            at += size;
            switch (code) {
                case 256: year = number; if (size != 4) return false; break;
                case 257:
                    year = number + (number >= 69 ? 1900 : 2000);
                    if (size != 2) return false;
                    break;
                case 258: month = number; break;
                case 259: day = number; break;
                case 260: hour = number; break;
                case 261:
                    hour = number % 12;
                    if (number < 1 || number > 12) return false;
                    break;
                case 262: minute = number; break;
                default: second = number;
            }
        }
        if (!size) return false;
    }
    if (at != length || year < 1 || month < 1 || month > 12 || day < 1) return false;
    const bool leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    const i64 longest = month == 2 ? 28 + leap : 30 + ((month + month / 8) & 1);
    if (day > longest || hour > 23 || minute > 59 || second > 59) return false;
    if (afternoon) hour += 12;
    const i64 years = year - (month <= 2), months = (month + 9) % 12;
    const i64 days = 365 * years + years / 4 - years / 100 + years / 400
        + (153 * months + 2) / 5 + day - 1 - 719468;
    *out = (((days * 24 + hour) * 60 + minute - shift) * 60 + second) * 1000000 + micro;
    return true;
}

__device__ bool missing(const u8 *text, i64 length, const u8 *words, const int *ends, int count) {
    for (int i = 0; i < count; ++i) {
        bool same = ends[i + 1] - ends[i] == length;
        for (i64 at = 0; same && at < length; ++at) same = text[at] == words[ends[i] + at];
        if (same) return true;
    }
    return false;
}

// first_bad에는 읽지 못한 행 중 가장 앞의 번호를 남긴다.
extern "C" __global__ void read_dates(
    const u8 *content, const void *ends, int wide, const u8 *valid, i64 rows,
    const int *codes, int code_count, const u8 *words, const int *word_ends, int word_count,
    i64 *times, bool *found, i64 *first_bad)
{
    const i64 row = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    times[row] = 0;
    found[row] = false;
    if (!valid[row]) return;
    i64 begin = wide ? ((const i64 *)ends)[row] : ((const int *)ends)[row];
    i64 end = wide ? ((const i64 *)ends)[row + 1] : ((const int *)ends)[row + 1];
    while (begin < end && blank(content[begin])) ++begin;
    while (begin < end && blank(content[end - 1])) --end;
    found[row] = parse(content + begin, end - begin, codes, code_count, times + row);
    if (!found[row] && !missing(content + begin, end - begin, words, word_ends, word_count))
        atomicMin(first_bad, row);
}

// numbers는 is_real이면 double, 아니면 i64다. end는 담을 수 있는 수의 바로 다음이고, last는 그 앞의
// 정수다. 나노초의 end는 i64에 담을 수 없어 따로 받는다.
extern "C" __global__ void read_numbers(
    const void *numbers, int is_real, const u8 *valid, i64 rows,
    i64 first, i64 last, double end, i64 scale, i64 *times, bool *found, i64 *first_bad)
{
    const i64 row = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    times[row] = 0;
    found[row] = false;
    if (!valid[row]) return;
    bool good;
    if (is_real) {
        const double number = ((const double *)numbers)[row];
        if (number != number) return;
        good = number >= (double)first && number < end;
        if (good) times[row] = (i64)rint(number * (double)scale);
    } else {
        const i64 number = ((const i64 *)numbers)[row];
        good = number >= first && number <= last;
        if (good) times[row] = number * scale;
    }
    found[row] = good;
    if (!good) atomicMin(first_bad, row);
}
"""
)


def parse(column, codes):
    """글자 열을 시각 열로."""
    rows = column.data.size()
    if not rows:
        return GpuColumn.from_arrow(pa.array([], result_type(codes)))
    content, ends = column.bytes()
    words, word_ends = missing_words()
    times, found = cp.empty(rows, cp.int64), cp.empty(rows, cp.bool_)
    first_bad = cp.full(1, rows, cp.int64)
    launch(
        KERNELS["read_dates"],
        rows,
        *(content, ends, cp.int32(ends.dtype == cp.int64), column.valid(), cp.int64(rows)),
        *(cp.asarray(codes), cp.int32(len(codes))),
        *(cp.asarray(words), cp.asarray(word_ends), cp.int32(len(word_ends) - 1)),
        *(times, found, first_bad),
    )
    bad = int(first_bad[0])
    if bad < rows:
        raise unreadable(_value_at(column, bad), codes)
    return GpuColumn.from_values(times, result_type(codes), found)


def from_numbers(column, unit):
    """숫자 열을 시각 열로."""
    kind, rows = column.type, column.data.size()
    is_real = pa.types.is_floating(kind)
    if kind == pa.uint64() or not (is_real or pa.types.is_integer(kind)):
        raise NotOnGpu(kind)  # int64를 넘을 수 있는 정수와 decimal은 CPU에 맡긴다.
    if not rows:
        return GpuColumn.from_arrow(pa.array([], unit.type))
    plain = pa.float64() if is_real else pa.int64()
    numbers = GpuColumn(plc.unary.cast(column.data, data_type(plain)), plain).values()
    times, found = cp.empty(rows, cp.int64), cp.empty(rows, cp.bool_)
    first_bad = cp.full(1, rows, cp.int64)
    launch(
        KERNELS["read_numbers"],
        rows,
        *(numbers, cp.int32(is_real), column.valid(), cp.int64(rows)),
        *(cp.int64(unit.first), cp.int64(unit.end - 1), cp.float64(unit.end), cp.int64(unit.scale)),
        *(times, found, first_bad),
    )
    bad = int(first_bad[0])
    if bad < rows:
        raise outside(_value_at(column, bad), unit)
    return GpuColumn.from_values(times, unit.type, found)


def _value_at(column, row):
    """오류에 보여줄 값 하나만 내린다."""
    one = plc.copying.slice(plc.Table([column.data]), [row, row + 1])[0].columns()[0]
    return GpuColumn(one, column.type).to_arrow()[0]
