"""파일을 읽어 GPU의 표로 만드는 일 중 여러 형식이 함께 쓰는 것.

글자로 적힌 값(CSV, JSONL)은 확실히 읽을 수 있는 모양만 GPU가 읽는다. 하나라도 그렇지 않은 덩어리는
CPU가 다시 읽는다. 드문 표기법과 오류까지 두 번 만들지 않으면서 결과가 갈릴 일이 없다.
"""

from functools import cache

import cupy as cp
import numpy as np
import pyarrow as pa

from gpuprep.exact_sum import LARGEST_EXACT
from gpuprep.gpu.kernels import PinnedMemory
from gpuprep.gpu.table import GpuTable

# 값을 무엇으로 읽을지. AS_TEXT는 글자로 둘 열에 다른 것이 없는지만 볼 때 쓴다.
AS_INT, AS_FLOAT, AS_BOOL, AS_TEXT = range(4)
NUMBERS = {
    pa.int64(): (AS_INT, cp.int64),
    pa.float64(): (AS_FLOAT, cp.float64),
    pa.bool_(): (AS_BOOL, cp.bool_),
}
# field는 자리를 적은 표에서 몇 번째 열인지. strict면 짐작한 것과 달라 보이는 값도 CPU에 맡긴다.
VALUES = np.dtype([("out", "u8"), ("field", "i8"), ("kind", "i8"), ("strict", "i8")])

READING = (
    f"enum {{ AS_INT = {AS_INT}, AS_FLOAT = {AS_FLOAT}, AS_BOOL = {AS_BOOL}, "
    f"AS_TEXT = {AS_TEXT} }};\n"
    f"#define LARGEST_EXACT {LARGEST_EXACT}.0\n"
    + r"""
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define THREAD ((i64)blockIdx.x * blockDim.x + threadIdx.x)

struct Values { void *out; i64 field, kind, strict; };
__device__ bool is_utf8(const u8 *s, i64 n) {
    for (i64 i = 0; i < n;) {
        const u8 c = s[i++];
        if (c < 0x80) continue;
        int more; u8 low = 0x80, high = 0xBF;
        if (c >= 0xC2 && c <= 0xDF) more = 1;
        else if (c >= 0xE0 && c <= 0xEF) more = 2;
        else if (c >= 0xF0 && c <= 0xF4) more = 3;
        else return false;
        if (c == 0xE0) low = 0xA0;
        if (c == 0xED) high = 0x9F;
        if (c == 0xF0) low = 0x90;
        if (c == 0xF4) high = 0x8F;
        if (i + more > n || s[i] < low || s[i] > high) return false;
        for (int k = 1; k < more; ++k) if ((s[i + k] & 0xC0) != 0x80) return false;
        i += more;
    }
    return true;
}
__device__ bool same(const u8 *s, i64 n, const char *word) {
    for (i64 i = 0; i < n; ++i) if (!word[i] || (u8)word[i] != s[i]) return false;
    return !word[n];
}
__device__ bool digit(u8 c) { return c >= '0' && c <= '9'; }

__device__ bool read_int(const u8 *s, i64 n, i64 *out) {
    const bool negative = n && *s == '-';
    if (negative) { ++s; --n; }
    if (n < 1 || n > 19) return false;
    u64 value = 0;
    for (i64 i = 0; i < n; ++i) {
        if (!digit(s[i])) return false;
        value = value * 10 + (s[i] - '0');
    }
    if (value > 9223372036854775807ULL + negative) return false;
    *out = negative ? (i64)(0 - value) : (i64)value;
    return true;
}

// w * 10^q에 가장 가까운 double (Eisel-Lemire). powers에는 5^q의 앞 128비트가 있다.
__device__ bool nearest(u64 w, i64 q, const u64 *powers, u64 *bits) {
    if (!w) { *bits = 0; return true; }
    if (q < -342 || q > 308) return false;
    const int zeros = __clzll(w);
    w <<= zeros;
    const u64 *power = powers + 2 * (q + 342);
    u64 low = w * power[0], high = __umul64hi(w, power[0]);
    if ((high & 0x1FF) == 0x1FF) {
        const u64 more = __umul64hi(w, power[1]);
        low += more;
        if (low < more) ++high;
    }
    if (low == ~0ULL && (q < -27 || q > 55)) return false;
    const int top = (int)(high >> 63);
    u64 mantissa = high >> (top + 9);
    i64 exponent = (((152170 + 65536) * q) >> 16) + 63 + top - zeros + 1023;
    if (exponent <= 0) return false;
    if (low <= 1 && q >= -4 && q <= 23 && (mantissa & 3) == 1 && (mantissa << (top + 9)) == high)
        mantissa &= ~1ULL;
    mantissa = (mantissa + (mantissa & 1)) >> 1;
    if (mantissa >= (2ULL << 52)) { mantissa = 1ULL << 52; ++exponent; }
    if (exponent >= 0x7FF) return false;
    *bits = (mantissa & ~(1ULL << 52)) | ((u64)exponent << 52);
    return true;
}
__device__ bool read_float(const u8 *s, i64 n, const u64 *powers, double *out) {
    i64 i = 0;
    const bool negative = n && s[0] == '-';
    if (negative) ++i;
    u64 value = 0;
    int digits = 0;
    i64 power = 0;
    bool any = false, point = false;
    for (; i < n; ++i) {
        if (s[i] == '.' && !point) { point = true; continue; }
        if (!digit(s[i])) break;
        any = true;
        if (value || s[i] != '0') ++digits;
        if (digits > 19) return false;
        value = value * 10 + (s[i] - '0');
        if (point) --power;
    }
    if (!any) return false;
    if (i < n) {
        if (s[i] != 'e' && s[i] != 'E') return false;
        ++i;
        const bool down = i < n && s[i] == '-';
        if (i < n && (s[i] == '-' || s[i] == '+')) ++i;
        if (i >= n || n - i > 4) return false;
        i64 written = 0;
        for (; i < n; ++i) {
            if (!digit(s[i])) return false;
            written = written * 10 + (s[i] - '0');
        }
        power += down ? -written : written;
    }
    u64 bits;
    if (!nearest(value, power, powers, &bits)) return false;
    bits |= (u64)negative << 63;
    *out = *(double *)&bits;
    return true;
}
// 정수로 적힌 값이 소수로 정확히 담기는지는 이만큼 크지 않을 때만 확실하다.
__device__ bool is_exact(double value) { return fabs(value) < LARGEST_EXACT; }

"""
)


@cache
def powers_of_five():
    """5^-342부터 5^308까지의 앞 128비트. 음수 제곱은 올림한다."""
    table = []
    for q in range(-342, 309):
        if q >= 0:
            value = 5**q
            value = value << 128 >> value.bit_length()
        else:
            divisor = 5**-q
            bits = divisor.bit_length()
            value = (1 << (bits + 127 if q >= -27 else 2 * bits + 128)) // divisor + 1
            value >>= max(value.bit_length() - 128, 0)
        table += [value >> 64, value & (2**64 - 1)]
    return np.array(table, np.uint64)


def value_places(types, strict, rows):
    """GPU가 숫자나 참/거짓으로 읽을 (열의 번호들, 값을 담을 자리들, 커널에 줄 표)."""
    fields = [
        i for i, kind in enumerate(types) if kind in NUMBERS or strict[i] and kind == pa.string()
    ]
    outputs, values = [], np.zeros(len(fields), VALUES)
    for at, i in enumerate(fields):
        kind, dtype = NUMBERS.get(types[i], (AS_TEXT, None))
        outputs.append(None if dtype is None else cp.empty(rows, dtype))
        values[at] = outputs[-1].data.ptr if dtype else 0, i, kind, strict[i]
    return fields, outputs, cp.asarray(values.view(np.uint8))


class LineDecoder:
    """한 줄이 한 행인 형식의 청크를 해석한다. 형식마다 _read(data)가 읽은 표나 None을 준다."""

    def __init__(self, reader, schema):
        self._reader = reader
        self._schema = schema
        self.used_cpu = False
        self._pinned = PinnedMemory()
        self.allocate = self._pinned.allocate
        self._powers = cp.array(powers_of_five())

    def decode(self, data, position):
        table = self._read(data) if len(data) else None
        if table is None:
            table = GpuTable.from_arrow(self._reader.parse(data, position, self._schema))
            self.used_cpu |= table.num_rows > 0
        return table

    def close(self):
        self._pinned.close()


class Uploaded:
    """CPU가 읽은 것을 GPU로 올리는 Source. 어떤 형식의 Source든 감쌀 수 있다."""

    used_cpu = True

    def __init__(self, source):
        self._source = source
        self.chunks = source.chunks
        self.close = source.close

    def decode(self, chunk, first, last):
        return GpuTable.from_arrow(self._source.decode(chunk, first, last))
