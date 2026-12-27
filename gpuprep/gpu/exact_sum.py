"""gpuprep/exact_sum.py와 같은 계산. 규칙을 바꿀 때는 함께 고친다.

NumPy용 코드를 CuPy로 돌리면 연산이 40개가 넘어서 GPU를 그만큼 따로 불러야 한다. 여기서는
나누는 데 두 번, 합치는 데 한 번만 부른다.
"""

import cupy as cp
import numpy as np
import pyarrow as pa
import pylibcudf as plc

from gpuprep.exact_sum import (
    BITS,
    HIGH,
    LOW,
    MASK,
    MIDDLE,
    NAN,
    NEGATIVE,
    OFFSET,
    ONE,
    ONE_SHIFT,
    POSITIVE,
    SQUARE,
    SQUARE_PIECES,
)
from gpuprep.gpu.columns import number_column, pack_masks
from gpuprep.gpu.kernels import FLOAT32, Kernels, launch
from gpuprep.gpu.table import GpuColumn

KERNELS = Kernels(
    f"#define BITS {BITS}\n#define OFFSET {OFFSET}\n#define SQUARE_PIECES {SQUARE_PIECES}\n"
    f"#define ONE_SHIFT {ONE_SHIFT}\n"
    + FLOAT32
    + r"""
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;

#define THREAD ((i64)blockIdx.x * blockDim.x + threadIdx.x)
#define MASK ((1LL << BITS) - 1)

struct Values { const void *data; const u32 *mask; i64 offset, single; };

__device__ bool read(const Values &values, i64 row, double *out) {
    const i64 at = row + values.offset;
    if (values.mask && !(values.mask[at >> 5] >> (at & 31) & 1)) return false;
    *out = values.single ? widen(((const u32 *)values.data)[at])
                         : ((const double *)values.data)[at];
    return true;
}
// 값 = 부호 × whole × 2^(place - OFFSET). whole은 맨 위가 1인 53비트 정수다.
__device__ void take_apart(double value, i64 *whole, i64 *place) {
    const u64 bits = *(u64 *)&value;
    const i64 exponent = bits >> 52 & 0x7FF, fraction = bits & ((1ULL << 52) - 1);
    if (exponent) {
        *whole = fraction | 1LL << 52;
        *place = exponent - 1075 + OFFSET;
    } else {
        const int shift = __clzll(fraction) - 11;
        *whole = fraction << shift;
        *place = -1074 - shift + OFFSET;
    }
}
// found: 유한하지 않은 값이 있는지, 가장 작은 자리와 가장 큰 자리, 제곱한 값의 그것
extern "C" __global__ void find_range(const Values *values, i64 rows, int *found) {
    const i64 row = THREAD;
    double value;
    if (row >= rows || !read(*values, row, &value)) return;
    if (!isfinite(value)) { if (!found[0]) atomicOr(found, 1); return; }
    if (value == 0) return;
    i64 whole, place;
    take_apart(value, &whole, &place);
    const int limb = place / BITS;
    // 모든 행이 같은 곳에 쓰려고 줄을 서지 않도록, 기록을 바꿀 때만 쓴다.
    if (limb < *(volatile int *)(found + 1)) atomicMin(found + 1, limb);
    if (limb > *(volatile int *)(found + 2)) atomicMax(found + 2, limb);
    const int square = 2 * place / BITS;
    if (square < *(volatile int *)(found + 3)) atomicMin(found + 3, square);
    if (square > *(volatile int *)(found + 4)) atomicMax(found + 4, square);
}
extern "C" __global__ void split(
    const Values *values, i64 rows, i64 first, i64 count, i64 *const *limbs, i64 *const *special)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    double value = 0;
    read(*values, row, &value);
    if (special[0]) {
        special[0][row] = isnan(value);
        special[1][row] = isinf(value) && value > 0;
        special[2][row] = isinf(value) && value < 0;
    }
    i64 pieces[3] = {0, 0, 0}, limb = -4;
    if (isfinite(value) && value != 0) {
        i64 whole, place;
        take_apart(value, &whole, &place);
        limb = place / BITS;
        const i64 low = (whole & MASK) << place % BITS;
        const i64 rest = (low >> BITS) + ((whole >> BITS) << place % BITS);
        const i64 sign = value < 0 ? -1 : 1;
        pieces[0] = sign * (low & MASK);
        pieces[1] = sign * (rest & MASK);
        pieces[2] = sign * (rest >> BITS);
    }
    for (i64 i = 0; i < count; ++i) {
        const i64 which = first + i - limb;
        limbs[i][row] = which >= 0 && which < 3 ? pieces[which] : 0;
    }
}

extern "C" __global__ void split_squares(
    const Values *values, i64 rows, i64 first, i64 count, i64 *const *limbs)
{
    const i64 row = THREAD;
    double value = 0;
    if (row >= rows) return;
    read(*values, row, &value);
    i64 pieces[SQUARE_PIECES] = {0}, limb = first;
    if (isfinite(value) && value != 0) {
        i64 whole, place;
        take_apart(value, &whole, &place);
        const i64 low = whole & MASK, high = whole >> BITS;
        pieces[0] = low * low;
        pieces[1] = 2 * low * high;
        pieces[2] = high * high;
        for (int turn = 0; turn < 2; ++turn) {
            const int shift = turn ? 2 * place % BITS : 0;
            i64 carry = 0;
            for (int i = 0; i < SQUARE_PIECES; ++i) {
                const i64 sum = (pieces[i] << shift) + carry;
                pieces[i] = sum & MASK;
                carry = sum >> BITS;
            }
        }
        limb = 2 * place / BITS;
    }
    for (i64 i = 0; i < count; ++i) {
        const i64 which = first + i - limb;
        limbs[i][row] = which >= 0 && which < SQUARE_PIECES ? pieces[which] : 0;
    }
}

extern "C" __global__ void split_large(
    const Values *values, i64 rows, int is_signed, i64 *const *limbs)
{
    const i64 row = THREAD;
    if (row >= rows) return;
    const i64 at = row + values->offset;
    u64 whole = ((const u64 *)values->data)[at];
    if (values->mask && !(values->mask[at >> 5] >> (at & 31) & 1)) whole = 0;
    const bool negative = is_signed && (i64)whole < 0;
    if (negative) whole = -whole;
    const i64 pieces[3] = {
        (i64)(whole << ONE_SHIFT & MASK), (i64)(whole >> (BITS - ONE_SHIFT) & MASK),
        (i64)(whole >> (2 * BITS - ONE_SHIFT))};
    i64 squares[SQUARE_PIECES] = {0}, carry = 0;
    for (int i = 0; i < 3; ++i) {
        limbs[i][row] = negative ? -pieces[i] : pieces[i];
        for (int j = 0; j < 3; ++j) squares[i + j] += pieces[i] * pieces[j];
    }
    for (int i = 0; i < SQUARE_PIECES; ++i) {
        const i64 sum = squares[i] + carry;
        limbs[3 + i][row] = sum & MASK;
        carry = sum >> BITS;
    }
}

__device__ i64 carry_over(i64 *limbs, i64 count) {
    i64 carry = 0;
    for (i64 i = 0; i < count; ++i) {
        const i64 value = limbs[i] + carry;
        carry = value >> BITS;
        limbs[i] = value & MASK;
    }
    return carry;
}
// 맨 위 62비트를 모아 한 번만 반올림한다. 버린 것이 있으면 마지막 비트를 1로 둔다.
__device__ double rounded(const i64 *limbs, i64 count, i64 first) {
    i64 bits = 0, place = 0;
    int have = 0;
    bool rest = false;
    for (i64 i = count - 1; i >= 0; --i) {
        int width = BITS;
        if (!have) {
            width = 64 - __clzll(limbs[i]);
            if (!width) continue;
        }
        const int take = min(width, 62 - have), left = width - take;
        if (take) {
            bits = bits << take | limbs[i] >> left;
            have += take;
            place = i * BITS + left;
        }
        rest |= (limbs[i] & ((1LL << left) - 1)) != 0;
    }
    return ldexp((double)(bits | (i64)rest), (int)(first * BITS - OFFSET + place));
}
// 소수의 자리는 많아야 87개다.
#define MOST 96
extern "C" __global__ void join(
    const i64 *const *limbs, i64 first, i64 count, const i64 *const *special, const i64 *amounts,
    i64 groups, double *out, u8 *valid)
{
    const i64 group = THREAD;
    if (group >= groups) return;
    i64 mine[MOST];
    double total = 0;
    if (count) {
        for (i64 i = 0; i < count + 3; ++i) mine[i] = i < count && limbs[i] ? limbs[i][group] : 0;
        const bool negative = carry_over(mine, count + 3) < 0;
        if (negative) {
            for (i64 i = 0; i < count + 3; ++i)
                mine[i] = i < count && limbs[i] ? -limbs[i][group] : 0;
            carry_over(mine, count + 3);
        }
        total = rounded(mine, count + 3, first);
        if (negative) total = -total;
    }
    if (special[0]) {
        const bool up = special[1][group] > 0, down = special[2][group] > 0;
        const u64 infinity = 0x7FFULL << 52, nan = 0xFFFULL << 51;
        if (up || down) total = *(const double *)&infinity;
        if (down) total = -total;
        if (special[0][group] > 0 || (up && down)) total = *(const double *)&nan;
    }
    out[group] = total;
    valid[group] = amounts[group] > 0;
}
"""
)

VALUES = np.dtype([("data", np.uint64), ("mask", np.uint64), ("offset", "i8"), ("single", "i8")])
SPECIAL = (NAN, POSITIVE, NEGATIVE)


def split(column, squares=False):
    """소수 열을 행마다 자리별 정수로 나눈다. {자리 번호: int64 열}."""
    rows = column.data.size()
    if not rows:
        return {}
    values = _described(column)
    found = cp.asarray(np.array([0, 1 << 30, -1, 1 << 30, -1], np.int32))
    launch(KERNELS["find_range"], rows, values, cp.int64(rows), found)
    not_finite, first, last, first_square, last_square = found.tolist()

    names = list(range(first, last + 3)) if last >= 0 else []
    parts = {name: cp.empty(rows, cp.int64) for name in names}
    special = {name: cp.empty(rows, cp.int64) for name in SPECIAL} if not_finite else {}
    if parts or special:
        launch(
            KERNELS["split"],
            rows,
            *(values, cp.int64(rows), cp.int64(first), cp.int64(len(names))),
            *(_pointers(parts, names), _pointers(special, SPECIAL)),
        )
    if squares and parts:
        numbers = range(first_square, last_square + SQUARE_PIECES)
        found = {f"{SQUARE}{number}": cp.empty(rows, cp.int64) for number in numbers}
        shape = map(cp.int64, (rows, first_square, len(found)))
        launch(KERNELS["split_squares"], rows, values, *shape, _pointers(found, found))
        parts |= found
    return {name: number_column(part, pa.int64()) for name, part in (special | parts).items()}


def split_large(column):
    """gpuprep.exact_sum.split_large와 같다."""
    rows = column.data.size()
    names = [ONE + i for i in range(3)]
    names += [f"{SQUARE}{2 * ONE + i}" for i in range(SQUARE_PIECES)]
    parts = {name: cp.empty(rows, cp.int64) for name in names}
    is_signed = cp.int32(column.type == pa.int64())
    values = _described(column), cp.int64(rows), is_signed
    launch(KERNELS["split_large"], rows, *values, _pointers(parts, names))
    return {name: number_column(part, pa.int64()) for name, part in parts.items()}


def _described(column):
    data = column.data
    mask = data.null_mask() if data.null_count() else None
    values = np.zeros(1, VALUES)
    single = column.type == pa.float32()
    values[0] = data.data().ptr, mask.ptr if mask is not None else 0, data.offset(), single
    return cp.asarray(values.view(np.uint8))


def split_integers(column):
    """gpuprep.exact_sum.split_integers와 같다."""

    def calculate(values, operator, number):
        scalar = plc.Scalar.from_arrow(pa.scalar(number, column.type))
        return plc.binaryop.binary_operation(values, scalar, operator, values.type())

    shift, both = plc.binaryop.BinaryOperator.SHIFT_RIGHT, plc.binaryop.BinaryOperator.BITWISE_AND
    pieces = {
        LOW: calculate(column.data, both, MASK),
        MIDDLE: calculate(calculate(column.data, shift, BITS), both, MASK),
        HIGH: calculate(column.data, shift, 2 * BITS),
    }
    return {name: GpuColumn(piece, column.type) for name, piece in pieces.items()}


def join(parts, count):
    """그룹마다 더한 자리별 정수를 소수 하나로 합친다. count가 0인 그룹은 빈 값이다."""
    groups = count.data.size()
    parts = {name: column.values() for name, column in parts.items()}
    numbers = [name for name in parts if isinstance(name, int)]
    names = list(range(min(numbers), max(numbers) + 1)) if numbers else []
    totals, valids = cp.empty(groups, cp.float64), cp.empty((1, groups), cp.uint8)
    launch(
        KERNELS["join"],
        groups,
        *(_pointers(parts, names), cp.int64(names[0] if names else 0), cp.int64(len(names))),
        *(_pointers(parts, SPECIAL), count.values(), cp.int64(groups), totals, valids),
    )
    [mask], [nulls], _ = pack_masks(valids)
    return number_column(totals, pa.float64(), mask, nulls)


def _pointers(arrays, names):
    """커널에 넘길 주소 목록. 없는 것은 0이다."""
    found = [arrays[name].data.ptr if name in arrays else 0 for name in names]
    return cp.asarray(np.array(found or [0], np.uint64))
