"""더하는 순서가 달라도 비트까지 같은 소수 합계와, 넘치지 않는 정수 합계.

소수는 더할 때마다 반올림되어서 순서가 바뀌면 끝자리가 달라진다. 청크 크기, 스레드, GPU가
모두 순서를 바꾼다. 그래서 소수 하나를 26비트짜리 정수 세 조각으로 나눠 자리(limb)별로
더한다. 정수 덧셈은 순서와 상관없이 정확하고, 반올림은 마지막에 한 번만 하므로 결과는 정확한
합에 가장 가까운 소수다.

64비트 정수도 많이 더하면 넘쳐서 엉뚱한 값이 된다. 넘칠 수 있으면 같은 방법으로 나눠 더한다.

GPU용은 gpu/exact_sum.py에 있다. 규칙을 바꿀 때는 함께 고친다.
"""

import math

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numba import njit

from gpuprep.arrays import numpy_type
from gpuprep.threads import over_rows

BITS = 26
MASK = (1 << BITS) - 1
# 가장 작은 소수(2^-1126의 배수)도 자리 번호가 0 이상이 되게 한다.
OFFSET = 1152

NAN, POSITIVE, NEGATIVE = "nan", "inf", "-inf"


# 제곱한 값의 자리에 붙이는 이름.
SQUARE = "square "


def split(values, valid, squares=False):
    """행마다 자리별 정수로 나눈다. {자리 번호: int64 배열}. 무한대와 NaN은 개수로 센다.

    squares면 제곱한 값도 "square 자리 번호"로 나눠 담는다. 53비트 정수의 제곱이라 반올림이 없다.
    """
    rows = len(values)
    return totals(values, valid, np.arange(rows), rows, squares)


def totals(values, valid, ids, groups, squares=False):
    """split()한 것을 그룹마다 더한 값. ids는 행마다 그룹의 번호다.

    행마다 나눈 것을 늘어놓지 않고 바로 더한다. 크기가 제각각인 소수(1e-300부터 1까지)는 자리가
    마흔 개도 넘어서, 늘어놓으면 원래의 마흔 배가 된다.
    """
    rows = len(values)
    found = over_rows(lambda *piece: _places(values, valid, *piece), rows, values.nbytes)
    lowest, highest = min(low for low, _, _ in found), max(high for _, high, _ in found)
    parts = {}
    if any(strange for _, _, strange in found):
        for name, chosen in (
            (NAN, np.isnan(values)),
            (POSITIVE, values == np.inf),
            (NEGATIVE, values == -np.inf),
        ):
            counts = np.bincount(ids[chosen & valid], minlength=groups)
            parts[name] = counts.astype(np.int64)
    if highest < 0:
        return parts

    first, first_square = lowest // BITS, 2 * lowest // BITS
    names = list(range(first, highest // BITS + 3))
    if squares:
        last = 2 * highest // BITS + SQUARE_PIECES
        names += [f"{SQUARE}{number}" for number in range(first_square, last)]

    def add(*piece):
        found = np.zeros((groups, len(names)), np.int64)
        at = len(names) - (last - first_square) if squares else 0
        _add(values, valid, ids, *piece, first, first_square, at, found)
        return found

    # 스레드마다 합을 따로 둔다. 그것들이 값보다 커지면 나눠서 얻는 것이 없다.
    is_worth_it = len(found) * groups * len(names) <= rows
    found = sum(over_rows(add, rows, values.nbytes if is_worth_it else 0))
    return parts | {name: found[:, i].copy() for i, name in enumerate(names)}


def room_for(values, valid, groups):
    """totals()가 제곱까지 구할 때 쓸 바이트 수."""
    lowest, highest, _ = _places(values, valid, 0, len(values))
    return 8 * groups * (3 * (highest - lowest) // BITS + 12) if highest >= 0 else 0


# 106비트인 제곱을 자리에 맞춰 밀면 26비트짜리 여섯 조각에 걸친다.
SQUARE_PIECES = 6


@njit(inline="always")
def _take_apart(value):
    """0이 아닌 소수의 크기를 (53비트 정수, 그 마지막 비트의 자리)로."""
    bits = np.float64(value).view(np.int64)
    whole = bits & ((1 << 52) - 1)
    power = (bits >> 52) & 2047
    if power:
        return whole | 1 << 52, power - 1075 + OFFSET
    place = OFFSET - 1074
    while whole < 1 << 52:
        whole <<= 1
        place -= 1
    return whole, place


@njit(cache=True, nogil=True)
def _places(values, valid, begin, end):
    """(가장 낮은 자리, 가장 높은 자리, 무한대나 NaN이 있는지). 0뿐이면 가장 높은 자리가 -1이다."""
    lowest, highest, strange = 1 << 30, -1, False
    for row in range(begin, end):
        value = values[row]
        if not valid[row] or value == 0:
            continue
        if not np.isfinite(value):
            strange = True
            continue
        _, place = _take_apart(value)
        lowest, highest = min(lowest, place), max(highest, place)
    return lowest, highest, strange


@njit(cache=True, nogil=True)
def _add(values, valid, ids, begin, end, first, first_square, squares_at, found):
    """squares_at은 found에서 제곱이 시작되는 자리. 0이면 제곱은 구하지 않는다."""
    pieces = np.zeros(SQUARE_PIECES, np.int64)
    for row in range(begin, end):
        value = values[row]
        if not valid[row] or value == 0 or not np.isfinite(value):
            continue
        whole, place = _take_apart(value)
        group = ids[row]
        at, shift = place // BITS - first, place % BITS
        low = (whole & MASK) << shift
        rest = (low >> BITS) + ((whole >> BITS) << shift)
        sign = -1 if value < 0 else 1
        found[group, at] += sign * (low & MASK)
        found[group, at + 1] += sign * (rest & MASK)
        found[group, at + 2] += sign * (rest >> BITS)
        if not squares_at:
            continue
        low, high = whole & MASK, whole >> BITS
        pieces[:] = 0
        pieces[0], pieces[1], pieces[2] = low * low, 2 * low * high, high * high
        for shift in (0, 2 * place % BITS):
            carry = 0
            for i in range(SQUARE_PIECES):
                value_here = (pieces[i] << shift) + carry
                pieces[i] = value_here & MASK
                carry = value_here >> BITS
        at = squares_at + 2 * place // BITS - first_square
        for i in range(SQUARE_PIECES):
            found[group, at + i] += pieces[i]


# 소수로 정확히 바꿀 수 있는 가장 큰 정수.
LARGEST_EXACT = 2**53
# 정수 1의 자리가 26비트의 몇 번째 조각에, 그 안에서 몇 비트 위에 있는지.
ONE, ONE_SHIFT = OFFSET // BITS, OFFSET % BITS


def split_large(values):
    """소수로 바꾸면 끝자리가 사라지는 64비트 정수를 split(..., squares=True)처럼 나눈다."""
    numbers = _numbers(values, None)
    negative = numbers < 0 if numbers.dtype == np.int64 else np.zeros(len(numbers), np.bool_)
    found = _large_pieces(numbers.astype(np.uint64), negative)
    names = [ONE + i for i in range(3)]
    names += [f"{SQUARE}{2 * ONE + i}" for i in range(SQUARE_PIECES)]
    return dict(zip(names, found, strict=True))


@njit(cache=True, nogil=True)
def _large_pieces(numbers, negative):
    found = np.zeros((3 + SQUARE_PIECES, len(numbers)), np.int64)
    mask = np.uint64(MASK)
    for row in range(len(numbers)):
        whole = ~numbers[row] + np.uint64(1) if negative[row] else numbers[row]
        pieces = (
            np.int64((whole << np.uint64(ONE_SHIFT)) & mask),
            np.int64((whole >> np.uint64(BITS - ONE_SHIFT)) & mask),
            np.int64(whole >> np.uint64(2 * BITS - ONE_SHIFT)),
        )
        for i in range(3):
            found[i, row] = -pieces[i] if negative[row] else pieces[i]
            for j in range(3):
                found[3 + i + j, row] += pieces[i] * pieces[j]
        carry = 0
        for i in range(3, 3 + SQUARE_PIECES):
            value = found[i, row] + carry
            found[i, row] = value & MASK
            carry = value >> BITS
    return found


def spread(parts, counts, root=True):
    """그룹마다의 표본 표준편차. root가 거짓이면 분산. split(..., squares=True)를 더한 것을 받는다.

    n × (제곱의 합) - (합)²을 정수로 정확히 구하고 마지막에만 반올림한다. 소수로 빼면 값에 비해
    편차가 작을 때(시각, 일련번호) 남는 자리가 없어 엉뚱한 답이 된다.
    """
    groups = len(counts)
    numbers = [name for name in parts if isinstance(name, int)]
    if not numbers:
        result = np.zeros(groups)
    else:
        squares = [int(name[len(SQUARE) :]) for name in parts if str(name).startswith(SQUARE)]
        zero = np.zeros(groups, np.int64)
        limbs = [parts.get(n, zero) for n in range(min(numbers), max(numbers) + 1)]
        limbs, _ = _without_sign(limbs)
        powers = range(min(squares), max(squares) + 1)
        powers, _ = _carry([parts.get(f"{SQUARE}{n}", zero) for n in powers])
        result = _spread(limbs, min(numbers), np.stack(powers), min(squares), counts, root)
    for name in (NAN, POSITIVE, NEGATIVE):
        if name in parts:
            result = np.where(parts[name] > 0, np.nan, result)
    return result


@njit(cache=True, nogil=True)
def _spread(limbs, first, squares, first_square, counts, root):
    base = min(2 * first, first_square)
    size = max(2 * first + 2 * len(limbs), first_square + len(squares)) - base + 4
    result = np.zeros(len(counts))
    for group in range(len(counts)):
        count = counts[group]
        if count < 2:
            continue
        total = np.zeros(size, np.int64)
        for i in range(len(squares)):
            at = first_square - base + i
            total[at] += squares[i, group] * (count & MASK)
            total[at + 1] += squares[i, group] * (count >> BITS)
        for i in range(len(limbs)):
            for j in range(len(limbs)):
                total[2 * first - base + i + j] -= limbs[i, group] * limbs[j, group]
        carry = 0
        for i in range(size):
            value = total[i] + carry
            total[i] = value & MASK
            carry = value >> BITS
        bits, place = _top(total)
        place += base * BITS - 2 * OFFSET
        # 2의 거듭제곱은 제곱근 밖으로 꺼내 넘치지 않게 한다. 홀수면 하나를 안에 남긴다.
        inside = bits * (2.0 if place % 2 else 1.0) / (float(count) * float(count - 1))
        half = place // 2
        result[group] = (
            math.ldexp(math.sqrt(inside), half) if root else math.ldexp(inside, 2 * half)
        )
    return result


def join(parts, groups):
    """그룹마다 더한 자리별 정수를 소수 하나로 합친다."""
    total = np.zeros(groups, np.float64)
    numbers = [key for key in parts if isinstance(key, int)]
    if numbers:
        first, last = min(numbers), max(numbers)
        zero = np.zeros(groups, np.int64)
        limbs = [parts.get(number, zero) for number in range(first, last + 1)]
        limbs, negative = _without_sign(limbs)
        kept, place = _leading_bits(limbs)
        exponent = (first * BITS - OFFSET + place).astype(np.int32)
        with np.errstate(over="ignore"):
            total = np.ldexp(kept.astype(np.float64), exponent)
        total = np.where(negative, -total, total)

    if NAN in parts:
        up, down = parts[POSITIVE] > 0, parts[NEGATIVE] > 0
        total = np.where(up, np.inf, np.where(down, -np.inf, total))
        total = np.where((parts[NAN] > 0) | (up & down), np.nan, total)
    return total


def _without_sign(limbs):
    """(자리마다 0 이상 2^26 미만인 크기, 음수인지)."""
    negative = _carry(limbs)[1] < 0
    # 음수를 그대로 올림하면 -1 + 0.999...가 되어 정밀도를 잃는다. 부호는 떼어 둔다.
    limbs, _ = _carry([np.where(negative, -limb, limb) for limb in limbs])
    return np.stack(limbs), negative


def _carry(limbs):
    """자리마다 0 이상 2^26 미만이 되도록 넘치는 값을 윗자리로 올린다."""
    carry, out = 0, []
    # 자리 하나의 합은 63비트까지 커질 수 있어서 윗자리가 세 개 더 필요하다.
    for limb in [*limbs, 0, 0, 0]:
        value = limb + carry
        carry = value >> BITS
        out.append(value & MASK)
    return out, carry


@njit(cache=True, nogil=True)
def _leading_bits(limbs):
    """그룹마다 맨 위 62비트와, 그 마지막 비트의 자리."""
    groups = limbs.shape[1]
    kept, place = np.zeros(groups, np.int64), np.zeros(groups, np.int64)
    for group in range(groups):
        kept[group], place[group] = _top(limbs[:, group])
    return kept, place


@njit(cache=True, nogil=True)
def _top(limbs):
    """뒤에 버린 것이 있으면 마지막 비트를 1로 둔다. 그래야 소수로 바꿀 때의 반올림 한 번이 전체를
    보고 한 것과 같다. 소수는 53비트라서 그 비트가 결과에 직접 나타나지는 않는다.
    """
    have, bits, place, rest = 0, 0, 0, False
    for i in range(len(limbs) - 1, -1, -1):
        limb = limbs[i]
        width = BITS
        if not have:
            width = 0
            while limb >> width:
                width += 1
            if not width:
                continue
        take = min(width, 62 - have)
        left = width - take
        if take:
            bits = bits << take | limb >> left
            have += take
            place = i * BITS + left
        rest |= (limb & ((1 << left) - 1)) != 0
    return bits | rest, place


LOW, MIDDLE, HIGH = "low", "middle", "high"


def split_integers(values):
    """64비트 정수 열을 26비트, 26비트, 나머지로 나눈다. 부호는 맨 위 조각에 있다."""
    # 32비트 정수를 52비트 밀면 0이 아니라 원래 값이 그대로 나온다.
    values = values.cast(pa.uint64() if pa.types.is_unsigned_integer(values.type) else pa.int64())
    mask = pa.scalar(MASK, values.type)
    return {
        LOW: pc.bit_wise_and(values, mask),
        MIDDLE: pc.bit_wise_and(pc.shift_right(values, pa.scalar(BITS, values.type)), mask),
        HIGH: pc.shift_right(values, pa.scalar(2 * BITS, values.type)),
    }


def join_integers(parts):
    """그룹마다 (정수 합, 소수로 바꾼 합, 정수 합이 맞는지).

    parts의 "sum"은 나누지 않고 더한 몫이다. 어느 쪽으로 더했든 자리를 맞추면 같은 값이 된다.
    """
    kind = parts[LOW].type
    low, middle, high = (_numbers(parts[name]) for name in (LOW, MIDDLE, HIGH))
    if "sum" in parts:
        for more, total in zip(
            split_integers(parts["sum"]).values(), (low, middle, high), strict=True
        ):
            total += _numbers(more)
    middle += low >> BITS
    high += middle >> BITS
    below = (middle & MASK) << BITS | low & MASK
    first, last = (0, 1 << 12) if pa.types.is_unsigned_integer(kind) else (-(1 << 11), 1 << 11)
    fits = (first <= high) & (high < last)
    whole = (high << 2 * BITS | below).view(numpy_type(kind))
    return whole, high * 2.0 ** (2 * BITS) + below, fits


def _numbers(values, kind=np.int64):
    numbers = pc.fill_null(values, 0).to_numpy(zero_copy_only=False)
    return numbers if kind is None else numbers.astype(kind)
