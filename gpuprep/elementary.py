"""로그, 제곱근, 반올림, 거듭제곱처럼 숫자를 숫자로 바꾸는 함수. GPU용은 gpu/elementary.py에 있다.

로그, 지수, 거듭제곱, 삼각함수는 라이브러리마다 끝자리가 달라서 직접 계산한다. 덧셈, 곱셈,
나눗셈과 비트 옮기기만 쓰므로 순서가 같으면 어느 장치에서나 같다. 한쪽을 고칠 때는 다른 쪽도
똑같이 고친다.

식과 계수는 FreeBSD의 수학 라이브러리(msun)에 있는 것이다. 정확한 값과의 차이가 마지막 자리 하나
안이다. 원본의 저작권 표시:

    Copyright (C) 1993, 2004 by Sun Microsystems, Inc. All rights reserved.
    Developed at SunPro, a Sun Microsystems, Inc. business.
    Permission to use, copy, modify, and distribute this software is freely granted,
    provided that this notice is preserved.
"""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numba import njit

from gpuprep.arrays import numpy_type
from gpuprep.threads import over_rows

# 순서가 곧 번호다. GPU도 이 번호를 쓴다.
NAMES = (
    *("abs", "sqrt", "floor", "ceil", "round", "log", "log2", "log10", "log1p", "exp"),
    *("sin", "cos"),
)
ABS, SQRT, FLOOR, CEIL, ROUND, LOG, LOG2, LOG10, LOG1P, EXP, SIN, COS = range(len(NAMES))
# 숫자 두 개로 하나를 만드는 함수. 번호는 위에 이어진다.
PAIRS = ("remainder", "power")

# 이보다 큰 소수에는 소수점 아래가 없다. 2^52
WHOLE = 4503599627370496.0

# 2/π의 소수점 아래를 32비트씩 끊은 것. 아주 큰 수의 사인을 구할 때 쓴다. 앞의 0 둘은 자릿수를
# 맞추려고 넣은 것이다.
_BITS = int(
    "a2f9836e4e441529fc2757d1f534ddc0db6295993c439041fe5163abdebbc561b7246e3a424dd2e006492eea"
    "09d1921cfe1deb1cb129a73ee88235f52ebb4484e99c7026b45f7e413991d639835339f49c845f8bbdf9283b"
    "1ff897ffde05980fef2f118b5a0a6d1f6d367ecf27cb09b74f463f669e5fea2d7527bac7ebe5f17b3d0739f7"
    "8a5292ea6bfb5fb11f8d5d0856033046fc7b6babf0cfbc209af4361d",
    16,
)
TWO_OVER_PI = np.array([0, 0] + [_BITS >> at & 0xFFFFFFFF for at in range(1248, -1, -32)])


def apply(name, values, scale=1.0):
    """float64 열의 값마다 함수를 적용한다. scale은 반올림할 때만 쓴다(소수 둘째 자리면 100)."""
    numbers = numbers_of(values)
    out = np.empty(len(numbers))
    kind = NAMES.index(name)

    def work(begin, end):
        _run(kind, numbers[begin:end], scale, out[begin:end])

    over_rows(work, len(numbers), numbers.nbytes)
    return _column(out, [values.is_valid()] if values.null_count else [])


def combine(name, left, right):
    """열이나 상수 두 개로 새 열을 만든다. 둘 다 정수면 int64, 아니면 둘 다 float64여야 한다."""
    left, right = (
        pa.array([one.as_py()], one.type) if isinstance(one, pa.Scalar) else one
        for one in (left, right)
    )
    rows = max(len(left), len(right)) if len(left) and len(right) else 0
    # 상수는 한 칸을 되풀이해 읽는다.
    steps = tuple(int(len(one) == rows) for one in (left, right))
    a, b = numbers_of(left), numbers_of(right)
    out = np.empty(rows, a.dtype)
    run = _run_power
    if name == "remainder":
        run = _run_whole_remainder if a.dtype == np.int64 else _run_remainder
    over_rows(lambda *piece: run(a, b, steps, out, *piece), rows, out.nbytes)
    valid = [one.is_valid() for one in (left, right) if one.null_count]
    if run is _run_whole_remainder and not b.all():
        valid.append(pa.array(b != 0))  # 0으로 나눈 정수 나머지는 답이 없다.
    return _column(out, valid)


def numbers_of(values):
    """숫자 열의 값을 복사하지 않고 본다. 빈 값 자리에는 아무 값이나 들어 있을 수 있다."""
    kind = numpy_type(values.type)
    numbers = np.empty(0, kind)
    if len(values):
        # 행이 없는 열에는 값의 자리도 없을 수 있다.
        numbers = np.frombuffer(values.buffers()[1], kind)[values.offset :][: len(values)]
    # Numba에게는 고칠 수 있는 배열과 없는 배열이 다른 자료형이다. 섞이면 두 번 컴파일한다.
    numbers.flags.writeable = False
    return numbers


def _column(out, valid):
    """계산한 값의 열. valid에 든 참/거짓 열이 모두 참인 행만 값이 있다. 상수의 것은 한 칸짜리다.

    빈 값 표시는 비트 그대로 물려준다. 바이트로 풀었다가 다시 묶으면 간단한 계산보다 오래 걸린다.
    """
    bits = None
    for one in valid:
        one = one if len(one) == len(out) else pa.repeat(one[0], len(out))
        bits = one if bits is None else pc.and_(bits, one)
    bits = None if bits is None else bits.buffers()[1]
    kind = pa.from_numpy_dtype(out.dtype)
    return pa.Array.from_buffers(kind, len(out), [bits, pa.py_buffer(out)])


@njit(cache=True, nogil=True, error_model="numpy")
def _run_power(a, b, steps, out, begin, end):
    for i in range(begin, end):
        out[i] = _power(a[i * steps[0]], b[i * steps[1]])


@njit(cache=True, nogil=True, error_model="numpy")
def _run_remainder(a, b, steps, out, begin, end):
    for i in range(begin, end):
        divisor = b[i * steps[1]]
        rest = np.fmod(a[i * steps[0]], divisor)
        # 파이썬처럼 나누는 수의 부호를 따른다. fmod는 나뉘는 수의 부호를 따른다.
        if rest == 0:
            rest = np.copysign(0.0, divisor)
        elif (rest < 0) != (divisor < 0):
            rest += divisor
        out[i] = rest


@njit(cache=True, nogil=True, error_model="numpy")
def _run_whole_remainder(a, b, steps, out, begin, end):
    for i in range(begin, end):
        divisor = b[i * steps[1]]
        # -1로 나누는 명령은 가장 작은 정수에서 프로그램을 죽인다.
        out[i] = 0 if divisor == 0 or divisor == -1 else a[i * steps[0]] % divisor


# error_model을 바꾸지 않으면 나눌 때마다 0인지 확인해서, 여러 개를 한꺼번에 계산하지 못한다.
@njit(cache=True, nogil=True, error_model="numpy")
def _run(kind, values, scale, out):
    # 종류를 반복문 밖에서 가리고 상수로 넘겨야 여러 개를 한꺼번에 계산하는 명령을 쓴다.
    if kind == ABS:
        for i in range(len(values)):
            out[i] = abs(values[i])
    elif kind == SQRT:
        for i in range(len(values)):
            out[i] = np.sqrt(values[i])
    elif kind == FLOOR:
        for i in range(len(values)):
            out[i] = np.floor(values[i])
    elif kind == CEIL:
        for i in range(len(values)):
            out[i] = np.ceil(values[i])
    elif kind == ROUND:
        for i in range(len(values)):
            scaled = values[i] * scale
            # 이미 그 자리까지뿐인 큰 수를 곱했다가 나누면 오히려 끝자리가 달라진다.
            out[i] = np.rint(scaled) / scale if abs(scaled) < WHOLE else values[i]
    elif kind == EXP:
        for i in range(len(values)):
            out[i] = _exp(values[i])
    elif kind == SIN or kind == COS:
        for i in range(len(values)):
            out[i] = _wave(kind, values[i])
    elif kind == LOG:
        for i in range(len(values)):
            out[i] = log(LOG, values[i])
    elif kind == LOG2:
        for i in range(len(values)):
            out[i] = log(LOG2, values[i])
    elif kind == LOG10:
        for i in range(len(values)):
            out[i] = log(LOG10, values[i])
    else:
        for i in range(len(values)):
            out[i] = log(LOG1P, values[i])


@njit(error_model="numpy")
def log(kind, x):
    """소리의 멜도 이것으로 로그를 구한다(spectrum.py)."""
    carry = 0.0
    power = 0
    if kind == LOG1P:
        if x != x or x == np.inf:
            return x
        if x <= -1.0:
            return -np.inf if x == -1.0 else np.nan
        if abs(x) < 1.1102230246251565e-16:
            return x  # 1을 더하면 사라질 만큼 작다. 답은 x 자신이다.
        u = 1.0 + x
        # 1을 더하면서 반올림으로 잃은 만큼.
        carry = (1.0 - (u - x) if u >= 2.0 else x - (u - 1.0)) / u
        plain = -0.2928932188134524 < x < 0.41421356237309503
    else:
        if x != x or x == np.inf:
            return x
        if x <= 0.0:
            return -np.inf if x == 0.0 else np.nan
        u = x
        if u < 2.2250738585072014e-308:
            u *= 18014398509481984.0  # 2^54
            power = -54
        plain = False
    if plain:
        carry = 0.0
        f = x
    else:
        # u를 2의 거듭제곱과, 1에 가까운 수(약 0.71~1.41)의 곱으로 나눈다.
        bits = np.float64(u).view(np.int64) + 0x00095F6200000000
        power += (bits >> 52) - 1023
        bits = (bits & 0x000FFFFFFFFFFFFF) + 0x3FE6A09E00000000
        f = np.int64(bits).view(np.float64) - 1.0

    half = 0.5 * f * f
    s = f / (2.0 + f)
    z = s * s
    w = z * z
    even = w * (
        3.999999999940941908e-01 + w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01)
    )
    odd = z * (
        6.666666666666735130e-01
        + w
        * (2.857142874366239149e-01 + w * (1.818357216161805012e-01 + w * 1.479819860511658591e-01))
    )
    rest = odd + even
    k = np.float64(power)
    if kind == LOG or kind == LOG1P:
        low = k * 1.90821492927058770002e-10 + carry
        return s * (half + rest) + low - half + f + k * 6.93147180369123816490e-01

    # 밑을 바꾸려고 상수를 곱할 때 끝자리를 잃지 않게, 큰 부분과 작은 부분으로 나눠 곱한다.
    high = f - half
    high = np.int64(np.float64(high).view(np.int64) & -0x100000000).view(np.float64)
    low = f - high - half + s * (half + rest)
    if kind == LOG2:
        y = k
        a = high * 1.44269504072144627571e00
        b = (low + high) * 1.67517131648865118353e-10 + low * 1.44269504072144627571e00
    else:
        y = k * 3.01029995663611771306e-01
        a = high * 4.34294481878168880939e-01
        b = k * 3.69423907715893078616e-13 + (low + high) * 2.50829467116452752298e-11
        b = b + low * 4.34294481878168880939e-01
    total = y + a
    return b + ((y - total) + a) + total


@njit(error_model="numpy")
def _exp(x):
    if x != x:
        return x
    if x > 709.782712893383973096:
        return np.inf
    if x < -745.13321910194110842:
        return 0.0
    # e^x = 2^k * e^r. r은 -0.35부터 0.35까지다.
    k = np.int64(1.44269504088896338700e00 * x + (0.5 if x >= 0 else -0.5))
    high = x - k * 6.93147180369123816490e-01
    low = k * 1.90821492927058770002e-10
    r = high - low
    z = r * r
    c = r - z * (
        1.66666666666666019037e-01
        + z
        * (
            -2.77777777770155933842e-03
            + z
            * (
                6.61375632143793436117e-05
                + z * (-1.65339022054652515390e-06 + z * 4.13813679705723846039e-08)
            )
        )
    )
    y = 1.0 + (r * c / (2.0 - c) - low + high)
    # 2^k는 한 번에 담을 수 없는 크기가 있어 둘로 나눠 곱한다.
    first = k >> 1
    second = k - first
    y *= np.int64((first + 1023) << 52).view(np.float64)
    return y * np.int64((second + 1023) << 52).view(np.float64)


@njit(error_model="numpy")
def _bits_of(x):
    return np.float64(x).view(np.int64)


@njit(error_model="numpy")
def _from_bits(bits):
    return np.int64(bits).view(np.float64)


@njit(error_model="numpy")
def _top(x):
    """뒤쪽 32비트를 버린 값. 이런 수끼리 곱하면 반올림이 생기지 않는다."""
    return _from_bits(_bits_of(x) & -0x100000000)


@njit(error_model="numpy")
def _wave(kind, x):
    """사인과 코사인."""
    size = abs(x)
    if not size < np.inf:
        return np.nan
    # π/2의 몇 배인지를 빼고, 남은 -π/4~π/4를 소수 두 개(y + tail)로 나눠 담는다.
    if size < 1647099.0:
        times = np.rint(size * 6.36619772367581382433e-01)
        quarter = np.int64(times)
        rest = size - times * 1.57079632673412561417e00
        lost = times * 6.07710050650619224932e-11
        y = rest - lost
        # π/2의 배수에 가까우면 앞자리가 지워진다. 지워진 만큼 π의 다음 자리로 채운다.
        gone = (_bits_of(size) >> 52) - (_bits_of(y) >> 52 & 0x7FF)
        if gone > 16:
            before = rest
            lost = times * 6.07710050630396597660e-11
            rest = before - lost
            lost = times * 2.02226624879595063154e-21 - ((before - rest) - lost)
            y = rest - lost
            gone = (_bits_of(size) >> 52) - (_bits_of(y) >> 52 & 0x7FF)
            if gone > 49:
                before = rest
                lost = times * 2.02226624871116645580e-21
                rest = before - lost
                lost = times * 8.47842766036889956997e-32 - ((before - rest) - lost)
                y = rest - lost
        tail = (rest - y) - lost
    else:
        quarter, y, tail = _far_angle(size)

    quarter += kind == COS
    z = y * y
    w = z * z
    if quarter & 1:
        r = z * (
            4.16666666666666019037e-02
            + z * (-1.38888888888741095749e-03 + z * 2.48015872894767294178e-05)
        ) + w * w * (
            -2.75573143513906633035e-07
            + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)
        )
        half = 0.5 * z
        near = 1.0 - half
        answer = near + (((1.0 - near) - half) + (z * r - y * tail))
    else:
        r = (
            8.33333333332248946124e-03
            + z * (-1.98412698298579493134e-04 + z * 2.75573137070700676789e-06)
            + z * w * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)
        )
        v = z * y
        answer = y - ((z * (0.5 * tail - v * r) - tail) - v * -1.66666666666666324348e-01)
    if quarter & 2:
        answer = -answer
    return -answer if kind == SIN and _bits_of(x) < 0 else answer


@njit(error_model="numpy")
def _far_angle(size):
    """큰 수를 π/2로 나눈 (몫, 나머지, 나머지의 뒷자리).

    2/π에서 답에 영향을 주는 192비트만 골라 정수로 곱한다. 몫은 4의 배수를 뺀 것이다.
    """
    low32 = 0xFFFFFFFF
    bits = _bits_of(size)
    at = (bits >> 52) - 1075 + 62
    digits = (bits & 0xFFFFFFFFFFFFF) | 0x10000000000000
    low, high = digits & low32, digits >> 32
    word, shift = at >> 5, at & 31
    # 192비트를 64비트 셋에 나눠 담는다. 32비트씩 뒤에서부터 곱해 앞으로 밀어 넣는다.
    a = b = c = carry = before = before2 = 0
    for i in range(5, -1, -1):
        part = (TWO_OVER_PI[word + i] << 32) | TWO_OVER_PI[word + i + 1]
        part = (part >> (32 - shift)) & low32
        total = carry + (part * low & low32) + (before * high & low32)
        total += (before * low >> 32 & low32) + (before2 * high >> 32 & low32)
        carry = total >> 32
        c = (c >> 32 & low32) | (b << 32)
        b = (b >> 32 & low32) | (a << 32)
        a = (a >> 32 & low32) | (total << 32)
        before2, before = before, part
    quarter = a >> 62 & 3
    a = (a << 2) | (b >> 62 & 3)
    b = (b << 2) | (c >> 62 & 3)
    c <<= 2
    negative = a < 0
    if negative:  # 반이 넘으면 다음 몫에서 모자란 만큼으로 바꾼다.
        quarter += 1
        c = -c
        b = ~b + (c == 0)
        a = ~a + (b == 0 and c == 0)
    y = tail = 0.0
    scale = 2.3283064365386962890625e-10  # 2^-32
    unit = scale
    for limbs in (a, b, c):
        for limb in (limbs >> 32 & low32, limbs & low32):
            piece = np.float64(limb) * unit
            total_y = y + piece
            tail += piece - (total_y - y)
            y = total_y
            unit *= scale
    # π/2를 곱한다. 앞자리끼리의 곱이 정확하도록 둘로 나눈다.
    front = _from_bits(_bits_of(y) & -0x8000000)
    first = front * 1.5707963109016418
    second = front * 1.5893254773528196e-08
    second = second + (y - front) * 1.5707963267948966 + tail * 1.5707963267948966
    y = first + second
    tail = (first - y) + second
    return (quarter, -y, -tail) if negative else (quarter, y, tail)


@njit(error_model="numpy")
def _power(x, y):
    if y == 0.0 or x == 1.0:
        return 1.0
    if x != x or y != y:
        return np.nan
    # 자주 쓰는 지수는 더 정확하고 빠른 길이 있다.
    if y == 1.0:
        return x
    if y == -1.0:
        return 1.0 / x
    if y == 2.0:
        return x * x
    if y == 0.5 and _bits_of(x) >= 0:
        return np.sqrt(x)
    size, reach = abs(x), abs(y)
    if reach == np.inf:
        if size == 1.0:
            return 1.0
        return np.inf if (size > 1.0) == (y > 0) else 0.0
    whole = np.floor(reach) == reach
    odd = whole and reach < 9007199254740992.0 and np.int64(reach) & 1 == 1
    sign = -1.0 if odd and _bits_of(x) < 0 else 1.0
    if x < 0 and not whole and size != np.inf:
        return np.nan
    if size == 0.0 or size == np.inf or size == 1.0:
        return sign * (size if y > 0 else 1.0 / size)

    # log2(size)를 소수 두 개(t1 + t2)로 구한다.
    grows = (size > 1.0) == (y > 0)
    if reach > 2147483648.0:
        head = _bits_of(size) >> 32
        if reach > 18446744073709551616.0 or head < 0x3FEFFFFF or head > 0x3FF00000:
            return sign * (np.inf if grows else 0.0)
        t = size - 1.0
        w = (t * t) * (0.5 - t * (0.3333333333333333333333 - t * 0.25))
        # 원본은 t를 통째로 곱하다 자리를 잃어 답이 200ulp 넘게 어긋난다. 앞자리만 따로 곱한다.
        u = 1.44269502162933349609e00 * _top(t)
        v = 1.44269502162933349609e00 * (t - _top(t))
        v = v + (t * 1.92596299112661746887e-08 - w * 1.44269504088896338700e00)
        t1 = _top(u + v)
        t2 = v - (t1 - u)
    else:
        power = 0
        if size < 2.2250738585072014e-308:
            size *= 9007199254740992.0
            power = -53
        bits = _bits_of(size)
        power += (bits >> 52) - 1023
        head = bits >> 32 & 0xFFFFF
        # 1이나 1.5에 가까운 수로 만든다.
        middle = 0x3988E < head < 0xBB67A
        base, base_h, base_l = 1.0, 0.0, 0.0
        if middle:
            base, base_h, base_l = 1.5, 5.84962487220764160156e-01, 1.35003920212974897128e-08
        bits = (bits & 0xFFFFFFFFFFFFF) | 0x3FF0000000000000
        if head >= 0xBB67A:
            power += 1
            bits -= 0x10000000000000
        size = _from_bits(bits)
        u = size - base
        v = 1.0 / (size + base)
        s = u * v
        s_h = _top(s)
        head = ((bits >> 33) | 0x20000000) + 0x80000 + (middle << 18)
        t_h = _from_bits(head << 32)
        t_l = size - (t_h - base)
        s_l = v * ((u - s_h * t_h) - s_h * t_l)
        s2 = s * s
        r = 5.99999999999994648725e-01 + s2 * (
            4.28571428578550184252e-01
            + s2
            * (
                3.33333329818377432918e-01
                + s2
                * (
                    2.72728123808534006489e-01
                    + s2 * (2.30660745775561754067e-01 + s2 * 2.06975017800338417784e-01)
                )
            )
        )
        r = s2 * s2 * r
        r += s_l * (s_h + s)
        s2 = s_h * s_h
        t_h = _top(3.0 + s2 + r)
        t_l = r - ((t_h - 3.0) - s2)
        u = s_h * t_h
        v = s_l * t_h + t_l * s
        p_h = _top(u + v)
        p_l = v - (p_h - u)
        z_h = 9.61796700954437255859e-01 * p_h
        z_l = -7.02846165095275826516e-09 * p_h + p_l * 9.61796693925975554329e-01 + base_l
        t = np.float64(power)
        t1 = _top(((z_h + z_l) + base_h) + t)
        t2 = z_l - (((t1 - t) - base_h) - z_h)

    # y를 곱하고 2^(p_h + p_l)을 구한다.
    front = _top(y)
    p_l = (y - front) * t1 + y * t2
    p_h = front * t1
    z = p_l + p_h
    if z >= 1024.0 and (z > 1024.0 or p_l + 8.0085662595372944372e-17 > z - p_h):
        return sign * np.inf
    if z <= -1075.0 and (z < -1075.0 or p_l <= z - p_h):
        return sign * 0.0
    k = np.int64(z + (0.5 if z >= 0 else -0.5))
    p_h -= k
    t = _top(p_l + p_h)
    u = t * 6.93147182464599609375e-01
    v = (p_l - (t - p_h)) * 6.93147180559945286227e-01 + t * -1.90465429995776804525e-09
    z = u + v
    w = v - (z - u)
    t = z * z
    t1 = z - t * (
        1.66666666666666019037e-01
        + t
        * (
            -2.77777777770155933842e-03
            + t
            * (
                6.61375632143793436117e-05
                + t * (-1.65339022054652515390e-06 + t * 4.13813679705723846039e-08)
            )
        )
    )
    r = (z * t1) / (t1 - 2.0) - (w + z * w)
    z = 1.0 - (r - z)
    first = k >> 1
    z *= _from_bits((first + 1023) << 52)
    return sign * (z * _from_bits((k - first + 1023) << 52))
