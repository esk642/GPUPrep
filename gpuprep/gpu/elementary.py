"""elementary.py의 계산을 하는 CUDA 코드. 한쪽을 고칠 때는 다른 쪽도 똑같이 고친다.

fused.py의 커널 안에서 쓴다. 식의 출처와 저작권 표시는 elementary.py에 있다.
"""

from gpuprep.elementary import NAMES, PAIRS, TWO_OVER_PI

ELEMENTARY = (
    f"enum {{ {', '.join(f'M_{name.upper()}' for name in NAMES + PAIRS)} }};\n"
    + f"#define TWO_OVER_PI {{ {', '.join(f'{int(word)}u' for word in TWO_OVER_PI)} }}\n"
    + r"""
__device__ __forceinline__ long long bits_of(double value) { return __double_as_longlong(value); }
__device__ __forceinline__ double from_bits(long long bits) { return __longlong_as_double(bits); }

__device__ __noinline__ double elementary_log(int kind, double x) {
    const double infinity = from_bits(0x7FF0000000000000LL);
    double carry = 0.0, u = x, f;
    long long power = 0;
    bool plain = false;
    if (x != x || x == infinity) return x;
    if (kind == M_LOG1P) {
        if (x <= -1.0) return from_bits(x == -1.0 ? 0xFFF0000000000000LL : 0x7FF8000000000000LL);
        if (fabs(x) < 1.1102230246251565e-16) return x;
        u = 1.0 + x;
        carry = (u >= 2.0 ? 1.0 - (u - x) : x - (u - 1.0)) / u;
        plain = -0.2928932188134524 < x && x < 0.41421356237309503;
    } else {
        if (x <= 0.0) return from_bits(x == 0.0 ? 0xFFF0000000000000LL : 0x7FF8000000000000LL);
        if (u < 2.2250738585072014e-308) {
            u *= 18014398509481984.0;
            power = -54;
        }
    }
    if (plain) {
        carry = 0.0;
        f = x;
    } else {
        long long bits = bits_of(u) + 0x00095F6200000000LL;
        power += (bits >> 52) - 1023;
        bits = (bits & 0x000FFFFFFFFFFFFFLL) + 0x3FE6A09E00000000LL;
        f = from_bits(bits) - 1.0;
    }

    const double half = 0.5 * f * f;
    const double s = f / (2.0 + f);
    const double z = s * s;
    const double w = z * z;
    const double even = w * (3.999999999940941908e-01
        + w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01));
    const double odd = z * (6.666666666666735130e-01 + w * (2.857142874366239149e-01
        + w * (1.818357216161805012e-01 + w * 1.479819860511658591e-01)));
    const double rest = odd + even;
    const double k = (double)power;
    if (kind == M_LOG || kind == M_LOG1P) {
        const double low = k * 1.90821492927058770002e-10 + carry;
        return s * (half + rest) + low - half + f + k * 6.93147180369123816490e-01;
    }

    const double high = from_bits(bits_of(f - half) & -0x100000000LL);
    const double low = f - high - half + s * (half + rest);
    double y, a, b;
    if (kind == M_LOG2) {
        y = k;
        a = high * 1.44269504072144627571e+00;
        b = (low + high) * 1.67517131648865118353e-10 + low * 1.44269504072144627571e+00;
    } else {
        y = k * 3.01029995663611771306e-01;
        a = high * 4.34294481878168880939e-01;
        b = k * 3.69423907715893078616e-13 + (low + high) * 2.50829467116452752298e-11;
        b = b + low * 4.34294481878168880939e-01;
    }
    const double total = y + a;
    return b + ((y - total) + a) + total;
}

__device__ __noinline__ double elementary_exp(double x) {
    if (x != x) return x;
    if (x > 709.782712893383973096) return from_bits(0x7FF0000000000000LL);
    if (x < -745.13321910194110842) return 0.0;
    const long long k = (long long)(1.44269504088896338700e+00 * x + (x >= 0 ? 0.5 : -0.5));
    const double high = x - (double)k * 6.93147180369123816490e-01;
    const double low = (double)k * 1.90821492927058770002e-10;
    const double r = high - low;
    const double z = r * r;
    const double c = r - z * (1.66666666666666019037e-01 + z * (-2.77777777770155933842e-03
        + z * (6.61375632143793436117e-05
        + z * (-1.65339022054652515390e-06 + z * 4.13813679705723846039e-08))));
    double y = 1.0 + (r * c / (2.0 - c) - low + high);
    const long long first = k >> 1, second = k - first;
    y *= from_bits((first + 1023) << 52);
    return y * from_bits((second + 1023) << 52);
}

__device__ __forceinline__ double top_of(double x) {
    return from_bits(bits_of(x) & -0x100000000LL);
}

__device__ __noinline__ int elementary_far_angle(double size, double *y_out, double *tail_out) {
    static const unsigned int words[] = TWO_OVER_PI;
    typedef unsigned long long u64;
    const u64 low32 = 0xFFFFFFFFULL;
    const long long bits = bits_of(size);
    const int at = (int)(bits >> 52) - 1075 + 62;
    const u64 digits = (bits & 0xFFFFFFFFFFFFFLL) | 0x10000000000000LL;
    const u64 low = digits & low32, high = digits >> 32;
    const int word = at >> 5, shift = at & 31;
    u64 a = 0, b = 0, c = 0, carry = 0, before = 0, before2 = 0;
    for (int i = 5; i >= 0; --i) {
        u64 part = (u64)words[word + i] << 32 | words[word + i + 1];
        part = part >> (32 - shift) & low32;
        const u64 total = carry + (part * low & low32) + (before * high & low32)
            + (before * low >> 32) + (before2 * high >> 32);
        carry = total >> 32;
        c = c >> 32 | b << 32;
        b = b >> 32 | a << 32;
        a = a >> 32 | total << 32;
        before2 = before;
        before = part;
    }
    int quarter = (int)(a >> 62);
    a = a << 2 | b >> 62;
    b = b << 2 | c >> 62;
    c <<= 2;
    const bool negative = (long long)a < 0;
    if (negative) {
        quarter += 1;
        c = 0 - c;
        b = ~b + (c == 0);
        a = ~a + (b == 0 && c == 0);
    }
    const u64 limbs[3] = {a, b, c};
    const double scale = 2.3283064365386962890625e-10;
    double y = 0.0, tail = 0.0, unit = scale;
    for (int i = 0; i < 6; ++i) {
        const u64 limb = i & 1 ? limbs[i >> 1] & low32 : limbs[i >> 1] >> 32;
        const double piece = (double)limb * unit;
        const double total = y + piece;
        tail += piece - (total - y);
        y = total;
        unit *= scale;
    }
    const double front = from_bits(bits_of(y) & -0x8000000LL);
    const double first = front * 1.5707963109016418;
    double second = front * 1.5893254773528196e-08;
    second = second + (y - front) * 1.5707963267948966 + tail * 1.5707963267948966;
    y = first + second;
    tail = (first - y) + second;
    *y_out = negative ? -y : y;
    *tail_out = negative ? -tail : tail;
    return quarter;
}

__device__ __noinline__ double elementary_wave(int kind, double x) {
    const double size = fabs(x);
    if (!(size < from_bits(0x7FF0000000000000LL))) return from_bits(0x7FF8000000000000LL);
    double y, tail;
    int quarter;
    if (size < 1647099.0) {
        const double times = rint(size * 6.36619772367581382433e-01);
        quarter = (int)times;
        double rest = size - times * 1.57079632673412561417e+00;
        double lost = times * 6.07710050650619224932e-11;
        y = rest - lost;
        long long gone = (bits_of(size) >> 52) - (bits_of(y) >> 52 & 0x7FF);
        if (gone > 16) {
            double before = rest;
            lost = times * 6.07710050630396597660e-11;
            rest = before - lost;
            lost = times * 2.02226624879595063154e-21 - ((before - rest) - lost);
            y = rest - lost;
            gone = (bits_of(size) >> 52) - (bits_of(y) >> 52 & 0x7FF);
            if (gone > 49) {
                before = rest;
                lost = times * 2.02226624871116645580e-21;
                rest = before - lost;
                lost = times * 8.47842766036889956997e-32 - ((before - rest) - lost);
                y = rest - lost;
            }
        }
        tail = (rest - y) - lost;
    } else {
        quarter = elementary_far_angle(size, &y, &tail);
    }

    quarter += kind == M_COS;
    const double z = y * y;
    const double w = z * z;
    double answer;
    if (quarter & 1) {
        const double r = z * (4.16666666666666019037e-02
            + z * (-1.38888888888741095749e-03 + z * 2.48015872894767294178e-05))
            + w * w * (-2.75573143513906633035e-07
            + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11));
        const double half = 0.5 * z;
        const double near = 1.0 - half;
        answer = near + (((1.0 - near) - half) + (z * r - y * tail));
    } else {
        const double r = 8.33333333332248946124e-03
            + z * (-1.98412698298579493134e-04 + z * 2.75573137070700676789e-06)
            + z * w * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10);
        const double v = z * y;
        answer = y - ((z * (0.5 * tail - v * r) - tail) - v * -1.66666666666666324348e-01);
    }
    if (quarter & 2) answer = -answer;
    return kind == M_SIN && bits_of(x) < 0 ? -answer : answer;
}

__device__ __noinline__ double elementary_power(double x, double y) {
    const double infinity = from_bits(0x7FF0000000000000LL);
    const double nothing = from_bits(0x7FF8000000000000LL);
    if (y == 0.0 || x == 1.0) return 1.0;
    if (x != x || y != y) return nothing;
    if (y == 1.0) return x;
    if (y == -1.0) return 1.0 / x;
    if (y == 2.0) return x * x;
    if (y == 0.5 && bits_of(x) >= 0) return sqrt(x);
    double size = fabs(x);
    const double reach = fabs(y);
    if (reach == infinity) {
        if (size == 1.0) return 1.0;
        return (size > 1.0) == (y > 0) ? infinity : 0.0;
    }
    const bool whole = floor(reach) == reach;
    const bool odd = whole && reach < 9007199254740992.0 && ((long long)reach & 1);
    const double sign = odd && bits_of(x) < 0 ? -1.0 : 1.0;
    if (x < 0 && !whole && size != infinity) return nothing;
    if (size == 0.0 || size == infinity || size == 1.0) return sign * (y > 0 ? size : 1.0 / size);

    const bool grows = (size > 1.0) == (y > 0);
    double t1, t2, t, u, v, w, r, z, p_h, p_l;
    if (reach > 2147483648.0) {
        const long long head = bits_of(size) >> 32;
        if (reach > 18446744073709551616.0 || head < 0x3FEFFFFF || head > 0x3FF00000)
            return sign * (grows ? infinity : 0.0);
        t = size - 1.0;
        w = (t * t) * (0.5 - t * (0.3333333333333333333333 - t * 0.25));
        u = 1.44269502162933349609e+00 * top_of(t);
        v = 1.44269502162933349609e+00 * (t - top_of(t));
        v = v + (t * 1.92596299112661746887e-08 - w * 1.44269504088896338700e+00);
        t1 = top_of(u + v);
        t2 = v - (t1 - u);
    } else {
        long long power = 0;
        if (size < 2.2250738585072014e-308) {
            size *= 9007199254740992.0;
            power = -53;
        }
        long long bits = bits_of(size);
        power += (bits >> 52) - 1023;
        long long head = bits >> 32 & 0xFFFFF;
        const bool middle = 0x3988E < head && head < 0xBB67A;
        const double base = middle ? 1.5 : 1.0;
        const double base_h = middle ? 5.84962487220764160156e-01 : 0.0;
        const double base_l = middle ? 1.35003920212974897128e-08 : 0.0;
        bits = (bits & 0xFFFFFFFFFFFFFLL) | 0x3FF0000000000000LL;
        if (head >= 0xBB67A) {
            power += 1;
            bits -= 0x10000000000000LL;
        }
        size = from_bits(bits);
        u = size - base;
        v = 1.0 / (size + base);
        const double s = u * v;
        const double s_h = top_of(s);
        head = ((bits >> 33) | 0x20000000) + 0x80000 + ((long long)middle << 18);
        double t_h = from_bits(head << 32);
        double t_l = size - (t_h - base);
        const double s_l = v * ((u - s_h * t_h) - s_h * t_l);
        double s2 = s * s;
        r = 5.99999999999994648725e-01 + s2 * (4.28571428578550184252e-01
            + s2 * (3.33333329818377432918e-01 + s2 * (2.72728123808534006489e-01
            + s2 * (2.30660745775561754067e-01 + s2 * 2.06975017800338417784e-01))));
        r = s2 * s2 * r;
        r += s_l * (s_h + s);
        s2 = s_h * s_h;
        t_h = top_of(3.0 + s2 + r);
        t_l = r - ((t_h - 3.0) - s2);
        u = s_h * t_h;
        v = s_l * t_h + t_l * s;
        p_h = top_of(u + v);
        p_l = v - (p_h - u);
        const double z_h = 9.61796700954437255859e-01 * p_h;
        const double z_l = -7.02846165095275826516e-09 * p_h + p_l * 9.61796693925975554329e-01
            + base_l;
        t = (double)power;
        t1 = top_of(((z_h + z_l) + base_h) + t);
        t2 = z_l - (((t1 - t) - base_h) - z_h);
    }

    const double front = top_of(y);
    p_l = (y - front) * t1 + y * t2;
    p_h = front * t1;
    z = p_l + p_h;
    if (z >= 1024.0 && (z > 1024.0 || p_l + 8.0085662595372944372e-17 > z - p_h))
        return sign * infinity;
    if (z <= -1075.0 && (z < -1075.0 || p_l <= z - p_h)) return sign * 0.0;
    const long long k = (long long)(z + (z >= 0 ? 0.5 : -0.5));
    p_h -= (double)k;
    t = top_of(p_l + p_h);
    u = t * 6.93147182464599609375e-01;
    v = (p_l - (t - p_h)) * 6.93147180559945286227e-01 + t * -1.90465429995776804525e-09;
    z = u + v;
    w = v - (z - u);
    t = z * z;
    t1 = z - t * (1.66666666666666019037e-01 + t * (-2.77777777770155933842e-03
        + t * (6.61375632143793436117e-05
        + t * (-1.65339022054652515390e-06 + t * 4.13813679705723846039e-08))));
    r = (z * t1) / (t1 - 2.0) - (w + z * w);
    z = 1.0 - (r - z);
    const long long first = k >> 1;
    z *= from_bits((first + 1023) << 52);
    return sign * (z * from_bits((k - first + 1023) << 52));
}

__device__ __noinline__ double elementary_remainder(double x, double divisor) {
    double rest = fmod(x, divisor);
    if (rest == 0) return copysign(0.0, divisor);
    return (rest < 0) != (divisor < 0) ? rest + divisor : rest;
}

// other는 반올림할 자리(100이면 소수 둘째 자리), 나누는 수, 지수다. 다른 함수는 보지 않는다.
__device__ __forceinline__ double elementary(int kind, double x, double other) {
    switch (kind) {
        case M_ABS: return fabs(x);
        case M_SQRT: return sqrt(x);
        case M_FLOOR: return floor(x);
        case M_CEIL: return ceil(x);
        case M_ROUND: {
            const double scaled = x * other;
            return fabs(scaled) < 4503599627370496.0 ? rint(scaled) / other : x;
        }
        case M_EXP: return elementary_exp(x);
        case M_SIN: case M_COS: return elementary_wave(kind, x);
        case M_REMAINDER: return elementary_remainder(x, other);
        case M_POWER: return elementary_power(x, other);
        default: return elementary_log(kind, x);
    }
}
"""
)
