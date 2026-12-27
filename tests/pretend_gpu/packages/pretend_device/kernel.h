// CUDA 커널을 g++로 컴파일할 수 있게 하는 앞머리. framework의 커널이 쓰는 것만 있다.
// 새 CUDA 함수를 쓰면 컴파일 오류가 나므로, 뜻을 CUDA 문서에서 확인하고 여기에 더한다.
#include <type_traits>
#include <utility>

#define __global__
#define __device__ static
#define __constant__ static
#define __forceinline__ inline
#define __noinline__

struct ThreadPlace { int x, y, z; };
extern "C" { ThreadPlace threadIdx, blockIdx, blockDim, gridDim; }

// 비트 다루기. CUDA의 __clzll(0)은 64이고 g++의 것은 정해져 있지 않다.
static inline int __clz(unsigned x) { return x ? __builtin_clz(x) : 32; }
static inline int __clzll(unsigned long long x) { return x ? __builtin_clzll(x) : 64; }
static inline int __ffs(int x) { return __builtin_ffs(x); }
static inline int __ffsll(long long x) { return __builtin_ffsll(x); }
static inline int __popc(unsigned x) { return __builtin_popcount(x); }
static inline int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
static inline unsigned long long __umul64hi(unsigned long long a, unsigned long long b) {
    return (unsigned long long)(((unsigned __int128)a * b) >> 64);
}
static inline long long __mul64hi(long long a, long long b) {
    return (long long)(((__int128)a * b) >> 64);
}

// 스레드가 차례로 돌아서 그냥 계산하면 된다. 진짜처럼 정해진 자료형만 받는다.
#define ATOMICS(T) \
    static inline T atomicAdd(T *at, T value) { T old = *at; *at = old + value; return old; } \
    static inline T atomicMin(T *at, T value) { T old = *at; if (value < old) *at = value; return old; } \
    static inline T atomicMax(T *at, T value) { T old = *at; if (value > old) *at = value; return old; } \
    static inline T atomicOr(T *at, T value) { T old = *at; *at = old | value; return old; } \
    static inline T atomicExch(T *at, T value) { T old = *at; *at = value; return old; } \
    static inline T atomicCAS(T *at, T expected, T value) { \
        T old = *at; if (old == expected) *at = value; return old; }
ATOMICS(int) ATOMICS(unsigned) ATOMICS(long long) ATOMICS(unsigned long long)

#define EACH_NUMBER(T) \
    static inline T min(T a, T b) { return b < a ? b : a; } \
    static inline T max(T a, T b) { return a < b ? b : a; }
EACH_NUMBER(int) EACH_NUMBER(unsigned) EACH_NUMBER(long long) EACH_NUMBER(unsigned long long)
static inline int abs(int x) { return x < 0 ? -x : x; }
static inline long long abs(long long x) { return x < 0 ? -x : x; }

// 답이 하나로 정해져 있는 함수만 둔다. exp나 sin은 CUDA와 g++의 끝자리가 달라서 흉내 낼 수 없다.
static inline long long __double_as_longlong(double x) {
    long long bits;
    __builtin_memcpy(&bits, &x, 8);
    return bits;
}
static inline double __longlong_as_double(long long bits) {
    double x;
    __builtin_memcpy(&x, &bits, 8);
    return x;
}
static inline double fabs(double x) { return __builtin_fabs(x); }
static inline double sqrt(double x) { return __builtin_sqrt(x); }
static inline double rint(double x) { return __builtin_rint(x); }
static inline double floor(double x) { return __builtin_floor(x); }
static inline double ceil(double x) { return __builtin_ceil(x); }
static inline double trunc(double x) { return __builtin_trunc(x); }
static inline double ldexp(double x, int by) { return __builtin_ldexp(x, by); }
static inline double fmod(double x, double y) { return __builtin_fmod(x, y); }
static inline double copysign(double x, double y) { return __builtin_copysign(x, y); }
static inline double fmin(double x, double y) { return __builtin_fmin(x, y); }
static inline double fmax(double x, double y) { return __builtin_fmax(x, y); }
static inline bool isnan(double x) { return x != x; }
static inline bool isinf(double x) { return __builtin_isinf(x); }
static inline bool isfinite(double x) { return __builtin_isfinite(x); }

// CuPy는 -ftz=true로 컴파일한다(cupy/cuda/compiler.py). float32의 계산은 재료와 결과가 2^-126보다
// 작으면 0으로 버린다. 읽고 쓰거나 비트를 옮기는 것은 버리지 않고, float64도 버리지 않는다.
struct Float {
    float kept;
    Float() = default;
    Float(const Float &) = default;
    Float &operator=(const Float &) = default;
    static float flush(float x) {
        return __builtin_fabsf(x) < 1.1754943508222875e-38f ? __builtin_copysignf(0.0f, x) : x;
    }
    template <class T, class = std::enable_if_t<std::is_arithmetic_v<T>>>
    Float(T x) : kept(std::is_same_v<T, float> ? (float)x : flush((float)x)) {}
    // C++처럼 double로는 저절로 바뀐다. 그 밖의 것까지 저절로 바뀌면 (조건 ? x : 0.0f)가 모호해진다.
    template <class T, std::enable_if_t<std::is_same_v<T, double>, int> = 0>
    operator T() const { return (double)flush(kept); }
    template <class T,
              std::enable_if_t<std::is_arithmetic_v<T> && !std::is_same_v<T, double>, int> = 0>
    explicit operator T() const { return (T)flush(kept); }
    Float operator-() const { Float out; out.kept = -flush(kept); return out; }
    Float operator+() const { return *this; }
};
static Float flushed(float x) { Float out; out.kept = Float::flush(x); return out; }

// float끼리와 float와 정수의 계산은 float, float64가 끼면 float64다. C++의 규칙과 같다.
template <class A, class B>
using Mixed = std::enable_if_t<
    (std::is_same_v<A, Float> || std::is_same_v<B, Float>) &&
        (std::is_same_v<A, Float> || std::is_arithmetic_v<A>) &&
        (std::is_same_v<B, Float> || std::is_arithmetic_v<B>),
    std::conditional_t<std::is_same_v<A, double> || std::is_same_v<B, double>, double, Float>>;
template <class T> static float ready(T x) {
    if constexpr (std::is_same_v<T, Float>) return Float::flush(x.kept); else return Float::flush((float)x);
}
template <class T> static double wide(T x) {
    if constexpr (std::is_same_v<T, Float>) return (double)Float::flush(x.kept); else return (double)x;
}
#define FLOAT_ARITHMETIC(SIGN) \
    template <class A, class B> static Mixed<A, B> operator SIGN(A a, B b) { \
        if constexpr (std::is_same_v<Mixed<A, B>, double>) return wide(a) SIGN wide(b); \
        else return flushed(ready(a) SIGN ready(b)); \
    } \
    template <class B> static Float &operator SIGN##=(Float &a, B b) { return a = Float(a SIGN b); }
FLOAT_ARITHMETIC(+) FLOAT_ARITHMETIC(-) FLOAT_ARITHMETIC(*) FLOAT_ARITHMETIC(/)
#define FLOAT_COMPARE(SIGN) \
    template <class A, class B, class = Mixed<A, B>> static bool operator SIGN(A a, B b) { \
        if constexpr (std::is_same_v<Mixed<A, B>, double>) return wide(a) SIGN wide(b); \
        else return ready(a) SIGN ready(b); \
    }
FLOAT_COMPARE(<) FLOAT_COMPARE(<=) FLOAT_COMPARE(>) FLOAT_COMPARE(>=)
FLOAT_COMPARE(==) FLOAT_COMPARE(!=)
static inline Float fabsf(Float x) { return flushed(__builtin_fabsf(x.kept)); }
static inline Float sqrtf(Float x) { return flushed(__builtin_sqrtf(Float::flush(x.kept))); }
static inline bool isnan(Float x) { return x.kept != x.kept; }
static inline bool isinf(Float x) { return __builtin_isinf(x.kept); }
static inline bool isfinite(Float x) { return __builtin_isfinite(x.kept); }
// 자리가 16의 배수여야 하는지는 할당의 시작이 맞춰져 있을 때(PRETEND_GPU_WALL=front)만 볼 수 있다.
#ifdef STARTS_ARE_ALIGNED
struct alignas(16) Float4 { Float x, y, z, w; };
#else
struct Float4 { Float x, y, z, w; };
#endif
#define float Float
#define float4 Float4

// 커널이 무엇을 받는지. 진짜 GPU는 넘긴 값의 바이트를 그대로 옮기기만 해서, 수나 크기가 달라도 조용히
// 틀린다. 그래서 파이썬이 이것을 보고 미리 견준다.
struct Argument { char kind; int size; char inner; int inner_size; };
template <class T> constexpr char kind_of() {
    using U = std::remove_cv_t<T>;
    if (std::is_pointer_v<U>) return 'p';
    if (std::is_void_v<U>) return 'v';
    if (std::is_same_v<U, Float> || std::is_floating_point_v<U>) return 'f';
    return std::is_integral_v<U> || std::is_enum_v<U> ? 'i' : 's';
}
template <class T> constexpr int size_of() {
    if constexpr (std::is_void_v<T>) return 0; else return (int)sizeof(T);
}
template <class T> constexpr Argument describe() {
    using Inner = std::remove_pointer_t<T>;
    return {kind_of<T>(), size_of<T>(), kind_of<Inner>(), size_of<Inner>()};
}
template <class F> struct Launcher;
template <class... A> struct Launcher<void(A...)> {
    static inline const Argument arguments[] = {describe<A>()..., {0, 0, 0, 0}};
    template <void (*KERNEL)(A...)>
    static void each(long long blocks, int block, int order, A... a) {
        const unsigned long long total = (unsigned long long)blocks * block;
        // 섞을 때는 total과 공약수가 없는 걸음으로 건너뛴다. 그러면 모든 스레드를 한 번씩 지난다.
        unsigned long long step = 0x9E3779B97F4A7C15ull % (total ? total : 1) | 1;
        for (unsigned long long x = step, y = total; order == 2 && total > 2;) {
            while (y) { const unsigned long long rest = x % y; x = y; y = rest; }
            if (x == 1) break;
            step += 2; x = step; y = total;
        }
        step %= total ? total : 1;
        blockDim = {block, 1, 1};
        gridDim = {(int)blocks, 1, 1};
        unsigned long long at = order == 1 ? total - 1 : 0;
        for (unsigned long long k = 0; k < total; ++k) {
            blockIdx.x = (int)(at / block);
            threadIdx.x = (int)(at % block);
            KERNEL(a...);
            if (order == 0) ++at;
            else if (order == 1) --at;
            else if ((at += step) >= total) at -= total;
        }
    }
    template <void (*KERNEL)(A...), std::size_t... I>
    static void unpack(void **given, long long blocks, int block, int order,
                       std::index_sequence<I...>) {
        each<KERNEL>(blocks, block, order, *(std::remove_cv_t<A> *)given[I]...);
    }
    template <void (*KERNEL)(A...)>
    static void run(void **given, long long blocks, int block, int order) {
        unpack<KERNEL>(given, blocks, block, order, std::index_sequence_for<A...>{});
    }
};
