"""직접 만든 CUDA 코드를 준비하고 실행하는 도구. 형식마다 쓰는 코드는 formats/에 있다."""

import cupy as cp
import numpy as np

from gpuprep.errors import GpuError

BLOCK = 256

# 모든 커널의 앞에 붙는다.
COMMON = r"""
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;
#define THREAD ((i64)blockIdx.x * blockDim.x + threadIdx.x)

// starts에서 at이 들어 있는 칸. starts는 0부터 시작해 줄지 않는 count + 1개의 경계다.
__device__ i64 find(const i64* starts, i64 count, i64 at) {
    i64 low = 0, high = count;
    while (high - low > 1) {
        const i64 middle = (low + high) / 2;
        if (starts[middle] <= at) low = middle; else high = middle;
    }
    return low;
}
"""

# CuPy는 커널을 항상 "아주 작은 float32는 0으로 버리는" 설정으로 컴파일한다. CPU는 버리지 않으므로
# float32와 float64 사이는 정수 계산으로 옮긴다. 2^-149는 float32로 나타낼 수 있는 가장 작은 값이다.
FLOAT32 = r"""
__device__ double widen(unsigned int bits) {
    if (bits & 0x7F800000) return (double)*(const float *)&bits;
    const double size = (double)(bits & 0x7FFFFF) * 1.401298464324817e-45;
    return bits >> 31 ? -size : size;
}
__device__ unsigned int narrow(double value) {
    if (value == 0 || !(fabs(value) < 1.1754943508222875e-38)) {
        const float same = (float)value;
        return *(const unsigned int *)&same;
    }
    const unsigned int size = (unsigned int)rint(fabs(value) / 1.401298464324817e-45);
    return size | (value < 0 ? 0x80000000u : 0);
}
"""
PINNED_STEP = 4 * 1024 * 1024


class Kernels:
    """처음 쓸 때 컴파일한다. CuPy가 결과를 디스크에 남겨서 다음 실행부터는 바로 뜬다."""

    def __init__(self, code):
        self._code = COMMON + code
        self._module = None

    def __getitem__(self, name):
        if self._module is None:
            try:
                # 곱셈과 덧셈을 합쳐 계산하면 반올림이 한 번 줄어 CPU와 끝자리가 달라진다.
                self._module = cp.RawModule(code=self._code, options=("-fmad=false",))
                self._module.get_function(name)
            except Exception as error:
                self._module = None
                raise GpuError(
                    f"GPU 코드를 준비하지 못했습니다: {error}\n"
                    'write(..., device="cpu")로 바꾸면 CPU로 처리합니다.'
                ) from error
        return self._module.get_function(name)


def launch(kernel, threads, *arguments):
    """GPU 스레드를 threads개 이상 띄운다. 남는 스레드는 커널이 스스로 끝내야 한다."""
    if threads:
        kernel(((threads + BLOCK - 1) // BLOCK,), (BLOCK,), arguments)


class PinnedMemory:
    """GPU로 바로 보낼 수 있게 자리가 고정된 메모리."""

    def __init__(self):
        self._pool = cp.cuda.PinnedMemoryPool()

    def allocate(self, size):
        # 새로 잡는 데 64MB에 20ms 넘게 걸린다. 청크마다 크기가 조금씩 달라도 다시 쓸 수
        # 있도록 크기를 맞춘다.
        whole = max(size + PINNED_STEP - 1, PINNED_STEP) // PINNED_STEP * PINNED_STEP
        return np.frombuffer(self._pool.malloc(whole), np.uint8, size)

    def close(self):
        self._pool.free_all_blocks()
