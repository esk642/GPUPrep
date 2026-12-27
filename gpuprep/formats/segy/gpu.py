"""samples.py와 같은 계산. 규칙을 바꿀 때는 함께 고친다."""

import cupy as cp
import numpy as np

from gpuprep.formats.segy.samples import FORMATS, IBM
from gpuprep.gpu.kernels import Kernels, launch

KERNELS = Kernels(
    r"""
__device__ u32 from_ibm(u32 value) {
    const u32 sign = value & 0x80000000u;
    u32 fraction = value & 0xFFFFFF;
    if (!fraction) return sign;
    int exponent = 4 * (int)(value >> 24 & 0x7F) - 130;
    while (!(fraction & 0x800000)) { fraction <<= 1; --exponent; }
    if (exponent >= 255) return sign | 0x7F800000u;
    if (exponent > 0) return sign | (u32)exponent << 23 | (fraction & 0x7FFFFF);
    const int lost = 1 - exponent < 25 ? 1 - exponent : 25;
    const u32 kept = fraction >> lost, rest = fraction & ((1u << lost) - 1);
    const u32 half = 1u << (lost - 1);
    return sign | (kept + (rest > half || (rest == half && (kept & 1))));
}
extern "C" __global__ void read_samples(
    const u8 *data, i64 stride, i64 at, i64 count, i64 rows, i64 size, int is_ibm, int big, u8 *out)
{
    const i64 me = THREAD;
    if (me >= count * rows) return;
    const u8 *from = data + me / count * stride + at + me % count * size;
    u64 value = 0;
    for (i64 i = 0; i < size; ++i) value |= (u64)from[big ? size - 1 - i : i] << (8 * i);
    if (is_ibm) value = from_ibm((u32)value);
    if (size == 1) out[me] = (u8)value;
    if (size == 2) ((unsigned short *)out)[me] = (unsigned short)value;
    if (size == 4) ((u32 *)out)[me] = (u32)value;
    if (size == 8) ((u64 *)out)[me] = value;
}
"""
)


def read_samples(data, stride, at, count, rows, code, big_endian):
    """(행, 바이트) 모양의 배열."""
    size = np.dtype(FORMATS[code]).itemsize
    out = cp.empty((rows, count * size), cp.uint8)
    launch(
        KERNELS["read_samples"],
        rows * count,
        *(data, *map(cp.int64, (stride, at, count, rows, size))),
        *(cp.int32(code == IBM), cp.int32(big_endian), out),
    )
    return out
