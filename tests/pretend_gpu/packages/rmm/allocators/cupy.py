"""가짜 rmm.allocators.cupy. 이것을 cupy에 주면 cupy도 rmm의 풀을 쓴다."""

import cupy

import rmm


def rmm_cupy_allocator(nbytes):
    buffer = rmm.DeviceBuffer(size=nbytes)
    return cupy.cuda.MemoryPointer(buffer, buffer.ptr)
