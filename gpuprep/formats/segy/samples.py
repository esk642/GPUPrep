"""SEG-Y의 표본을 숫자로. gpu.py와 같은 계산이고, 규칙을 바꿀 때는 함께 고친다."""

import numpy as np
from numba import njit

from gpuprep.threads import over_rows

IBM = 1

# 표본의 형식 번호 → 바이트 순서를 뺀 NumPy 자료형. IBM 소수는 float32로 바꾼다.
FORMATS = {
    IBM: "f4",
    2: "i4",
    3: "i2",
    5: "f4",
    6: "f8",
    8: "i1",
    10: "u4",
    11: "u2",
    16: "u1",
}


def read_samples(data, stride, at, count, rows, code, big_endian):
    """(행, 표본) 모양의 배열. 표본은 행마다 at번째 바이트부터 count개다."""
    kind = FORMATS[code]
    out = np.empty((rows, count), kind)
    if not rows:
        return out
    order = ">" if big_endian else "<"
    written = np.ndarray(
        (rows, count),
        order + ("u4" if code == IBM else kind),
        data,
        at,
        (stride, np.dtype(kind).itemsize),
    )

    def work(first, last):
        if code != IBM:
            out[first:last] = written[first:last]
            return
        bits = out[first:last].view(np.uint32)
        bits[:] = written[first:last]
        _from_ibm(bits.reshape(-1))

    over_rows(work, rows, out.nbytes)
    return out


@njit(cache=True, nogil=True)
def _from_ibm(bits):
    """IBM 소수의 비트를 IEEE float32의 비트로 바꿔 쓴다.

    IBM 소수는 부호 1비트, 16의 제곱 7비트, 1보다 작은 수 24비트다. float32의 범위 안이면 정확히
    같은 값이 되고, 너무 크면 무한대, 너무 작으면 가장 가까운 값이 된다.
    """
    for i in range(len(bits)):
        value = np.int64(bits[i])
        sign, fraction = value & 0x80000000, value & 0xFFFFFF
        if not fraction:
            bits[i] = sign
            continue
        exponent = 4 * (value >> 24 & 0x7F) - 130
        while not fraction & 0x800000:
            fraction <<= 1
            exponent -= 1
        if exponent >= 255:
            bits[i] = sign | 0x7F800000
        elif exponent > 0:
            bits[i] = sign | exponent << 23 | fraction & 0x7FFFFF
        else:
            # float32로는 자릿수가 모자란 작은 수다. 가운데면 짝수 쪽으로 반올림한다.
            lost = min(1 - exponent, 25)
            kept, rest, half = fraction >> lost, fraction & (1 << lost) - 1, 1 << (lost - 1)
            bits[i] = sign | kept + (rest > half or rest == half and kept & 1)
