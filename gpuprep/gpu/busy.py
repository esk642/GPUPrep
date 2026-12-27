"""GPU가 얼마나 바쁜지. 드라이버와 함께 설치되는 NVML에 묻는다."""

import ctypes
import time
from functools import cache

import cupy as cp

# NVML이 값을 새로 재는 간격보다 자주 물을 필요가 없다.
SECONDS_APART = 0.1


class Rates(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]


class Busy:
    """부르면 0~1을 준다. 알 수 없거나 물은 지 얼마 안 됐으면 None."""

    def __init__(self):
        self._asked = 0

    def __call__(self):
        now = time.perf_counter()
        if now - self._asked < SECONDS_APART:
            return None
        self._asked = now
        nvml, device = _device()
        rates = Rates()
        if device is None or nvml.nvmlDeviceGetUtilizationRates(device, ctypes.byref(rates)):
            return None
        return rates.gpu / 100


@cache
def _device():
    """지금 쓰는 GPU. 여러 장이면 CUDA와 NVML의 번호가 다를 수 있어 꽂힌 자리로 찾는다."""
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        place = cp.cuda.Device().pci_bus_id.encode()
    except Exception:
        return None, None  # 재지 못해도 처리는 할 수 있다.
    device = ctypes.c_void_p()
    if nvml.nvmlInit_v2() or nvml.nvmlDeviceGetHandleByPciBusId_v2(place, ctypes.byref(device)):
        return None, None
    return nvml, device
