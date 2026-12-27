"""가짜 rmm. framework가 쓰는 메모리 풀과 할당자만 있다."""

from pretend_device import Memory

from rmm import mr


class DeviceBuffer:
    """지금의 풀에서 잡은 VRAM. 풀은 이것이 모두 사라질 때까지 남는다."""

    def __init__(self, *, size=0, stream=None, mr=None):
        self.size = size
        self._resource = mr or _current()
        self._memory = self._resource._take(size) if size else Memory(0)

    @property
    def ptr(self):
        return self._memory.address

    def __del__(self):
        if getattr(self, "_memory", None) and self.size:
            self._resource._give_back(self.size)


def _current():
    return mr.get_current_device_resource()
