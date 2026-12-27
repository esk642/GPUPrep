"""섞는 방법 고르기. 어느 쪽이든 결과는 같다.

- 나눠 적기: 정렬과 같다. RAM에 다 못 두는 것을 디스크에 적었다가 순서의 구간마다 모아 읽는다.
- 여러 번 훑기: 섞은 순서의 앞부분에 올 행만 골라 정렬해 내보내고, 다음 부분을 위해 입력을 다시
  읽는다. 디스크에 아무것도 적지 않지만 훑을 때마다 읽고 처리하는 시간이 또 든다.

RAM에 다 들어가면 둘은 같은 일이다.
"""

import math
import os
import shutil
import tempfile
import time

from gpuprep import scramble
from gpuprep.engine import CpuEngine
from gpuprep.expr import col
from gpuprep.ram import MB
from gpuprep.run import SideTables, load
from gpuprep.steps import Append, Filter, NumberRows, Select, Sort, WithColumns

MOST_PASSES = 16
# 이보다 작은 파일은 RAM에 들어가거나, 고르는 데 드는 시간이 아깝다.
WORTH_CHOOSING = 256 * MB
# 압축한 파일도 대개 이보다는 커지지 않는다. 더 커지면 나눠 적게 될 뿐이다.
UNPACKED_TIMES = 5
# 입력을 훑는 속도를 재려고 처리해 볼 청크의 수.
TRIED_CHUNKS = 5
# 디스크가 얼마나 빠른지 재려고 적어 볼 양.
TRIED_BYTES = 128 * MB
# 행의 크기가 고르지 않을 것까지 보아 이만큼 크게 잡는다.
SPARE = 1.15

# 다시 읽어도 같은 행이 나오고, 다시 하는 데 오래 걸리지 않는 단계들.
REPEATABLE = Filter, NumberRows, Select, WithColumns


def seeds(seed, epochs):
    """에폭마다의 seed. 첫 에폭은 shuffle(seed)와 같은 순서다."""
    return (scramble.start(seed, epoch) >> 1 if epoch else seed for epoch in range(epochs))


def passes_for(dataset, ram, folder):
    """몇 번 훑을지. 1이면 한 번 읽으면서 나눠 적는다."""
    at = _first_shuffle(dataset)
    file_size = dataset._reader.size
    if at is None or file_size < WORTH_CHOOSING or file_size * UNPACKED_TIMES < ram.room // 2:
        return 1
    size, seconds = _sampled(dataset._until(at), ram, folder)
    # 정렬은 자기 몫의 절반까지만 RAM에 둔다.
    passes = math.ceil(SPARE * size / (ram.room // 2))
    if passes < 2 or passes > MOST_PASSES:
        return 1
    if shutil.disk_usage(folder).free < SPARE * size:
        return passes
    # 적은 것은 다시 읽어야 한다.
    storing = 2 * size / _writing_speed(folder)
    return passes if (passes - 1) * seconds < storing else 1


def in_passes(dataset, passes):
    """첫 shuffle()을 passes번에 나눠 하는, 결과가 같은 Dataset."""
    at = _first_shuffle(dataset)
    if at is None or passes == 1:
        return dataset
    sort = dataset._steps[at]
    [key] = sort.keys
    before, parts = dataset._until(at), []
    for number in range(passes):
        wanted = col(key) >= number / passes
        if number + 1 < passes:
            wanted = wanted & (col(key) < (number + 1) / passes)
        parts.append(before._then(Filter(wanted))._then(sort))
    whole, *rest = parts
    for part in rest:
        whole = whole._then(Append(part))
    for step in dataset._steps[at + 1 :]:
        whole = whole._then(step)
    return whole


def _first_shuffle(dataset):
    """첫 shuffle()의 정렬이 몇 번째 단계인지. 여러 번 훑을 수 없는 일이면 None."""
    for at, step in enumerate(dataset._steps):
        if isinstance(step, Sort) and step.is_random:
            return at
        if not isinstance(step, REPEATABLE):
            return None
    return None


def _sampled(dataset, ram, folder):
    """(섞을 행들의 바이트, 한 번 훑는 시간). 맨 앞의 청크 몇 개로 어림한다."""
    nothing = SideTables({}, ram, lambda size: None)
    engine = dataset._engine(CpuEngine, ram, nothing)
    # 청크를 하나씩 다 처리했을 때의 (시각, 거기까지 읽은 양, 나온 행들의 바이트).
    seen = [(time.perf_counter(), 0, 0)]
    size = 0

    def on_read(more):
        seen.append((time.perf_counter(), seen[-1][1] + more, size))

    pieces = load(engine, on_read)
    try:
        for piece in pieces:
            if len(seen) > TRIED_CHUNKS:
                break
            size += piece.nbytes
    finally:
        pieces.close()
    # 첫 청크에는 준비하는 시간이 들어 있다. 그대로 늘려 잡으면 몇 배로 느린 줄 안다.
    began, before, _ = seen[1] if len(seen) > 2 else seen[0]
    ended, read, made = seen[-1]
    whole = dataset._reader.size
    return made * whole / max(read, 1), (ended - began) * whole / max(read - before, 1)


def _writing_speed(folder):
    """초당 몇 바이트를 적을 수 있는지. 디스크에 닿을 때까지 잰다."""
    data = os.urandom(MB)
    try:
        with tempfile.TemporaryFile(dir=folder, buffering=0) as file:
            began = time.perf_counter()
            for _ in range(TRIED_BYTES // MB):
                file.write(data)
            os.fsync(file.fileno())
            return TRIED_BYTES / (time.perf_counter() - began)
    except OSError:
        return 1  # 적을 수 없으면 여러 번 훑는 수밖에 없다.
