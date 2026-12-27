"""파일의 바이트가 든 열을 푸는 일. 그림과 소리가 함께 쓴다.

행 하나가 파일 하나라서 푸는 시간이 저마다 다르고, 손상된 것이 섞여 있기 마련이다. 그것을 다루는
법은 형식과 상관없이 여기에 하나만 두고, images.py와 audio.py는 파일 하나를 푸는 법만 안다.
"""

import os
from functools import cache
from pathlib import Path

import pyarrow as pa

from gpuprep.threads import together


class Broken(Exception):
    """이 파일은 풀 수 없다. 이유를 글로 담는다."""


def each(rows, work, enough=lambda: False):
    """행마다 work를 부른다. 풀지 못한 행의 {번호: 이유}. enough가 참이 되면 거기서 멈춘다.

    rows가 iterator면 멈춘 곳부터 이어서 부를 수 있다.
    """
    problems = {}
    waiting = iter(rows)

    def run(_):
        # 미리 나누지 않고 하나씩 가져간다. 큰 파일이 한쪽에 몰리면 나머지 스레드가 논다.
        while not enough() and (row := next(waiting, None)) is not None:
            try:
                work(int(row))
            except Broken as error:
                problems[int(row)] = str(error)

    together(run, range(cores()))
    return problems


def check(problems, target):
    """풀지 못한 행이 있으면 멈춘다. 빈 값으로 두기로 했으면 그냥 지나간다."""
    if problems and not target.skip_broken:
        raise pa.ArrowInvalid(
            f"풀 수 없는 {target.WHAT} 파일이 있습니다: {problems[min(problems)]}. "
            f"{target.METHOD}(..., skip_broken=True)로 바꾸면 그런 행은 빈 값이 되고, 어느 "
            "행인지는 .is_null()로 찾을 수 있습니다"
        )


@cache
def cores():
    """쓸 수 있는 CPU 코어의 수. 코어 하나를 둘로 보이게 한 것은 하나로 센다.

    파일을 푸는 일은 코어 하나를 다 써서, 그보다 많은 스레드로 하면 오히려 느리다.
    """
    folder = Path("/sys/devices/system/cpu")
    try:
        usable = os.sched_getaffinity(0)
        files = [folder / f"cpu{i}" / "topology" / "thread_siblings_list" for i in usable]
        return len({file.read_text() for file in files})
    except (AttributeError, OSError):
        # Linux가 아니면 알 수 없다. 요즘 PC는 대개 코어마다 둘씩 보인다.
        return max((os.cpu_count() or 1) // 2, 1)
