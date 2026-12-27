"""단계가 지킬 약속. 실행하는 쪽은 여기 있는 것만 보고 모든 단계를 똑같이 다룬다."""

import copy

import pyarrow as pa

from gpuprep.unfinished import Place


class Step:
    # 표식(Mark)을 스스로 다루는지. 아니면 표식 앞까지의 행을 다 내보낸 뒤에 지나가게 해 준다.
    handles_marks = False
    # 다 읽은 뒤에야 내보내는 단계가 전체 중 얼마나 내보냈는지(0~1).
    done = 1

    def only(self, wanted):
        """뒤에서 wanted 열만 쓸 때 할 일. 아무것도 할 필요가 없으면 None이다."""
        return self

    def needs(self, wanted):
        """wanted 열을 내보내려면 앞 단계에서 받아야 하는 열."""
        return wanted

    def sides(self):
        """앞 단계에서 흘러오는 것 말고 따로 읽어야 하는 표들."""
        return ()

    def as_json(self, known):
        """글자로 두었지만 원래는 JSON이었던 열의 표시(json_text.py)가 이 단계 뒤에 어떤지."""
        return known

    def run(self, batches):
        """청크를 차례로 받아 차례로 내보낸다. 빈 청크만 받았어도 하나는 내보낸다."""
        raise NotImplementedError

    def prepared(self, ram, sides):
        """한 번의 실행에서 쓸 사본. sides는 따로 읽는 표를 꺼내 쓰는 곳(run.py)이다.

        실행하는 동안 바뀌는 것은 사본에만 담는다. 사용자는 같은 Dataset을 여러 번 저장하거나 다른
        표에 붙일 수 있다.
        """
        return copy.copy(self)

    def added_bytes(self):
        """계산하면서 행마다 새로 생기는 바이트. 그림을 풀 때처럼 아주 커질 때만 센다."""
        return 0

    def is_faster_on_cpu(self):
        return False


class Stateful(Step):
    """앞의 행을 기억하는 단계. 표식이 오면 기억하는 것을 자기 자리에 남긴다."""

    handles_marks = True
    place = Place()
    # GPU용 단계가 CPU에 일을 넘길 때 쓰는, 같은 일을 하는 CPU용 단계.
    _on_cpu = None

    def settle(self, place):
        self.place = place
        if self._on_cpu is not None:
            self._on_cpu.place = place


def in_parts(rows, at_once, work):
    """work(첫 행, 끝 행)를 at_once행씩 나눠 한 결과들.

    긴 글이 되풀이되면 Arrow의 글자 열이 담을 수 있는 2GB를 넘는다. 그러면 반으로 나눠 다시 한다.
    """
    for first in range(0, max(rows, 1), max(at_once, 1)):
        yield from _halved(first, min(first + at_once, rows), work)


def _halved(first, last, work):
    try:
        result = work(first, last)
    except pa.ArrowInvalid:
        if last - first < 2:
            raise
        middle = (first + last) // 2
        yield from _halved(first, middle, work)
        yield from _halved(middle, last, work)
        return
    yield result
