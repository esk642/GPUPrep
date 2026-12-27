"""FASTQ의 해석. gpu.py와 같은 계산이고, 규칙을 바꿀 때는 함께 고친다."""

import numpy as np
import pyarrow as pa
from numba import njit

from gpuprep.text import gathered
from gpuprep.threads import over_rows

SCHEMA = pa.schema(
    [
        ("name", pa.string()),  # 첫 줄에서 @ 뒤부터 첫 빈칸 앞까지
        ("description", pa.string()),  # 그 빈칸 뒤. 빈칸이 없으면 빈 값
        ("sequence", pa.string()),
        ("quality", pa.string()),
        ("mean_quality", pa.float64()),  # 서열이 비어 있으면 빈 값
    ]
)
TEXTS = SCHEMA.names[:4]


class Decoder:
    def __init__(self, schema):
        self._schema = schema

    def decode(self, data, places):
        rows, names = len(places), self._schema.names
        start, size = np.empty((2, len(TEXTS), rows), np.int64)
        total = np.zeros(rows, np.int64)
        wants_mean = "mean_quality" in names

        def work(first, last):
            _decode(
                *(data, places[first:last], start[:, first:last], size[:, first:last]),
                *(total[first:last], wants_mean),
            )

        over_rows(work, rows, len(data) if wants_mean else 64 * rows)
        columns = []
        for name in names:
            if name == "mean_quality":
                length = size[TEXTS.index("quality")]
                mean = total / np.maximum(length, 1)
                columns.append(pa.array(mean, mask=length == 0))
                continue
            i = TEXTS.index(name)
            known = size[i] >= 0
            columns.append(gathered(data, start[i], np.maximum(size[i], 0), known))
        return pa.record_batch(columns, schema=self._schema)


@njit(inline="always")
def trimmed(data, begin, end):
    """줄이 \\r\\n으로 끝났으면 \\r 앞까지."""
    return end - 1 if end > begin and data[end - 1] == 13 else end


@njit(cache=True, nogil=True)
def _decode(data, places, start, size, total, wants_mean):
    for row in range(len(places)):
        begin = places[row, 0] + 1
        end = trimmed(data, begin, places[row, 1])
        gap = begin
        while gap < end and data[gap] != 32 and data[gap] != 9:
            gap += 1
        start[0, row], size[0, row] = begin, gap - begin
        start[1, row], size[1, row] = gap + 1, end - gap - 1  # 빈칸이 없으면 -1이고 빈 값이다.
        for i, line in ((2, 1), (3, 3)):
            begin = places[row, line] + 1
            start[i, row], size[i, row] = begin, trimmed(data, begin, places[row, line + 1]) - begin
        if wants_mean:
            found = np.int64(0)
            for at in range(begin, begin + size[3, row]):
                found += data[at]
            total[row] = found - 33 * size[3, row]
