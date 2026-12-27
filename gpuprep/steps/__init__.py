"""데이터가 거쳐 가는 단계.

모든 단계는 청크(Arrow RecordBatch)를 차례로 받아 차례로 내보낸다. 청크 하나만 보고
끝낼 수 있는지, 끝까지 모아야 하는지는 각 단계만 알고 실행하는 쪽은 몰라도 된다.
받은 청크가 비어 있어도 열 구성을 알 수 있도록 결과를 하나 이상 내보낸다.
"""

from gpuprep.steps.blocks import Blocks
from gpuprep.steps.group_by import GroupBy
from gpuprep.steps.holder import Holder
from gpuprep.steps.join import Append, Join
from gpuprep.steps.remember import Remember
from gpuprep.steps.row_by_row import (
    Explode,
    Filter,
    Head,
    NumberRows,
    Select,
    WithColumns,
)
from gpuprep.steps.sort import Sort

__all__ = [
    "Append",
    "Blocks",
    "Explode",
    "Filter",
    "GroupBy",
    "Head",
    "Holder",
    "Join",
    "NumberRows",
    "Remember",
    "Select",
    "Sort",
    "WithColumns",
]
