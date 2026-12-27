"""planted_bugs.py의 목록이 지금 코드와 맞는지. 버그를 넣어 보는 일은 오래 걸려 따로 돌린다."""

import ast

import pytest
from planted_bugs import BUGS, ROOT


@pytest.mark.parametrize("bug", BUGS, ids=lambda bug: bug.what)
def test_the_right_code_is_there_once(bug):
    source = (ROOT / "gpuprep" / bug.file).read_text(encoding="utf-8")
    assert source.count(bug.right) == 1
    assert all((ROOT / "tests" / name.split("::", 1)[0]).exists() for name in bug.tests)
    # 문법이 틀리면 무슨 테스트든 실패해서, 잡은 것처럼 보인다.
    ast.parse(source.replace(bug.right, bug.wrong))
