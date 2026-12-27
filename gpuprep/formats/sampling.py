"""자료형이 적혀 있지 않은 형식(CSV, JSONL)이 앞부분과 뒤쪽 몇 군데를 보고 자료형을 정할 때 쓴다."""

from typing import get_args, get_origin

import numpy as np
import pyarrow as pa

from gpuprep.errors import UnknownColumnError

SAMPLE_SIZE = 1024 * 1024
# 뒤쪽에서 더 보는 곳의 수와 크기. 자료형이 다른 값을 다 읽은 뒤가 아니라 미리 알기 위해서다.
PEEKS = 8
PEEK_SIZE = 128 * 1024
# 따옴표를 닫지 않은 파일은 끝까지 한 줄로 보인다. 메모리를 다 쓰기 전에 멈춘다.
LONGEST_RECORD = 1024 * 1024 * 1024

TYPES = {int: pa.int64(), float: pa.float64(), str: pa.string(), bool: pa.bool_()}
TYPE_NAMES = {
    pa.int64(): "정수",
    pa.float64(): "소수",
    pa.string(): "글자",
    pa.bool_(): "참/거짓",
}


def type_name(kind):
    return f"{type_name(kind.value_type)} 목록" if pa.types.is_list(kind) else TYPE_NAMES[kind]


def written_type(kind):
    """types=에 그 자료형을 적는 방법."""
    if pa.types.is_list(kind):
        return f"list[{written_type(kind.value_type)}]"
    return next(python.__name__ for python, arrow in TYPES.items() if arrow == kind)


def arrow_type(kind):
    """list[int] 같은 표기의 자료형. 아니면 None."""
    if get_origin(kind) is not list:
        return TYPES.get(kind) if isinstance(kind, type) else None
    inside = get_args(kind)
    items = arrow_type(inside[0]) if len(inside) == 1 else None
    return items and pa.list_(items)


def chosen_types(types, names=None, lists=False):
    """사용자가 types=로 정한 자료형. names가 있으면 그 안의 열만 정할 수 있다."""
    chosen = {}
    for name, kind in types.items():
        if names is not None and name not in names:
            raise UnknownColumnError.among(name, names)
        chosen[name] = arrow_type(kind)
        if chosen[name] is None or pa.types.is_list(chosen[name]) and not lists:
            allowed = "int, float, str, bool" + (", list[str] 같은 목록" if lists else "")
            raise ValueError(f"types에는 {allowed}만 쓸 수 있습니다: {kind!r}")
    return chosen


def innermost(kind):
    """목록이면 그 안에 든 것의 자료형."""
    return innermost(kind.value_type) if pa.types.is_list(kind) else kind


def first_lines(path, lines_end, unfinished):
    """파일의 앞부분과, 그것이 파일 전체인지. 전체가 아니면 온전한 줄까지만 담는다.

    lines_end(data)는 온전한 줄들이 끝나는 위치다. 자료형을 정하기에 모자라면 0이고, 그러면 더
    읽는다. 끝없이 긴 줄이면 unfinished(줄의 위치)가 주는 오류를 낸다.
    """
    size = SAMPLE_SIZE
    with open(path, "rb") as file:
        while True:
            file.seek(0)
            data = np.fromfile(file, np.uint8, size)
            if len(data) < size:
                return data, True
            used = lines_end(data)
            if used:
                return data[:used], False
            if size > LONGEST_RECORD:
                raise unfinished(0)
            size = min(8 * size, LONGEST_RECORD + 1)


def later_lines(path, size, seen):
    """앞의 seen바이트 뒤에서 고르게 고른 몇 군데의 온전한 줄들.

    줄바꿈이 값 안에도 들어가는 파일에는 쓸 수 없다. 어디가 줄의 끝인지 알 수 없다.
    """
    room = max(size - seen - PEEK_SIZE, 0)
    places = dict.fromkeys(seen + room * number // (PEEKS - 1) for number in range(PEEKS))
    with open(path, "rb") as file:
        for place in places:
            file.seek(place)
            lines = file.read(PEEK_SIZE)
            if file.tell() == size:
                lines += b"\n"
            yield lines[lines.find(b"\n") + 1 : lines.rfind(b"\n") + 1]
