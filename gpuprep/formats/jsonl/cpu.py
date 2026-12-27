"""줄마다 읽을 열의 값이 어디 있는지 찾는다. gpu.py와 규칙이 같으니 함께 고친다."""

import numpy as np
from numba import njit

from gpuprep.json_text import (
    DEEPEST,
    ESCAPED,
    MISSING,
    PLAIN,
    same_when_decoded,
    skip_space,
    string_end,
    value_end,
)

# 줄을 읽지 못한 까닭
FINE, BROKEN, UNKNOWN_KEY, TOO_DEEP = range(4)


@njit(cache=True, nogil=True)
def scan(data, begin, end, names, name_ends, slots, strict, start, size, kind):
    """begin부터 end까지의 줄마다, 열마다 값의 자리와 종류를 적는다.

    slots는 아는 이름마다 몇 번째로 읽을 열인지이고 읽지 않으면 -1이다. strict면 모르는 이름에서
    멈춘다. (행의 수, 멈춘 까닭, 멈춘 줄이나 이름의 위치)를 돌려준다.
    """
    inside = np.empty(DEEPEST, np.bool_)
    row = 0
    at = begin
    while at < end:
        at = skip_space(data, at, end, True)
        if at < end and data[at] == 10:
            at += 1
            continue
        if at >= end:
            break
        line = at
        for column in range(len(kind)):
            kind[column, row] = MISSING
            start[column, row] = 0
            size[column, row] = 0
        if data[at] != 123:  # {
            return row, BROKEN, line
        at = skip_space(data, at + 1, end, True)
        closed = at < end and data[at] == 125  # }
        at += closed
        expected = 0
        while not closed:
            key = at
            after, escaped = string_end(data, at, end)
            if after < 0:
                return row, BROKEN, line
            name = _find_name(data, key + 1, after - 1, escaped, names, name_ends, expected)
            if name < 0 and strict:
                return row, UNKNOWN_KEY, key
            expected = name + 1
            at = skip_space(data, after, end, True)
            if at >= end or data[at] != 58:  # :
                return row, BROKEN, line
            at = skip_space(data, at + 1, end, True)
            after, found = value_end(data, at, end, inside, True)
            if after < 0:
                return row, TOO_DEEP if found else BROKEN, line
            if name >= 0 and slots[name] >= 0:
                column = slots[name]
                quoted = found == PLAIN or found == ESCAPED
                empty = found == MISSING
                kind[column, row] = found
                start[column, row] = 0 if empty else at + quoted
                size[column, row] = 0 if empty else after - at - 2 * quoted
            at = skip_space(data, after, end, True)
            if at >= end or (data[at] != 44 and data[at] != 125):
                return row, BROKEN, line
            closed = data[at] == 125
            at += 1
            if not closed:
                at = skip_space(data, at, end, True)
        at = skip_space(data, at, end, True)
        if at < end and data[at] != 10:
            return row, BROKEN, line
        at += 1
        row += 1
    return row, FINE, 0


@njit(cache=True, nogil=True)
def _find_name(data, begin, end, escaped, names, name_ends, expected):
    """몇 번째 이름인지. 없으면 -1. 줄마다 순서가 같은 것이 보통이라 expected부터 본다."""
    count = len(name_ends) - 1
    for i in range(count):
        name = (expected + i) % count
        first, last = name_ends[name], name_ends[name + 1]
        if escaped:
            same = same_when_decoded(data, begin, end, names, first, last)
        else:
            same = end - begin == last - first
            i = 0
            while same and i < end - begin:
                same = data[begin + i] == names[first + i]
                i += 1
        if same:
            return name
    return -1


@njit(cache=True, nogil=True)
def count_lines(data, begin, end):
    found = 0
    for at in range(begin, end):
        found += data[at] == 10
    return found + 1


@njit(cache=True, nogil=True)
def next_line(data, at):
    """at이나 그 뒤에서 처음으로 줄이 시작하는 곳."""
    if at <= 0:
        return 0
    at -= 1
    while at < len(data) and data[at] != 10:
        at += 1
    return min(at + 1, len(data))


@njit(cache=True, nogil=True)
def last_line_end(data):
    for at in range(len(data) - 1, -1, -1):
        if data[at] == 10:
            return at + 1
    return 0
