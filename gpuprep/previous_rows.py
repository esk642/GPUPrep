"""같은 키를 가진 앞쪽 행을 찾는다.

행을 키끼리 모아 세우면(order) 앞 행은 바로 옆자리에 있어서, 행을 하나씩 돌지 않아도 된다.
first는 그 줄에서 새 키가 시작되는 자리가 참인 배열이다. GPU용은 gpu/previous_rows.py에 있다.
"""

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from numba import njit


def same_bits(key):
    """같은 값으로 볼 소수는 비트까지 같게 한다.

    Arrow는 비트로 견주어서 0.0과 -0.0을, 그리고 부호가 다른 NaN끼리를 다른 키로 본다. -0.4를
    반올림한 -0.0과 0.4를 반올림한 0.0이, 0/0과 파일에서 읽은 NaN이 그렇게 갈린다.
    """
    if key.type not in (pa.float32(), pa.float64()):
        return key
    key = pc.add(key, pa.scalar(0.0, key.type))
    unknown = pc.is_nan(key)
    return pc.if_else(unknown, pa.scalar(np.nan, key.type), key) if pc.any(unknown).as_py() else key


def number_keys(keys):
    """(행마다 키의 번호, 키의 수). 번호는 처음 나온 순서대로 0부터다."""
    ids, count = np.zeros(len(keys[0]), np.int64), min(len(keys[0]), 1)
    for i, key in enumerate(keys):
        encoded = same_bits(key).dictionary_encode(null_encoding="encode")
        # Arrow의 번호는 32비트다. 넓히면 둘 다 행의 수보다 작아서 곱해도 넘치지 않는다.
        more = encoded.indices.to_numpy().astype(np.int64)
        if i:
            pairs = ids * max(len(encoded.dictionary), 1) + more
            encoded = pa.array(pairs).dictionary_encode()
            more = encoded.indices.to_numpy()
        ids, count = more, len(encoded.dictionary)
    return ids, count


def line_up(keys):
    """키가 같은 행끼리 모으되 그 안에서는 원래 순서를 지킨다. (모은 순서, 새 키의 시작인지)"""
    return _line_up(*number_keys(keys))


@njit(cache=True, nogil=True)
def _line_up(ids, count):
    # 번호마다 몇 행인지 세면 정렬하지 않고도 자리를 바로 안다.
    at = np.zeros(count + 1, np.int64)
    for i in range(len(ids)):
        at[ids[i] + 1] += 1
    first = np.zeros(len(ids), np.bool_)
    for k in range(count):
        first[at[k]] = True
        at[k + 1] += at[k]
    order = np.empty(len(ids), np.int64)
    for i in range(len(ids)):
        order[at[ids[i]]] = i
        at[ids[i]] += 1
    return order, first


def previous(order, first):
    """행마다 바로 앞 행의 번호. 없으면 -1."""
    before = np.empty_like(order)
    before[1:] = order[:-1]
    before[first] = -1
    return _in_original_order(before, order)


def latest(order, first, valid):
    """행마다, 자신까지 포함해 값이 있는 가장 가까운 행의 번호. 없으면 -1."""
    has_value = valid[order]
    places = np.flatnonzero(has_value)
    if not len(places):
        return np.full_like(order, -1)
    seen = np.cumsum(has_value)
    place = places[np.maximum(seen - 1, 0)]
    begins = np.flatnonzero(first)[np.cumsum(first) - 1]
    # 앞에서 찾은 자리가 이 키의 줄보다 앞이면 다른 키의 값이다.
    found = np.where((seen > 0) & (place >= begins), order[place], -1)
    return _in_original_order(found, order)


def last_rows(order, first):
    """키마다 마지막 행의 번호."""
    begins = np.flatnonzero(first)
    ends = np.append(begins[1:], len(order)) - 1
    return order[ends] if len(order) else order


def pick(values, rows):
    return values[rows]


def _in_original_order(values, order):
    result = np.empty_like(order)
    result[order] = values
    return result
