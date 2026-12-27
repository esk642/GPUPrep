"""느리지만 단순한 정답 계산.

패키지의 코드를 하나도 쓰지 않는다. 같은 코드를 쓰면 같은 곳에서 함께 틀리기 때문이다. 표는
열 이름과 파이썬 목록이고, 시각은 1970년부터의 나노초, 날짜는 날수다.
"""

import math
from fractions import Fraction


class Table:
    def __init__(self, columns, rows):
        self.columns = columns
        self.rows = rows

    @property
    def values(self):
        """칸의 수."""
        return self.rows * len(self.columns)

    def take(self, places):
        """places가 None인 자리는 빈 값이 된다."""
        columns = {
            name: [None if i is None else values[i] for i in places]
            for name, values in self.columns.items()
        }
        return Table(columns, len(places))


def key_of(value):
    """묶을 때 같은 값인지. 빈 값끼리, NaN끼리, 0.0과 -0.0은 같다."""
    return ("nan",) if isinstance(value, float) and math.isnan(value) else value


def groups(table, keys):
    """키마다 행 번호들. 처음 나타난 순서다."""
    found = {}
    for row, key in enumerate(zip(*(map(key_of, table.columns[k]) for k in keys), strict=True)):
        found.setdefault(key, []).append(row)
    return list(found.values())


def previous(values, table, keys):
    result = [None] * table.rows
    for rows in groups(table, keys):
        for before, row in zip(rows, rows[1:], strict=False):
            result[row] = values[before]
    return result


def latest(values, table, keys):
    result = [None] * table.rows
    for rows in groups(table, keys):
        last = None
        for row in rows:
            last = values[row] if values[row] is not None else last
            result[row] = last
    return result


def sort(table, keys, descending):
    rows = list(range(table.rows))
    # 뒤의 키부터 차례로 정렬하면, 같은 값의 순서를 지키는 정렬이라 앞의 키가 이긴다.
    for key in reversed(keys):
        values = table.columns[key]
        nulls = [row for row in rows if values[row] is None]
        nans = [row for row in rows if values[row] is not None and values[row] != values[row]]
        rest = [row for row in rows if values[row] is not None and values[row] == values[row]]
        rest.sort(key=values.__getitem__, reverse=key in descending)
        rows = rest + nans + nulls
    return table.take(rows)


def join(left, right, on, how):
    where = {}
    for row, key in enumerate(zip(*(right.columns[k] for k in on), strict=True)):
        if None not in key:
            where.setdefault(key, []).append(row)
    pairs = []
    for row, key in enumerate(zip(*(left.columns[k] for k in on), strict=True)):
        matches = where.get(key, []) or ([None] if how == "left" else [])
        pairs += [(row, match) for match in matches]
    joined = left.take([row for row, _ in pairs])
    added = right.take([match for _, match in pairs])
    added = {name: values for name, values in added.columns.items() if name not in on}
    return Table(joined.columns | added, len(pairs))


def aggregate(kind, values, at=None):
    if kind in ("first", "last"):
        return (values or [None])[0 if kind == "first" else -1]
    if kind == "list":
        return list(values)
    values = [value for value in values if value is not None]
    if kind == "n_unique":
        return len(set(map(key_of, values)))
    if kind == "quantile":
        if not values:
            return None
        values = sorted(map(float, values), key=lambda v: (v != v, v))
        place = (len(values) - 1) * at
        low, share = int(place), place - int(place)
        a, b = values[low], values[min(low + 1, len(values) - 1)]
        if not share or a == b:
            return a
        if not math.isfinite(b - a):
            return a * (1 - share) + b * share
        return a + (b - a) * share if share < 0.5 else b - (b - a) * (1 - share)
    if kind in ("min", "max"):
        numbers = [value for value in values if value == value]
        if not numbers:
            return values[0] if values else None
        # -0.0은 0.0보다 작다.
        size = (lambda v: (v, math.copysign(1, v))) if isinstance(numbers[0], float) else None
        return min(numbers, key=size) if kind == "min" else max(numbers, key=size)
    if len(values) < (2 if kind in ("std", "var") else 1):
        return None
    if isinstance(values[0], float) and not all(map(math.isfinite, values)):
        if kind in ("std", "var") or len(set(values)) > 1 and math.isnan(sum(values)):
            return math.nan
        return sum(value for value in values if not math.isfinite(value))
    total = sum(map(Fraction, values))
    if kind in ("std", "var"):
        mean = total / len(values)
        squares = sum((Fraction(value) - mean) ** 2 for value in values) * len(values)
        return _spread(squares, len(values), root=kind == "std")
    if kind == "mean":
        return float(total) / len(values)
    return float(total) if isinstance(values[0], float) else check(int(total))


def _spread(squares, count, root):
    """제곱근 안은 정확한 값을 소수로 한 번 바꿔 나눈다. 패키지와 끝자리까지 견주려는 것이다."""
    if not squares:
        return 0.0
    # 소수의 범위를 벗어나지 않게 4의 거듭제곱으로 크기를 맞춘다.
    power = (squares.numerator.bit_length() - squares.denominator.bit_length()) // 2
    inside = float(squares / Fraction(4) ** power) / (float(count) * float(count - 1))
    if root:
        return math.ldexp(math.sqrt(inside), power)
    try:
        return math.ldexp(inside, 2 * power)
    except OverflowError:
        return math.inf


def check(number):
    """64비트에 안 들어가면 패키지는 오류를 낸다."""
    if not -(2**63) <= number < 2**63:
        raise OverflowError(number)
    return number


def arithmetic(symbol, left, right):
    if left is None or right is None:
        return None
    if symbol == "/":
        left, right = float(left), float(right)
        if right:
            return left / right
        if not left or math.isnan(left):
            return math.nan
        return math.copysign(math.inf, left) * math.copysign(1, right)
    if isinstance(left, float) or isinstance(right, float):
        left, right = float(left), float(right)
    else:
        left, right = check(int(left)), check(int(right))
    if symbol == "%":
        if right:
            return left % right if math.isfinite(left) else math.nan
        return math.nan if isinstance(left, float) else None
    result = {"+": left.__add__, "-": left.__sub__, "*": left.__mul__}[symbol](right)
    return result if isinstance(result, float) else check(result)


def power(base, exponent):
    """지수는 0 이상의 상수. 정수끼리는 정확한 답이다."""
    if base is None:
        return None
    if isinstance(base, int) and isinstance(exponent, int):
        return check(int(base) ** exponent)
    base = float(base)
    if base < 0 and exponent != int(exponent):
        return math.nan
    # 제곱은 곱셈과 같다고 약속했다.
    return base * base if exponent == 2 else math.pow(base, exponent)


def function(name, value, digits=0):
    if value is None:
        return None
    if isinstance(value, int) and name in ("abs", "floor", "ceil", "round"):
        return check(abs(value)) if name == "abs" else value
    value = float(value)
    if math.isnan(value):
        return value
    if name == "abs":
        return abs(value)
    if name == "exp":
        return math.exp(value)
    if name == "sqrt":
        return math.sqrt(value) if value >= 0 else math.nan
    if name in ("sin", "cos"):
        return getattr(math, name)(value) if math.isfinite(value) else math.nan
    if name.startswith("log"):
        lowest = -1 if name == "log1p" else 0
        if value <= lowest:
            return -math.inf if value == lowest else math.nan
        return getattr(math, name)(value)
    scale = 10.0**digits
    if math.isinf(value) or abs(value * scale) >= 2**52:
        return value
    whole = {"floor": math.floor, "ceil": math.ceil, "round": round}[name](value * scale)
    # 파이썬의 정수에는 -0.0이 없다.
    return math.copysign(whole / scale, value)


def compare(symbol, left, right):
    if left is None or right is None:
        return None
    if isinstance(left, float) or isinstance(right, float):
        left, right = float(left), float(right)
    return {
        "==": left == right,
        "!=": left != right,
        "<": left < right,
        "<=": left <= right,
        ">": left > right,
        ">=": left >= right,
    }[symbol]


def both(left, right):
    if left is False or right is False:
        return False
    return None if left is None or right is None else True


def either(left, right):
    if left is True or right is True:
        return True
    return None if left is None or right is None else False


ALL = 2**64 - 1


def stir(state, word):
    state = ((state + 0x9E3779B97F4A7C15) & ALL) ^ (word & ALL)
    state = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & ALL
    state = ((state ^ (state >> 27)) * 0x94D049BB133111EB) & ALL
    return state ^ (state >> 31)


def scrambled(values, *seeds):
    """scramble.py의 규칙을 값 하나씩 옮긴 것."""
    state = 0
    for seed in seeds:
        state = stir(state, seed)
    for value in values:
        if value is None:
            state = stir(state, 0)
        elif isinstance(value, str | bytes):
            content = value.encode() if isinstance(value, str) else value
            state = stir(stir(state, 2), len(content))
            for at in range(0, len(content), 8):
                state = stir(state, int.from_bytes(content[at : at + 8], "little"))
        else:
            state = stir(stir(state, 1), int(value))
    return state


def fraction(values, *seeds):
    return (scrambled(values, *seeds) >> 11) / 2**53
