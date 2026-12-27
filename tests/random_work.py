"""기능을 무작위로 섞은 작업을 만들어 정답 계산(reference.py)과 견준다.

pytest는 적은 수만 돌린다. 많이 돌리려면: `uv run python tests/random_work.py 0 2000`
쓸 수 있는 GPU가 없으면 CPU만 본다. 앞에 PRETEND_GPU=1을 붙이면 CPU로 흉내 낸 GPU까지 본다.
"""

import datetime
import json
import math
import operator
import random
import re
import sys
import tempfile
import traceback
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pretend_gpu
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
import reference
from conftest import has_gpu
from reference import Table

import gpuprep as gpp
from gpuprep import run, steps, unfinished
from gpuprep.ram import Ram

DAY = 86400 * 10**9
UNITS = {"s": 10**9, "ms": 10**6, "us": 1000, "ns": 1}
PATTERNS = ["a", "[ab]+", "^a|가", r"\s+", r"\w{2,}", "[^0-9]$", r"키\d*", "(a|x)+?.", "q.*q"]
TEXTS = [
    "a",
    "b",
    "aa",
    "가나",
    "🙂",
    "a,b",
    'q"q',
    "줄\n바꿈",
    " 빈칸 ",
    "B",
    "0",
    "-1",
    "x" * 300,
]
FLOATS = [0.0, -0.0, 0.1, -2.5, 1e18, 1e-40, math.nan, math.inf, -math.inf]
INTEGERS = [pa.int8(), pa.int16(), pa.int32(), pa.int64(), pa.uint8(), pa.uint16(), pa.uint32()]
COMPARE = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}
ARITHMETIC = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
SPREADS = ["mean", "std", "var", "quantile"]
LARGEST_TABLE = 6_000
# 목록의 종류마다 안에 든 것의 종류
LISTS = {"ints": "int", "floats": "float", "strs": "str", "objs": "obj"}
# 객체는 모두 이 키를 이 순서로 가진다.
KEYS = {"i": "int", "f": "float", "s": "str"}


@dataclass
class Node:
    """식 하나. run(표, 묶는 중인지)은 정답이고, 묶는 중이면 값이 하나다."""

    expr: Any
    kind: str
    run: Any
    windows: tuple = ()
    grouped: bool = False


@dataclass
class Work:
    """지금까지 만든 작업과 그 정답."""

    data: Any
    table: Table
    kinds: dict
    text: str

    def names(self, *kinds):
        return [name for name, kind in self.kinds.items() if kind in kinds or not kinds]

    def keys(self):
        """같은 값끼리 묶거나 세울 수 있는 열."""
        return [name for name, kind in self.kinds.items() if kind not in (*LISTS, "obj")]


def make_source(rng, folder, name, prefix, form=None):
    """무작위 표를 파일로 저장하고 연다. 열 이름은 prefix로 시작한다."""
    form = form or rng.choice(["parquet", "parquet", "csv", "jsonl"])
    rows = rng.choices([0, 1, 7, 100, 1000, 3000], [1, 1, 2, 4, 6, 6])[0]
    empty = rng.choice([0, 0.1, 0.5])
    some = rng.choice([2, 20, 500])  # 키의 종류
    integers = [*INTEGERS, pa.uint64()] if form == "parquet" else [pa.int64()]
    start = 1_700_000_000 * 10**9
    unit = rng.choice(list(UNITS)) if form == "parquet" else "us"
    makers = {
        "k": ("int", rng.choice(integers), lambda: rng.randrange(min(some, 100))),
        "t": ("str", pa.string(), lambda: rng.choice(TEXTS)),
        "s": ("str", pa.string(), lambda: f"키{rng.randrange(some)}"),
        "i": ("int", rng.choice(INTEGERS[3:4]), lambda: rng.randrange(-1000, 1000)),
        "big": ("int", pa.int64(), lambda: rng.choice([1, -1]) * rng.getrandbits(62)),
        "f": ("float", pa.float64(), lambda: rng.gauss(0, 1000)),
        "g": ("float", pa.float64(), lambda: rng.choice(FLOATS)),
        "h": ("float", pa.float32(), lambda: rng.randrange(-4000, 4000) / 64),
        "c": ("str", pa.string(), lambda: _random_text(rng)),
        "b": ("bool", pa.bool_(), lambda: rng.random() < 0.5),
        "d": ("text date", pa.string(), lambda: _random_text_date(rng)),
        "u": (
            "time",
            pa.timestamp(unit),
            lambda: start + rng.randrange(-(10**6), 10**6) * 10**9 // UNITS[unit] * UNITS[unit],
        ),
        "day": ("date", pa.date32(), lambda: 19000 + rng.randrange(some)),
        "li": (
            "ints",
            pa.list_(pa.int64()),
            lambda: _random_list(rng, lambda: rng.randrange(-9, 9)),
        ),
        "lf": (
            "floats",
            pa.list_(pa.float64()),
            lambda: _random_list(rng, lambda: rng.choice(FLOATS)),
        ),
        "ls": ("strs", pa.list_(pa.string()), lambda: _random_list(rng, lambda: rng.choice(TEXTS))),
    }
    if form == "csv":
        del makers["li"], makers["lf"], makers["ls"]
    if form != "parquet":
        # CSV와 JSONL에서는 날짜도 글자이고 자료형을 짐작한다. 짐작이 정답과 갈리지 않게 정해 준다.
        del makers["u"], makers["day"]
    chosen = rng.sample(list(makers), rng.randrange(4, len(makers) + 1))
    columns, kinds, arrays, types = {}, {}, {}, {}
    for short in chosen:
        kind, dtype, make = makers[short]
        values = [None if rng.random() < empty else make() for _ in range(rows)]
        columns[prefix + short], kinds[prefix + short] = values, kind
        scale = UNITS[unit] if kind == "time" else 1
        stored = [v if v is None or kind != "time" else v // scale for v in values]
        plain = pa.int64() if kind == "time" else pa.int32() if kind == "date" else dtype
        arrays[prefix + short] = pa.array(stored, plain).cast(dtype)
        types[prefix + short] = {
            "int": int,
            "float": float,
            "bool": bool,
            "ints": list[int],
            "floats": list[float],
            "strs": list[str],
        }.get(kind, str)
    table = pa.table(arrays)
    parts = rng.choice([1, 1, 3])
    where = folder / name
    where.mkdir()
    for part in range(parts):
        piece = table.slice(part * rows // parts, (part + 1) * rows // parts - part * rows // parts)
        if form == "parquet":
            pq.write_table(piece, where / f"{part}.parquet", row_group_size=rng.choice([50, 5000]))
        elif form == "jsonl":
            _write_jsonl(rng, piece, where / f"{part}.jsonl")
        else:
            pacsv.write_csv(piece, where / f"{part}.csv")
    if form == "csv":  # 글자 열의 빈칸은 빈 글자이고, 숫자 열의 nan은 빈 값이다.
        for name, values in columns.items():
            if types[name] is str:
                columns[name] = ["" if v is None else v for v in values]
            columns[name] = [None if v != v else v for v in columns[name]]
    size = sum(path.stat().st_size for path in where.iterdir())
    # 붙일 표도 이 크기로 읽는다. 너무 작으면 한 행씩 수천 번 GPU에 올리느라 30초씩 걸린다.
    chunk_size = rng.choice([None, max(size // 3, 1000), max(size // 15, 1000)])
    options = {"types": types} if form != "parquet" else {}
    text = f"{name} = {form} {rows}행, 파일 {parts}개, chunk_size={chunk_size}, {table.schema}"
    data = gpp.read(where, chunk_size=chunk_size, **options)
    if form == "jsonl":  # 열의 순서는 키가 처음 나온 순서다.
        columns = {name: columns[name] for name in data.columns}
    return Work(data, Table(columns, rows), kinds, text)


def _write_jsonl(rng, table, path):
    """빈 값은 null로 적기도 하고 키를 빼기도 한다. 한글은 그대로 적기도 하고 \\u로 적기도 한다."""
    with open(path, "w", encoding="utf-8") as file:
        for row in table.to_pylist():
            row = {name: v for name, v in row.items() if v is not None or rng.random() < 0.5}
            file.write(json.dumps(row, ensure_ascii=rng.random() < 0.5) + "\n")


def _random_list(rng, make):
    size = rng.choice([0, 1, 2, 2, 3, 5])
    return [None if rng.random() < 0.15 else make() for _ in range(size)]


def _random_text(rng):
    return "".join(rng.choice("aAbéÉ가나 \n1.q") for _ in range(rng.randrange(12)))


def _random_text_date(rng):
    return str(datetime.datetime(2024, 1, 1) + datetime.timedelta(seconds=rng.randrange(10**8)))


class Expressions:
    """표 하나의 열로 무작위 식을 만든다."""

    def __init__(self, rng, work):
        self.rng = rng
        self.work = work

    def make(self, kind, depth, windows=True, totals=False):
        """kind의 값이 나오는 식. 만들 수 없으면 None."""
        options = [self._column]
        if kind in ("int", "float", "bool", "str"):
            options.append(self._literal)
        if depth:
            if kind in KEYS.values():
                options.append(self._key)
            options += [self._when, *getattr(self, f"_{kind}s", list)()]
            if windows and kind != "bool":
                options.append(self._window)
            if totals and kind in ("int", "float"):
                options.append(lambda *rest: self._total(kind, depth))
        self.rng.shuffle(options)
        # 상수가 많으면 계산이 데이터와 상관없어진다. 깊이가 남았으면 열 하나로 끝내지도 않는다.
        last = [self._column] if depth else []
        last += [self._literal] if self.rng.random() < 0.85 else []
        options.sort(key=lambda make: last.index(make) + 1 if make in last else 0)
        for make in options:
            node = make(kind, depth - 1, windows, totals)
            if node:
                return node
        return None

    def _column(self, kind, *rest):
        names = self.work.names(kind)
        if not names:
            return None
        name = self.rng.choice(names)
        return column(name, kind)

    def _literal(self, kind, *rest):
        value = {
            "int": lambda: self.rng.choice([0, 1, -1, 3, 500, 2**40]),
            "float": lambda: self.rng.choice([0.0, 0.5, -3.25, 1e9]),
            "bool": lambda: self.rng.random() < 0.5,
            "str": lambda: self.rng.choice(TEXTS),
        }[kind]()
        expr = gpp.expr.as_expr(value)
        return Node(expr, kind, lambda t, g: [value] * (1 if g else t.rows))

    def _when(self, kind, *rest):
        parts = [self.make("bool", *rest), self.make(kind, *rest)]
        if None in parts:
            return None
        if self.rng.random() < 0.3:
            return combine(lambda c, a: gpp.when(c, a), kind, lambda c, a: a if c else None, *parts)
        other = self.make(kind, *rest)
        if other is None:
            return None
        return combine(gpp.when, kind, lambda c, a, b: a if c else b, *parts, other)

    def _window(self, kind, depth, *rest):
        operand = self.make(kind, 0, False, False)
        if not operand:
            return None
        which = self.rng.choice(["previous", "latest"])
        names = self.work.keys()
        if not names:
            return None
        keys = self.rng.sample(names, min(len(names), self.rng.choice([1, 1, 2])))
        expr = getattr(operand.expr, which)(*keys)
        name = repr(expr)

        def run(table, grouped):
            if name in table.columns:
                return table.columns[name]
            return getattr(reference, which)(operand.run(table, False), table, keys)

        return Node(expr, kind, run, ((name, run),))

    def _total(self, kind, depth):
        return self.total(kind, depth, windows=False)

    def total(self, kind, depth, windows=True):
        """집계. int가 필요하면 개수나 합계다."""
        rng = self.rng
        if kind == "int" and rng.random() < 0.4:
            return Node(gpp.count(), "int", lambda t, g: [t.rows] * (1 if g else t.rows))
        choices = ["min", "max", "first", "last"]
        choices += {"int": ["sum", "n_unique"], "float": ["sum", *SPREADS]}.get(kind, [])
        if kind in LISTS:
            choices = ["list"]
        elif kind in ("obj", "bool"):
            choices = ["first", "last"]
        which = rng.choice(choices)
        inner = rng.choice(["int", "float"]) if which in SPREADS else LISTS.get(kind, kind)
        if which == "n_unique":
            inner = rng.choice(["int", "float", "str", "bool", "date", "time"])
        at = (rng.choice([0, 0.25, 0.5, 0.99, 1]),) if which == "quantile" else ()
        operand = self.make(inner, depth, windows, False)
        if not operand:
            return None

        def run(table, grouped):
            value = reference.aggregate(which, operand.run(table, False), *at)
            return [value] * (1 if grouped else table.rows)

        return Node(getattr(operand.expr, which)(*at), kind, run, operand.windows)

    def _numbers(self, kind, *rest):
        left, right = self.make(kind, *rest), self.make(self.rng.choice(["int", kind]), *rest)
        symbol = self.rng.choice("+-*")
        rule = lambda a, b: reference.arithmetic(symbol, a, b)  # noqa: E731
        if self.rng.random() < 0.3:
            left, right = right, left
        return combine(ARITHMETIC[symbol], kind, rule, left, right) if left and right else None

    def _ints(self):
        return [
            self._numbers,
            self._remainder,
            self._whole_power,
            self._bits,
            self._size,
            self._length,
            self._uint,
            self._part,
            self._item,
            self._count,
            self._function,
            self._clip,
            self._cast,
            self._fill,
            self._hash,
            self._row_number,
        ]

    def _floats(self):
        return [
            self._numbers,
            self._remainder,
            self._divide,
            self._seconds,
            self._item,
            self._function,
            self._rounded,
            self._power,
            self._clip,
            self._cast,
            self._fill,
            self._random,
        ]

    def _bools(self):
        options = [self._compare, self._compare, self._contains, self._logic, self._not]
        return [*options, self._is_null, self._has, self._is_in, self._is_nan]

    def _times(self):
        return [self._parse, self._clip]

    def _utcs(self):
        return [self._from_count, self._clip]

    def _dates(self):
        return [self._date, self._clip]

    def _strs(self):
        options = [self._change_text, self._change_text, self._replace, self._item, self._join]
        return [*options, self._to_text, self._cut, self._fill]

    def _intss(self):
        return [self._part_of_list, self._bundle]

    def _floatss(self):
        return [self._part_of_list, self._bundle]

    def _strss(self):
        return [self._part_of_list, self._bundle, self._split]

    def _objss(self):
        return [self._part_of_list, self._bundle]

    def _objs(self):
        return [self._pack, self._pack, self._item]

    def _pack(self, kind, *rest):
        parts = [self.make(kind, *rest) for kind in KEYS.values()]
        if not all(parts):
            return None

        def rule(i, f, s):
            return {"i": i, "f": None if f is None else float(f), "s": s}

        # 열마다 정수와 소수의 크기가 달라서, 서로 묶을 수 있게 64비트로 맞춘다.
        make = lambda i, f, s: gpp.object({"i": i + 0, "f": f * 1.0}, s=s)  # noqa: E731
        return combine(make, kind, rule, *parts)

    def _key(self, kind, *rest):
        operand = self.make("obj", *rest)
        key = next(key for key, one in KEYS.items() if one == kind)
        return operand and combine(lambda a: a[key], kind, lambda a: a and a[key], operand)

    def _list_of(self, kind, *rest):
        return self.make(f"{kind}s", *rest)

    def _item(self, kind, *rest):
        operand, at = self._list_of(kind, *rest), self.rng.randrange(-4, 4)
        rule = lambda a: None if a is None or not -len(a) <= at < len(a) else a[at]  # noqa: E731
        return operand and combine(lambda a: a[at], kind, rule, operand)

    def _count(self, kind, *rest):
        operand = self.make(self.rng.choice(list(LISTS)), *rest)
        rule = lambda a: None if a is None else len(a)  # noqa: E731
        return operand and combine(lambda a: a.length(), "int", rule, operand)

    def _has(self, kind, *rest):
        inside = self.rng.choice(["int", "float", "str"])
        operand = self._list_of(inside, *rest)
        wanted = {"int": [0, 3, 2.0, 2.5], "float": [0.0, 0.1, 1, math.inf], "str": TEXTS}[inside]
        wanted = self.rng.choice(wanted)
        rule = lambda a: None if a is None else any(v == wanted for v in a)  # noqa: E731
        return operand and combine(lambda a: a.contains(wanted), "bool", rule, operand)

    def _join(self, kind, *rest):
        operand, word = self._list_of("str", *rest), self.rng.choice(["", ",", "가나"])
        rule = lambda a: None if a is None else word.join(v for v in a if v is not None)  # noqa: E731
        return operand and combine(lambda a: a.join(word), "str", rule, operand)

    def _part_of_list(self, kind, *rest):
        operand = self.make(kind, *rest)
        edges = [self.rng.choice([None, *range(-4, 5)]) for _ in range(2)]
        rule = lambda a: None if a is None else a[slice(*edges)]  # noqa: E731
        return operand and combine(lambda a: a[slice(*edges)], kind, rule, operand)

    def _bundle(self, kind, *rest):
        parts = [self.make(LISTS[kind], *rest) for _ in range(self.rng.randrange(1, 4))]
        rule = lambda *values: list(values)  # noqa: E731
        return combine(gpp.array, kind, rule, *parts) if all(parts) else None

    def _split(self, kind, *rest):
        operand, word = self.make("str", *rest), self.rng.choice([",", "a", "나", " "])
        rule = lambda a: None if a is None else a.split(word)  # noqa: E731
        return operand and combine(lambda a: a.split(word), "strs", rule, operand)

    def _change_text(self, kind, *rest):
        operand = self.make("str", *rest)
        name = self.rng.choice(["lower", "upper", "strip"])
        rule = lambda a: None if a is None else getattr(a, name)()  # noqa: E731
        return operand and combine(lambda a: getattr(a, name)(), "str", rule, operand)

    def _replace(self, kind, *rest):
        operand, new = self.make("str", *rest), self.rng.choice(["", "b", "새 글"])
        old, regex = self._wanted()
        rule = lambda a: None if a is None else re.sub(regex, lambda _: new, a)  # noqa: E731
        make = lambda a: a.replace(old, new, regex=old == regex)  # noqa: E731
        return operand and combine(make, "str", rule, operand)

    def _wanted(self):
        """(패키지에 줄 것, 같은 뜻의 정규식)."""
        if self.rng.random() < 0.5:
            return [self.rng.choice(PATTERNS)] * 2
        text = self.rng.choice(["a", "가", "키1", "\n", ","])
        return text, f"(?:{re.escape(text)})"

    def _contains(self, kind, *rest):
        operand = self.make("str", *rest)
        old, regex = self._wanted()
        which = self.rng.choice(["contains", "starts_with", "ends_with"])
        if which == "contains":
            rule = lambda a: None if a is None else bool(re.search(regex, a))  # noqa: E731
            make = lambda a: a.contains(old, regex=old == regex)  # noqa: E731
        else:
            test = which.replace("_", "")
            rule = lambda a: None if a is None else getattr(a, test)(old)  # noqa: E731
            make = lambda a: getattr(a, which)(old)  # noqa: E731
        return operand and combine(make, "bool", rule, operand)

    def _length(self, kind, *rest):
        operand = self.make("str", *rest)
        rule = lambda a: None if a is None else len(a)  # noqa: E731
        return operand and combine(lambda a: a.length(), "int", rule, operand)

    def _bits(self, kind, *rest):
        left, right = self.make("int", *rest), self.make("int", *rest)
        use = self.rng.choice([operator.and_, operator.or_])
        return combine(use, "int", lambda a, b: None if None in (a, b) else use(a, b), left, right)

    def _size(self, kind, *rest):
        text = self.make("str", *rest)
        rule = lambda a: None if a is None else len(a.encode())  # noqa: E731
        return text and combine(lambda a: a.size(), "int", rule, text)

    def _uint(self, kind, *rest):
        text = self.make("str", *rest)
        at, size = self.rng.randrange(4), self.rng.randrange(1, 4)
        order = self.rng.choice(["big", "little"])

        def rule(a):
            found = b"" if a is None else a.encode()[at : at + size]
            return int.from_bytes(found, order) if len(found) == size else None

        return text and combine(lambda a: a.uint(at, size, order=order), "int", rule, text)

    def _part(self, kind, *rest):
        operand = self.make(self.rng.choice(["time", "date", "utc"]), *rest)
        if not operand:
            return None
        parts = ["year", "month", "day", "weekday"]
        parts += ["hour", "minute", "second"] if operand.kind != "date" else []
        part = self.rng.choice(parts)

        def rule(a):
            if a is None:
                return None
            seconds = a // 10**9 if operand.kind != "date" else a * 86400
            moment = datetime.datetime(1970, 1, 1) + datetime.timedelta(seconds=seconds)
            return moment.weekday() if part == "weekday" else getattr(moment, part)

        return combine(lambda a: getattr(a, part)(), "int", rule, operand)

    def _function(self, kind, *rest):
        """정답을 끝자리까지 아는 함수."""
        operand = self.make(kind, *rest)
        name = self.rng.choice(["abs", "floor", "ceil", "round"] + ["sqrt"] * (kind == "float"))
        digits = self.rng.choice([(), (0,), (2,), (7,)]) if name == "round" else ()
        rule = lambda a: reference.function(name, a, *digits)  # noqa: E731
        return operand and combine(lambda a: getattr(a, name)(*digits), kind, rule, operand)

    def _rounded(self, kind, *rest):
        """로그, 지수, 사인. 끝자리는 파이썬과 다를 수 있어 반올림해서 견준다."""
        operand = self.make(self.rng.choice(["int", "float"]), *rest)
        name = self.rng.choice(["log", "log2", "log10", "log1p", "exp", "sin", "cos"])
        before = (lambda a: a.clip(high=3)) if name == "exp" else lambda a: a

        def rule(a):
            if a is not None and name == "exp" and a > 3:
                a = 3
            return reference.function("round", reference.function(name, a), 6)

        make = lambda a: getattr(before(a), name)().round(6)  # noqa: E731
        return operand and combine(make, "float", rule, operand)

    def _remainder(self, kind, *rest):
        left, right = self.make(kind, *rest), self.make(self.rng.choice(["int", kind]), *rest)
        if self.rng.random() < 0.3:
            left, right = right, left
        rule = lambda a, b: reference.arithmetic("%", a, b)  # noqa: E731
        return combine(operator.mod, kind, rule, left, right) if left and right else None

    def _whole_power(self, kind, *rest):
        operand, exponent = self.make("int", *rest), self.rng.choice([0, 1, 2, 3, 7])
        rule = lambda a: reference.power(a, exponent)  # noqa: E731
        return operand and combine(lambda a: a**exponent, "int", rule, operand)

    def _power(self, kind, *rest):
        """끝자리는 파이썬과 다를 수 있어, 크기를 줄이고 반올림해서 견준다."""
        operand = self.make("float", *rest)
        exponent = self.rng.choice([0, 1, 2, 3, 0.5, 1.5, 0.3])

        def rule(a):
            a = a if a is None or a != a else min(max(a, -3.0), 3.0)
            return reference.function("round", reference.power(a, exponent), 6)

        make = lambda a: (a.clip(-3, 3) ** exponent).round(6)  # noqa: E731
        return operand and combine(make, "float", rule, operand)

    def _clip(self, kind, *rest):
        operand = self.make(kind, *rest)
        low, high = (self.make(kind, 0, *rest[1:]) for _ in range(2))
        if None in (operand, low, high):
            return None

        def rule(a, low, high):
            if reference.compare("<", a, low):
                a = low
            return high if reference.compare(">", a, high) else a

        return combine(lambda a, b, c: a.clip(b, c), kind, rule, operand, low, high)

    def _divide(self, kind, *rest):
        left, right = (self.make(self.rng.choice(["int", "float"]), *rest) for _ in range(2))
        rule = lambda a, b: reference.arithmetic("/", a, b)  # noqa: E731
        return combine(operator.truediv, "float", rule, left, right) if left and right else None

    def _seconds(self, kind, *rest):
        kind = self.rng.choice(["time", "utc"])
        left, right = self.make(kind, *rest), self.make(kind, *rest)
        rule = lambda a, b: None if None in (a, b) else float(a - b) / 1e9  # noqa: E731
        return combine(operator.sub, "float", rule, left, right) if left and right else None

    def _compare(self, kind, *rest):
        kinds = self.rng.choice(
            [
                ("int", "int"),
                ("int", "float"),
                ("float", "float"),
                ("str", "str"),
                ("time", "time"),
                ("utc", "utc"),
                ("date", "date"),
            ]
        )
        left, right = (self.make(kind, *rest) for kind in kinds)
        if not left or not right:
            return None
        symbol = self.rng.choice(list(COMPARE))
        rule = lambda a, b: reference.compare(symbol, a, b)  # noqa: E731
        return combine(COMPARE[symbol], "bool", rule, left, right)

    def _logic(self, kind, *rest):
        left, right = self.make("bool", *rest), self.make("bool", *rest)
        use, rule = self.rng.choice(
            [(operator.and_, reference.both), (operator.or_, reference.either)]
        )
        return combine(use, "bool", rule, left, right)

    def _not(self, kind, *rest):
        operand = self.make("bool", *rest)
        return combine(operator.invert, "bool", lambda a: None if a is None else not a, operand)

    def _is_null(self, kind, *rest):
        operand = self.make(self.rng.choice(["int", "float", "str", "bool"]), *rest)
        return combine(lambda a: a.is_null(), "bool", lambda a: a is None, operand)

    def _cast(self, kind, *rest):
        operand = self.make(self.rng.choice(["int", "float"]), *rest)
        if kind == "float":
            bits = self.rng.choice([32, 64])
            turn = lambda a: None if a is None else float(np.dtype(f"f{bits // 8}").type(a))  # noqa: E731
            return operand and combine(lambda a: a.to_float(bits), kind, turn, operand)
        low, high = -100, 100

        def rule(a):
            return None if a is None or a != a else int(min(max(a, low), high))

        # NaN과 너무 큰 값은 멈추는 것이 맞아서, 그런 값이 없게 한 뒤에 바꾼다.
        make = lambda a: gpp.when(~a.is_nan(), a.clip(low, high)).to_int(8)  # noqa: E731
        return operand and combine(make, kind, rule, operand)

    def _fill(self, kind, *rest):
        operand, other = self.make(kind, *rest), self.make(kind, *rest)
        if not operand or not other:
            return None
        rule = lambda a, b: b if a is None else a  # noqa: E731
        return combine(lambda a, b: a.fill_null(b), kind, rule, operand, other)

    def _hash(self, kind, *rest):
        operand = self.make(self.rng.choice(["int", "str", "bool", "date", "time"]), *rest)
        buckets, seed = self.rng.choice([1, 7, 2**40]), self.rng.randrange(3)
        rule = lambda a: None if a is None else reference.scrambled([a], seed) % buckets  # noqa: E731
        return operand and combine(lambda a: a.hash(buckets, seed), kind, rule, operand)

    def _row_number(self, kind, *rest):
        return self._by_row(gpp.row_number(), kind, lambda row: row)

    def _random(self, kind, *rest):
        seed = self.rng.randrange(3)
        return self._by_row(gpp.random(seed), kind, lambda row: reference.fraction([row], seed, 0))

    def _by_row(self, expr, kind, rule):
        """행의 번호로 정해지는 값. 묶기 전의 번호라서 앞 행을 보는 식처럼 먼저 구해 둔다."""
        name = repr(expr)

        def run(table, grouped):
            return table.columns.get(name) or list(map(rule, range(table.rows)))

        return Node(expr, kind, run, ((name, run),))

    def _is_in(self, kind, *rest):
        inside = self.rng.choice(["int", "float", "str"])
        operand = self.make(inside, *rest)
        wanted = {"int": [0, 3, 2.0, -1, 2.5, 2**70 // 2**9], "float": FLOATS, "str": TEXTS}[inside]
        wanted = self.rng.sample(wanted, self.rng.randrange(1, 5))
        rule = lambda a: None if a is None else any(a == v for v in wanted)  # noqa: E731
        return operand and combine(lambda a: a.is_in(wanted), "bool", rule, operand)

    def _is_nan(self, kind, *rest):
        operand = self.make("float", *rest)
        rule = lambda a: None if a is None else a != a  # noqa: E731
        return operand and combine(lambda a: a.is_nan(), "bool", rule, operand)

    def _to_text(self, kind, *rest):
        operand = self.make(self.rng.choice(["int", "bool", "date"]), *rest)
        if not operand:
            return None

        def rule(a):
            if operand.kind == "date" and a is not None:
                return str(datetime.date(1970, 1, 1) + datetime.timedelta(days=a))
            return None if a is None else str(a).lower()

        return combine(lambda a: a.to_text(), "str", rule, operand)

    def _cut(self, kind, *rest):
        operand = self.make("str", *rest)
        edges = [self.rng.choice([None, *range(-4, 5)]) for _ in range(2)]
        rule = lambda a: None if a is None else a[slice(*edges)]  # noqa: E731
        return operand and combine(lambda a: a[slice(*edges)], "str", rule, operand)

    def _parse(self, kind, *rest):
        operand = self.make("text date", 0, False, False)

        def rule(a):
            if not a:
                return None
            since = datetime.datetime.fromisoformat(a) - datetime.datetime(1970, 1, 1)
            return since // datetime.timedelta(seconds=1) * 10**9

        return operand and combine(lambda a: a.to_datetime(), "time", rule, operand)

    def _from_count(self, kind, *rest):
        """1970년부터 센 수. 시간대가 있는 시각은 없는 것과 섞을 수 없어 종류를 따로 둔다."""
        operand = self.make(self.rng.choice(["int", "float"]), *rest)
        unit = self.rng.choice(list(UNITS))

        def rule(a):
            a = reference.arithmetic("%", a, 4_000_000_000)
            if a is None or a != a:
                return None
            # 초, 밀리초, 마이크로초는 마이크로초까지, 나노초는 나노초까지 반올림한다.
            tick = min(UNITS[unit], 1000)
            return round(a * (UNITS[unit] // tick)) * tick

        # 달력을 벗어나면 멈추므로 크기를 줄인다.
        make = lambda a: (a % 4_000_000_000).to_datetime(unit=unit)  # noqa: E731
        return operand and combine(make, kind, rule, operand)

    def _date(self, kind, *rest):
        operand = self.make(self.rng.choice(["time", "utc"]), *rest)
        rule = lambda a: None if a is None else a // DAY  # noqa: E731
        return operand and combine(lambda a: a.date(), "date", rule, operand)


def column(name, kind):
    def run(table, grouped):
        return table.columns[name][:1] if grouped else table.columns[name]

    return Node(gpp.col(name), kind, run)


def combine(make, kind, rule, *nodes):
    """행마다 rule을 적용하는 식."""

    def run(table, grouped):
        values = [node.run(table, grouped) for node in nodes]
        found = [rule(*row) for row in zip(*values, strict=True)]
        # 두 자료형이 섞인 식은 결과의 자료형으로 맞춘다.
        change = {"float": float, "int": int}.get(LISTS.get(kind, kind))
        if not change:
            return found
        if kind in LISTS:
            return [v and [None if one is None else change(one) for one in v] for v in found]
        return [None if v is None else change(v) for v in found]

    windows = tuple(window for node in nodes for window in node.windows)
    return Node(make(*(node.expr for node in nodes)), kind, run, windows)


class Works:
    """무작위 작업을 한 단계씩 이어 붙인다."""

    def __init__(self, rng, folder):
        self.rng = rng
        self.folder = folder
        self.made = 0
        self.refused = []

    def make(self):
        work = self._source()
        for _ in range(self.rng.randrange(1, 6)):
            work = self._longer(work)
        return work

    def _source(self, prefix=""):
        self.made += 1
        return make_source(self.rng, self.folder, f"source{self.made}", prefix)

    def _longer(self, work):
        steps = [self._filter, self._select, self._with_columns, self._with_columns]
        steps += [self._group, self._group, self._sort, self._join, self._agg]
        steps += [self._drop_duplicates, self._encode, self._explode]
        steps += [self._head, self._shuffle, self._concat, self._rename]
        weights = [2, 1, 2, 2, 2, 2, 2, 3, 0.3, 1.5, 1, 2, 0.5, 0.7, 1.5, 0.5]
        for _ in range(20):
            step = self.rng.choices(steps, weights)[0]
            try:
                longer = step(work)
            except (OverflowError, gpp.ExpressionError) as error:
                # 정답이 64비트를 넘거나, 자료형이 안 맞아 만들 때 거절된 작업이다.
                self.refused.append(f"{type(error).__name__}: {error}")
                continue
            # 행이 거의 없어지면 뒤의 단계가 틀려도 드러나지 않는다. 가끔만 그대로 둔다.
            few = longer and longer.table.rows < min(20, work.table.rows)
            if few and self.rng.random() < 0.9:
                continue
            if longer and longer.table.rows <= LARGEST_TABLE:
                assert longer.data.columns == list(longer.table.columns), longer.text
                return longer
        return work

    def _nodes(self, work, count, new=0.5, **options):
        """이름마다 식 하나. new의 확률로 새 이름이고, 아니면 있던 열을 덮어쓴다."""
        maker, nodes = Expressions(self.rng, work), {}
        for _ in range(count):
            kind = self.rng.choice(["int", "float", "bool", "str", "time", "date", "obj", *LISTS])
            node = maker.make(kind, self.rng.randrange(1, 4), **options)
            if self.rng.random() < new:
                self.made += 1
                name = f"n{self.made}"
            else:
                name = self.rng.choice(work.names())
            if node:
                nodes[name] = node
        return nodes

    def _filter(self, work):
        totals = self.rng.random() < 0.2
        node = Expressions(self.rng, work).make("bool", self.rng.randrange(1, 4), totals=totals)
        keep = node.run(work.table, False)
        table = work.table.take([row for row, kept in enumerate(keep) if kept])
        return Work(
            work.data.filter(node.expr), table, work.kinds, f"{work.text}\n.filter({node.expr!r})"
        )

    def _select(self, work):
        names = self.rng.sample(work.names(), self.rng.randrange(0, len(work.kinds) + 1))
        nodes = self._nodes(work, 1 if names else 2, new=1)
        if not names and not nodes:
            return None
        columns = {name: work.table.columns[name] for name in names}
        columns |= {name: node.run(work.table, False) for name, node in nodes.items()}
        kinds = {name: work.kinds[name] for name in names}
        kinds |= {name: node.kind for name, node in nodes.items()}
        exprs = {name: node.expr for name, node in nodes.items()}
        text = f"{work.text}\n.select({', '.join(map(repr, names))}, {exprs})"
        data = work.data.select(*names, **exprs)
        return Work(data, Table(columns, work.table.rows), kinds, text)

    def _with_columns(self, work):
        nodes = self._nodes(work, self.rng.randrange(1, 4), totals=self.rng.random() < 0.3)
        if not nodes:
            return None
        columns = work.table.columns | {n: node.run(work.table, False) for n, node in nodes.items()}
        kinds = work.kinds | {name: node.kind for name, node in nodes.items()}
        exprs = {name: node.expr for name, node in nodes.items()}
        text = f"{work.text}\n.with_columns({exprs})"
        return Work(work.data.with_columns(**exprs), Table(columns, work.table.rows), kinds, text)

    def _aggregates(self, work, keys):
        maker, nodes = Expressions(self.rng, work), {}
        for _ in range(self.rng.randrange(1, 4)):
            kinds = ["int", "float", "float", "str", "time", "date", "bool", "obj", *LISTS]
            kind = self.rng.choice(kinds)
            node = maker.total(kind, self.rng.randrange(0, 3))
            if node and self.rng.random() < 0.3:  # 집계끼리의 계산
                other = maker.total("int", 0)
                rule = lambda a, b: reference.arithmetic("/", a, b)  # noqa: E731
                if kind in ("int", "float") and other:
                    node = combine(operator.truediv, "float", rule, node, other)
            if node:
                self.made += 1
                nodes[f"n{self.made}"] = node
        return nodes

    def _reduced(self, work, keys, nodes, places):
        """places의 행 묶음마다 한 행."""
        whole = Table(dict(work.table.columns), work.table.rows)
        for node in nodes.values():
            for name, answer in node.windows:
                whole.columns[name] = answer(work.table, False)
        columns = {key: [work.table.columns[key][rows[0]] for rows in places] for key in keys}
        parts = [whole.take(rows) for rows in places]
        for name, node in nodes.items():
            columns[name] = [node.run(part, True)[0] for part in parts]
        kinds = {key: work.kinds[key] for key in keys}
        kinds |= {name: node.kind for name, node in nodes.items()}
        return Table(columns, len(places)), kinds

    def _group(self, work):
        names = work.keys()
        if not names:
            return None
        keys = self.rng.sample(names, min(len(names), self.rng.choice([1, 1, 2, 3])))
        nodes = self._aggregates(work, keys)
        table, kinds = self._reduced(work, keys, nodes, reference.groups(work.table, keys))
        exprs = {name: node.expr for name, node in nodes.items()}
        text = f"{work.text}\n.group_by({', '.join(map(repr, keys))}).agg({exprs})"
        return Work(work.data.group_by(*keys).agg(**exprs), table, kinds, text)

    def _agg(self, work):
        nodes = self._aggregates(work, [])
        if not nodes:
            return None
        table, kinds = self._reduced(work, [], nodes, [list(range(work.table.rows))])
        exprs = {name: node.expr for name, node in nodes.items()}
        return Work(work.data.agg(**exprs), table, kinds, f"{work.text}\n.agg({exprs})")

    def _sort(self, work):
        names = work.keys()
        if not names:
            return None
        keys = self.rng.sample(names, min(len(names), self.rng.choice([1, 1, 2, 3])))
        down = [key for key in keys if self.rng.random() < 0.5]
        table = reference.sort(work.table, keys, down)
        text = f"{work.text}\n.sort({', '.join(map(repr, keys))}, descending={down})"
        return Work(work.data.sort(*keys, descending=down), table, work.kinds, text)

    def _head(self, work):
        count = self.rng.choice([1, work.table.rows // 2, work.table.rows + 5])
        table = work.table.take(list(range(min(count, work.table.rows))))
        return Work(work.data.head(count), table, work.kinds, f"{work.text}\n.head({count})")

    def _shuffle(self, work):
        seed = self.rng.randrange(5)
        rows = range(work.table.rows)
        rows = sorted(rows, key=lambda row: reference.fraction([row], seed, 0))
        text = f"{work.text}\n.shuffle({seed})"
        return Work(work.data.shuffle(seed), work.table.take(rows), work.kinds, text)

    def _concat(self, work):
        """같은 표에서 갈라진 것을 잇는다. 정수였던 열이 소수가 되어 있기도 하다."""
        other = self._filter(work) if self.rng.random() < 0.7 else self._sort(work)
        if not other:
            return None
        names, kinds = work.names("int"), dict(work.kinds)
        columns, data = dict(other.table.columns), other.data
        if names and self.rng.random() < 0.3:
            name = self.rng.choice(names)
            kinds[name], data = "float", data.with_columns(**{name: gpp.col(name) * 0.5})
            columns[name] = [v if v is None else float(v) * 0.5 for v in columns[name]]
            if any(abs(v or 0) > 2**53 for v in work.table.columns[name]):
                return None
        both = {}
        for name, values in work.table.columns.items():
            both[name] = [*values, *columns[name]]
            if kinds[name] != work.kinds[name]:
                both[name] = [v if v is None else float(v) for v in both[name]]
        order = self.rng.sample(list(columns), len(columns))
        table = Table(both, work.table.rows + other.table.rows)
        text = f"{work.text}\n.concat({other.text}\n  .select({order}))"
        return Work(work.data.concat(data.select(*order)), table, kinds, text)

    def _rename(self, work):
        """이름을 서로 바꾸고 하나쯤 뺀다."""
        names = list(work.table.columns)
        old = self.rng.sample(names, min(len(names), 3))
        new = dict(zip(old, [*old[1:], old[0]], strict=True))
        gone = self.rng.sample(names, 1) if len(names) > 1 and self.rng.random() < 0.5 else []
        kept = {new.get(name, name): name for name in names if new.get(name, name) not in gone}
        table = Table({n: work.table.columns[o] for n, o in kept.items()}, work.table.rows)
        kinds = {n: work.kinds[o] for n, o in kept.items()}
        data = work.data.rename(new)
        text = f"{work.text}\n.rename({new}).drop({gone})"
        return Work(data.drop(*gone) if gone else data, table, kinds, text)

    def _drop_duplicates(self, work):
        names = work.keys()
        if not names:
            return None
        # 적지 않으면 모든 열을 보는데, 목록 열이 있으면 그럴 수 없다.
        fewest = 0 if len(names) == len(work.kinds) else 1
        keys = self.rng.sample(names, self.rng.choice([fewest, 1, 1, min(2, len(names))]))
        rows = sorted(rows[0] for rows in reference.groups(work.table, keys or work.names()))
        text = f"{work.text}\n.drop_duplicates({', '.join(map(repr, keys))})"
        return Work(work.data.drop_duplicates(*keys), work.table.take(rows), work.kinds, text)

    def _explode(self, work):
        names = work.names(*LISTS)
        if not names:
            return None
        name = self.rng.choice(names)
        pairs = [
            (row, value)
            for row, values in enumerate(work.table.columns[name])
            for value in values or [None]
        ]
        table = work.table.take([row for row, _ in pairs])
        table.columns[name] = [value for _, value in pairs]
        kinds = work.kinds | {name: LISTS[work.kinds[name]]}
        return Work(work.data.explode(name), table, kinds, f"{work.text}\n.explode({name!r})")

    def _encode(self, work):
        names = work.names("int", "str", "date", "time", "text date")
        if not names:
            return None
        names = self.rng.sample(names, min(len(names), self.rng.choice([1, 1, 2])))
        columns, kinds = dict(work.table.columns), dict(work.kinds)
        for name in names:
            order = sorted({value for value in columns[name] if value is not None})
            numbers = {value: number for number, value in enumerate(order)}
            columns[name], kinds[name] = list(map(numbers.get, columns[name])), "int"
        text = f"{work.text}\n.encode({', '.join(map(repr, names))})"
        return Work(work.data.encode(*names), Table(columns, work.table.rows), kinds, text)

    def _join(self, work):
        self.made += 1
        prefix = f"r{self.made}_"
        other = self._source(prefix) if self.rng.random() < 0.7 else work
        if self.rng.random() < 0.4:
            other = self._longer(other)
        kinds = "int", "str", "date", "time", "text date"
        shared = [kind for kind in kinds if work.names(kind) and other.names(kind)]
        if not shared:
            return None
        pairs = {}
        for kind in self.rng.sample(shared, min(len(shared), self.rng.choice([1, 1, 2]))):
            pairs[self.rng.choice(work.names(kind))] = self.rng.choice(other.names(kind))
        # 기준 열은 이름을 맞추고, 나머지는 겹치지 않는 새 이름으로 바꾼다.
        renamed = dict(pairs)
        for name in other.names():
            if self.rng.random() < 0.6:
                renamed[f"{prefix}_{name}"] = name
        right = other.data.select(**{new: gpp.col(old) for new, old in renamed.items()})
        table = Table({n: other.table.columns[o] for n, o in renamed.items()}, other.table.rows)
        how = self.rng.choice(["inner", "left"])
        on = list(pairs)
        data = work.data.join(right, on=on, how=how)
        joined = reference.join(work.table, table, on, how)
        kinds = work.kinds | {n: other.kinds[o] for n, o in renamed.items() if n not in pairs}
        text = f"{work.text}\n.join(({other.text}\n  .select({renamed})), on={on}, how={how!r})"
        return Work(data, joined, kinds, text)


def plain(table):
    """Parquet에서 읽은 표를 정답과 같은 모양으로."""
    columns = {}
    for name in table.column_names:
        values = table[name]
        if pa.types.is_timestamp(values.type):
            scale = UNITS[values.type.unit]
            found = values.cast(pa.int64()).to_pylist()
            columns[name] = [None if v is None else v * scale for v in found]
        elif values.type == pa.date32():
            columns[name] = values.cast(pa.int32()).to_pylist()
        else:
            columns[name] = values.to_pylist()
    return columns


def same(got, want):
    if isinstance(got, float) and isinstance(want, float):
        return got == want or math.isnan(got) and math.isnan(want)
    if isinstance(got, list) and isinstance(want, list):
        return len(got) == len(want) and all(map(same, got, want))
    if isinstance(got, dict) and isinstance(want, dict):
        return list(got) == list(want) and all(map(same, got.values(), want.values()))
    return type(got) is type(want) and got == want


def difference(got, want):
    """처음으로 다른 곳을 설명하는 글. 같으면 None."""
    if list(got) != list(want.columns):
        return f"열이 다릅니다: {list(got)}, 정답 {list(want.columns)}"
    for name, values in got.items():
        answer = want.columns[name]
        if len(values) != len(answer):
            return f"{len(values)}행이지만 정답은 {len(answer)}행입니다"
        wrong = [i for i, pair in enumerate(zip(values, answer, strict=True)) if not same(*pair)]
        if wrong:
            row = wrong[0]
            return (
                f"{name} 열의 {row}번 행이 {values[row]!r}이지만 정답은 {answer[row]!r}입니다 "
                f"(다른 행 {len(wrong)}개)"
            )
    return None


def small_memory(context, rng, values=0):
    """정렬과 디스크로 넘기는 길을 작은 데이터로도 지나게 한다."""
    # 표에 비해 너무 작으면 묶음이 수백 개 생겨, 확인하는 것은 같은데 시간만 몇십 배 걸린다.
    larger = max(1, values // 20_000)
    context.enter_context(patch.object(Ram, "room", larger * rng.choice([60_000, 200_000])))
    context.enter_context(patch.object(steps.Sort, "RUN_BYTES", 30_000))
    context.enter_context(patch.object(steps.Sort, "PART_BYTES", 10_000))
    context.enter_context(patch.object(steps.Join, "ROWS_AT_ONCE", 700))
    context.enter_context(patch.object(steps.GroupBy, "MIN_ROWS_TO_MERGE", 1000))


def write_in_pieces(context, rng, work, out, device):
    """청크마다 표식을 남기게 하고, 몇 번 끊었다가 이어서 끝낸다."""
    data = work.data
    assert unfinished.identity(data, out), "할 일을 글자로 적지 못해 이어 할 수 없습니다"
    left = asked = 0
    usual, is_due = run.Interrupts.check, unfinished.Unfinished.is_due

    def stop(self):
        nonlocal left
        usual(self)
        left -= 1
        if left == 0:
            raise KeyboardInterrupt

    def often(self):
        """처음에는 물을 때마다, 나중에는 가끔 남긴다. 늘 남기면 정렬한 묶음이 수백 개가 된다."""
        nonlocal asked
        asked += 1
        return is_due(self) and (asked < 40 or asked % 10 == 0)

    context.enter_context(patch.object(unfinished.Unfinished, "is_due", often))
    context.enter_context(patch.object(unfinished, "SECONDS_APART", 0))
    # 디스크에 닿았는지는 전원이 나갈 때만 중요하다. 여기서는 표식이 수백 개라 그것만 기다리게 된다.
    context.enter_context(patch.object(unfinished.os, "fsync", lambda file: None))
    context.enter_context(patch.object(run.Interrupts, "check", stop))
    if rng.random() < 0.6:
        small_memory(context, rng, work.table.values)
    cuts = [rng.randrange(1, 9) for _ in range(rng.randrange(1, 7))]
    for left in (*cuts, 0):  # noqa: B007
        # GPU로 하던 일을 CPU가 이어받아도, 그 반대여도 된다.
        where = rng.choice([device, device, "cpu"])
        try:
            return data.write(out, device=where, progress=False, overwrite=True)
        except KeyboardInterrupt:
            pass


def check(seed, folder, devices):
    """작업 하나를 여러 조건으로 돌린다. 문제가 있으면 설명하는 글을 돌려준다."""
    rng = random.Random(seed)
    works = Works(rng, folder)
    work = works.make()
    first = None
    for device in devices:
        for how in (device, f"{device}, 작은 메모리", f"{device}, 끊었다 잇기"):
            out = folder / "out.parquet"
            try:
                with ExitStack() as context:
                    if "작은" in how:
                        small_memory(context, rng, work.table.values)
                    if "끊었다" in how:
                        write_in_pieces(context, rng, work, out, device)
                    else:
                        work.data.write(out, device=device, progress=False, overwrite=True)
            except Exception:
                return f"[{seed}] {how}\n{work.text}\n{traceback.format_exc()}"
            table = pq.read_table(out)
            problem = difference(plain(table), work.table)
            if not problem and first is not None and table.schema != first.schema:
                problem = f"자료형이 다릅니다: {table.schema} / {first.schema}"
            if not problem and first is not None and bits(table) != bits(first):
                problem = "처음 조건과 비트까지 같지는 않습니다 (0.0과 -0.0)"
            if problem:
                return f"[{seed}] {how}\n{work.text}\n{problem}"
            first = table if first is None else first
        lines = folder / "out.jsonl"
        try:
            work.data.write(lines, device=device, progress=False, overwrite=True)
            problem = difference(
                from_lines(lines, first.schema), as_lines(work.table, first.schema)
            )
        except Exception:
            problem = traceback.format_exc()
        if problem:
            return f"[{seed}] {device}, JSONL로 저장\n{work.text}\n{problem}"
    return None


def from_lines(path, schema):
    rows = [json.loads(line) for line in path.read_text().split("\n")[:-1]]
    assert all(list(row) == schema.names for row in rows)
    return {name: [row[name] for row in rows] for name in schema.names}


def as_lines(table, schema):
    """정답을 JSON에 적히는 모양으로. 시각은 글자이고, 소수가 아닌 수는 빈 값이 된다."""

    def change(value, kind):
        if value is None or isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, list):
            return [change(one, kind.value_type) for one in value]
        if isinstance(value, dict):
            return {key: change(one, kind.field(key).type) for key, one in value.items()}
        if pa.types.is_timestamp(kind):
            return str(np.datetime_as_string(np.datetime64(value, "ns"), unit=kind.unit))
        if kind == pa.date32():
            return str(np.datetime64(value, "D"))
        return value

    columns = {
        name: [change(value, schema.field(name).type) for value in values]
        for name, values in table.columns.items()
    }
    return Table(columns, table.rows)


def bits(table):
    """0.0과 -0.0도 구별하는 글. NaN은 모두 같다."""
    return [
        list(map(repr, column.to_pylist()))
        for column in table.columns
        if "double" in str(column.type) or "float" in str(column.type)
    ]


if __name__ == "__main__":
    first, last = map(int, sys.argv[1:3])
    if len(sys.argv) > 3:
        devices = sys.argv[3].split(",")
    else:
        devices = ["cpu", "gpu"] if has_gpu() else ["cpu"]
    failed = 0
    for seed in range(first, last):
        with tempfile.TemporaryDirectory() as folder:
            try:
                problem = check(seed, Path(folder), devices)
            except Exception:
                problem = f"[{seed}] 만드는 중 오류\n{traceback.format_exc()}"
        found = [*pretend_gpu.PROBLEMS]
        pretend_gpu.PROBLEMS.clear()
        if found and not problem:
            problem = f"[{seed}] 답은 맞지만 가짜 GPU가 문제를 찾음\n" + "\n".join(map(str, found))
        if problem:
            failed += 1
            print(problem, end="\n\n", flush=True)
    print(f"{last - first}개 중 {failed}개가 다릅니다")
    sys.exit(bool(failed))
