"""JSONL로 저장하기. 정답은 파이썬의 json이 다시 읽은 값이다."""

import json
import math
import random
from datetime import date, datetime
from decimal import Decimal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col
from gpuprep.arrays import from_rows


@pytest.fixture
def saved(tmp_path, device):
    """JSONL로 저장하고 파이썬으로 다시 읽은 행들."""

    def write_and_load(dataset):
        path = tmp_path / "result.jsonl"
        dataset.write(path, progress=False, overwrite=True, device=device)
        lines = path.read_bytes().decode().split("\n")
        assert lines.pop() == ""

        def refuse(word):
            raise AssertionError(f"JSON에 없는 값: {word}")

        return [json.loads(line, parse_constant=refuse) for line in lines]

    return write_and_load


@pytest.fixture
def table(tmp_path):
    def open_table(columns):
        pq.write_table(pa.table(columns), tmp_path / "in.parquet")
        return gpp.read(tmp_path / "in.parquet")

    return open_table


@pytest.fixture
def lines(tmp_path):
    """행들을 JSONL 파일로 만들어 연다."""

    def open_lines(rows, name="in.jsonl", **options):
        texts = [row if isinstance(row, str) else json.dumps(row) for row in rows]
        (tmp_path / name).write_text("\n".join(texts) + "\n")
        return gpp.read(tmp_path / name, **options)

    return open_lines


def test_every_kind_of_value(table, saved, tmp_path):
    moment = datetime(2024, 1, 31, 9, 30, 0, 120000)
    columns = {
        "i": pa.array([2**64 - 1, None, 0], pa.uint64()),
        "small": pa.array([-128, 127, None], pa.int8()),
        "f": [1.0, -0.0, 1e-7],
        "f4": pa.array([0.1, 1e10, None], pa.float32()),
        "bad": [math.nan, math.inf, -math.inf],
        "b": [True, None, False],
        '이름 "x"': ["안녕 😀", "", None],
        "time": [moment, None, moment],
        "utc": pa.array([moment] * 3, pa.timestamp("ms", "UTC")),
        "day": [date(2024, 1, 31), None, date(1, 1, 1)],
        "price": pa.array([Decimal("-0.0000001"), Decimal("1.5"), None]),
        "list": [[1.0, None], [], None],
        "deep": [[[1], []], None, [None]],
        "object": [{"a": 1, "말": ["x", '"']}, None, {"a": None, "말": None}],
        "objects": [[{"a": 1}, {"a": 2}], [], [None]],
        "nothing": pa.nulls(3),
    }
    found = saved(table(columns))
    assert found[0] == {
        "i": 2**64 - 1, "small": -128, "f": 1.0, "f4": float(np.float32(0.1)),
        "bad": None, "b": True,
        '이름 "x"': "안녕 😀", "time": "2024-01-31T09:30:00.120000",
        "utc": "2024-01-31T09:30:00.120Z", "day": "2024-01-31", "price": -1e-7,
        "list": [1.0, None], "deep": [[1], []], "object": {"a": 1, "말": ["x", '"']},
        "objects": [{"a": 1}, {"a": 2}], "nothing": None,
    }  # fmt: skip
    assert [row["object"] for row in found[1:]] == [None, {"a": None, "말": None}]
    assert [row["deep"] for row in found[1:]] == [None, [None]]
    assert [row["bad"] for row in found[1:]] == [None, None]
    assert repr([row["f"] for row in found]) == "[1.0, -0.0, 1e-07]"
    assert found[2]["day"] == "0001-01-01"
    # 소수는 1.0으로 적혀 있어야 다시 읽어도 소수다.
    again = gpp.read(tmp_path / "result.jsonl")
    assert again._schema.field("f").type == again._schema.field("price").type == pa.float64()


def test_every_letter(table, saved):
    letters = [chr(i) for i in range(1, 300)] + ['a"b\\c\nd', "\\u0041", "\u2028", "é" * 5000]
    assert [row["s"] for row in saved(table({"s": letters}))] == letters


def test_large_numbers_of_rows(table, saved):
    """여러 조각으로 나눠 만들어도 순서가 같다."""
    rng = np.random.default_rng(0)
    numbers = rng.normal(size=300_000)
    words = [f"글 {i}\n" for i in range(300_000)]
    lists = [[i] * (i % 3) for i in range(300_000)]
    objects = [{"i": i, "l": one} for i, one in enumerate(lists)]
    columns = {"x": numbers, "s": words, "l": lists, "o": objects}
    found = saved(table(columns).filter(col("x") > 0))
    assert [row["x"] for row in found] == numbers[numbers > 0].tolist()
    assert [row["s"] for row in found] == [w for w, x in zip(words, numbers, strict=True) if x > 0]
    assert [row["o"] for row in found] == [objects[i] for i in np.flatnonzero(numbers > 0)]
    assert [row["l"] for row in found] == [lists[i] for i in np.flatnonzero(numbers > 0)]


CHATS = [
    {
        "id": 1,
        "meta": {"b": 1, "a": [1, {"x": None}]},
        "chat": [{"role": "user", "말": '{"x": 1}'}],
    },
    {"id": 2, "meta": {}, "chat": []},
    {"id": 3, "meta": None, "chat": [{"role": "a"}, {"role": "b", "말": "😀\n"}]},
]


def test_objects_come_back_as_objects(lines, saved):
    data = lines(CHATS)
    assert saved(data) == CHATS
    assert saved(data.sort("id", descending=True)) == CHATS[::-1]
    found = saved(
        data.select(
            meta=gpp.when(col("id") > 1, col("meta")),
            last=col("chat")[-1],
            first=col("chat")[:1],
            pair=gpp.array(col("meta"), col("chat")[0]),
        )
    )
    for row, chat in zip(found, CHATS, strict=True):
        assert row["last"] == (chat["chat"] or [None])[-1]
        assert row["first"] == chat["chat"][:1]
        assert row["pair"] == [chat["meta"], (chat["chat"] or [None])[0]]
    assert [row["meta"] for row in found] == [None, {}, None]


def test_objects_through_the_other_steps(lines, saved):
    data = lines(CHATS)
    flat = saved(data.explode("chat").select("chat", before=col("meta").previous("id")))
    assert [row["chat"] for row in flat] == [*CHATS[0]["chat"], None, *CHATS[2]["chat"]]
    assert flat[-1]["before"] is None
    others = lines([{"id": 3, "more": {"z": 1}}], "other.jsonl")
    assert saved(data.join(others, on="id")) == [{**CHATS[2], "more": {"z": 1}}]
    grouped = saved(data.group_by("meta").agg(n=gpp.count()))
    assert [row["meta"] for row in grouped] == [row["meta"] for row in CHATS]
    assert saved(data.drop_duplicates("id")) == CHATS


def test_objects_inside_a_new_object(lines, saved):
    """새로 묶은 객체 안에서도 원래 객체였던 것만 객체로 적는다."""
    data = lines([{**row, "text": '{"a": 1}'} for row in CHATS])
    new = gpp.object(meta=col("meta"), text=col("text"), chat=col("chat"))
    made = data.select(
        "id", new=new, two=gpp.array(new, gpp.object(meta="[1]", text="", chat=[""]))
    )
    want = [{"meta": r["meta"], "text": '{"a": 1}', "chat": r["chat"]} for r in CHATS]
    found = saved(made)
    assert [row["new"] for row in found] == want
    assert [row["two"][0] for row in found] == want
    taken = (
        made.sort("id")
        .explode("two")
        .select(
            meta=col("new")["meta"],
            text=col("new")["text"],
            last=col("two")["chat"][-1],
            deep=gpp.object(a=col("new"))["a"]["meta"],
            either=gpp.when(col("id") > 1, col("new"), gpp.object(meta="", text="", chat=["1"])),
        )
    )
    for i, row in enumerate(saved(taken)):
        chat = CHATS[i // 2]
        assert row["meta"] == row["deep"] == chat["meta"]
        assert row["text"] == '{"a": 1}'
        assert row["last"] == ("" if i % 2 else (chat["chat"] or [None])[-1])
        assert row["either"] == (want[i // 2] if i > 1 else {"meta": "", "text": "", "chat": ["1"]})


def test_text_that_looks_like_json_stays_text(lines, table, saved):
    texts = ['{"a": 1}', "[1]", "5", "null", '"x"']
    assert [row["s"] for row in saved(lines([{"s": text} for text in texts]))] == texts
    assert [row["s"] for row in saved(table({"s": texts}))] == texts
    # 키로 꺼낸 것은 언제나 글자다. 구조화된 답을 가르치는 데이터의 content가 이렇다.
    data = lines([{"m": {"content": text}} for text in texts])
    assert [row["c"] for row in saved(data.select(c=col("m")["content"]))] == texts
    # 글자를 고치면 더는 객체가 아니다.
    changed = saved(lines(CHATS).select(meta=col("meta").replace("b", "c")))
    assert changed[1]["meta"] == "{}"


def test_mixed_columns(lines, saved):
    # 글자가 없으면 모두 적힌 그대로다.
    values = [1, 1.5, True, {"a": 1}, [1, "x"], None, 12345678901234567890]
    assert [row["x"] for row in saved(lines([{"x": v} for v in values]))] == values
    # 글자가 섞이면 "5"였는지 5였는지 알 수 없어서 객체와 목록만 되돌린다.
    values = ["글", 5, {"a": 1}, [1]]
    assert [row["x"] for row in saved(lines([{"x": v} for v in values]))] == [
        *("글", "5"),
        *({"a": 1}, [1]),
    ]
    # 숫자를 글자로 읽으라고 정했으면 글자로 저장한다.
    assert saved(lines([{"x": 5}], types={"x": str})) == [{"x": "5"}]
    late = lines([{"a": 1}, {"a": 2, "b": {"c": 1}}], types={"b": str})
    assert saved(late)[1] == {"a": 2, "b": {"c": 1}}


def test_several_files(lines, saved, tmp_path):
    folder = tmp_path / "parts"
    folder.mkdir()
    rows = [{"a": {"x": 1}, "b": 1}, {"a": None, "b": {"y": 2}}, {"b": "글"}]
    for i, row in enumerate(rows):
        (folder / f"{i}.jsonl").write_text(json.dumps(row))
    found = saved(gpp.read(folder))
    assert found == [
        {"a": {"x": 1}, "b": "1"},
        {"a": None, "b": {"y": 2}},
        {"a": None, "b": "글"},
    ]


def _anything(rng, depth=0):
    kinds = ["int", "float", "text", "bool", "null"] + ["list", "object"] * (depth < 3)
    kind = rng.choice(kinds)
    if kind == "list":
        return [_anything(rng, depth + 1) for _ in range(rng.randrange(4))]
    if kind == "object":
        return {_text(rng): _anything(rng, depth + 1) for _ in range(rng.randrange(4))}
    if kind == "null":
        return None
    if kind == "bool":
        return rng.random() < 0.5
    if kind == "text":
        return _text(rng)
    return rng.randrange(-(10**18), 10**18) if kind == "int" else rng.gauss(0, 1e5)


def _text(rng):
    return "".join(rng.choices('ab"\\/\n\t\x01{}[],: 가😀', k=rng.randrange(6)))


@pytest.mark.parametrize("seed", range(6))
def test_random_objects(lines, saved, seed):
    rng = random.Random(seed)
    rows = [
        {
            "object": {"k": _anything(rng)},
            "list": [{"k": _anything(rng)} for _ in range(rng.randrange(3))],
            "text": _text(rng),
        }
        for _ in range(rng.choice([1, 50, 2000]))
    ]
    texts = [json.dumps(row, ensure_ascii=rng.random() < 0.5) for row in rows]
    assert saved(lines(texts, chunk_size=rng.choice([1, 5000, 10**8]))) == rows


def test_same_bytes_everywhere(lines, tmp_path, device):
    data = [lines([*CHATS] * 500, chunk_size=size) for size in (3000, 10**8)]
    for i, one in enumerate(data):
        one.write(tmp_path / f"{i}.jsonl", device=device if i else "cpu", progress=False)
    assert (tmp_path / "0.jsonl").read_bytes() == (tmp_path / "1.jsonl").read_bytes()


@pytest.mark.parametrize("kind", [np.uint8, np.float32])
def test_arrays_become_nested_lists(table, tmp_path, kind):
    """그림은 줄과 칸의 목록으로, 소리는 숫자의 목록으로 적는다. 빈 칸은 null이다."""
    values = np.arange(24, dtype=kind).reshape(2, 12)
    data = table(
        {"x": from_rows(values, (2, 3, 2), np.array([True, False])), "n": pa.array([1, 2])}
    )
    data.write(tmp_path / "out.jsonl", progress=False)
    rows = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert rows == [{"x": values[0].reshape(2, 3, 2).tolist(), "n": 1}, {"x": None, "n": 2}]
    assert type(rows[0]["x"][0][0][0]) is (int if kind is np.uint8 else float)


def test_no_rows_and_other_name(lines, tmp_path):
    lines(CHATS).filter(col("id") > 9).write(tmp_path / "out.ndjson", progress=False)
    assert (tmp_path / "out.ndjson").read_bytes() == b""


@pytest.mark.parametrize(
    "column, message",
    [
        (pa.array([b"x"]), "바이너리"),
        (pa.array([[b"x"]]), "바이너리"),
        (pa.array([[("a", 1)]], pa.map_(pa.string(), pa.int64())), "맵"),
    ],
)
def test_what_cannot_be_saved_is_explained(table, tmp_path, column, message):
    with pytest.raises(gpp.FileFormatError, match=message):
        table({"x": column}).write(tmp_path / "out.jsonl", progress=False)
    assert not list(tmp_path.glob("out*"))


def test_float32_is_not_rounded_when_read_as_float64(table, saved):
    values = np.array([0.1, -439.246, -0.0, 1e-30, 1e18], dtype=np.float32)
    found = saved(table({"x": pa.array(values)}))
    assert [row["x"] for row in found] == values.astype(np.float64).tolist()
    assert repr(found[2]["x"]) == "-0.0"
