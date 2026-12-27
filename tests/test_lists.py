"""칸 하나에 든 목록과 객체. 기준은 파이썬의 list와 dict다."""

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import has_gpu

import gpuprep as gpp
from gpuprep import col, count, when
from gpuprep.evaluate import evaluate

TAGS = [["a", "나", None], [], None, ["b"], ["", "a"], [None], ["다", "라", "a", "b"]]
NUMBERS = [[1, 2, 3], None, [], [None, 3], [-1], [5, 5], [0]]
PEOPLE = [
    [{"name": "가", "age": 3}, {"name": None, "age": 4}],
    [],
    None,
    [None, {"name": "나", "age": None}],
    [{"name": "", "age": 0}],
    [{"name": "다", "age": 1}],
    [{"name": "라", "age": 2}],
]


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "lists.parquet"
    one = [None if people is None or not people else people[0] for people in PEOPLE]
    table = {"id": range(7), "tags": TAGS, "n": NUMBERS, "people": PEOPLE, "one": one}
    pq.write_table(pa.table(table), path, row_group_size=3)
    return gpp.read(path, chunk_size=1)


@pytest.fixture
def lines(tmp_path):
    def write(*rows):
        path = tmp_path / "lines.jsonl"
        text = (
            row if isinstance(row, str) else json.dumps(row, ensure_ascii=False) for row in rows
        )
        path.write_text("".join(f"{line}\n" for line in text))
        return gpp.read(path)

    return write


def results(rows, dataset):
    return [row["x"] for row in rows(dataset)]


@pytest.mark.parametrize(
    "expr, column, same",
    [
        (col("tags")[0], TAGS, lambda v: v[0] if v else None),
        (col("tags")[-1], TAGS, lambda v: v[-1] if v else None),
        (col("tags")[2], TAGS, lambda v: v[2] if len(v) > 2 else None),
        (col("tags")[:2], TAGS, lambda v: v[:2]),
        (col("tags")[1:], TAGS, lambda v: v[1:]),
        (col("tags")[-2:], TAGS, lambda v: v[-2:]),
        (col("tags")[-3:-1], TAGS, lambda v: v[-3:-1]),
        (col("tags")[3:1], TAGS, lambda v: v[3:1]),
        (col("tags").length(), TAGS, len),
        (col("tags").contains("a"), TAGS, lambda v: "a" in v),
        (col("tags").contains("없음"), TAGS, lambda v: False),
        (col("n").contains(3), NUMBERS, lambda v: 3 in v),
        (col("n").contains(3.0), NUMBERS, lambda v: 3 in v),
        (col("n").contains(2.5), NUMBERS, lambda v: False),
        (col("tags").join("-"), TAGS, lambda v: "-".join(t for t in v if t is not None)),
        (
            col("tags").join("-").split("-"),
            TAGS,
            lambda v: "-".join(filter(None.__ne__, v)).split("-"),
        ),
        (col("people")[0]["name"], PEOPLE, lambda v: v[0]["name"] if v and v[0] else None),
        (
            col("people")[-1]["age"] + 1,
            PEOPLE,
            lambda v: (
                v[-1] and v[-1]["age"] is not None and v[-1]["age"] + 1 or None if v else None
            ),
        ),
        (col("tags").is_null(), [[tags is None] for tags in TAGS], lambda v: v[0]),
    ],
    ids=repr,
)
def test_same_as_python(data, rows, expr, column, same):
    want = [None if values is None else same(values) for values in column]
    assert results(rows, data.select(x=expr)) == want


def test_nested_columns_stay_on_the_gpu(data, tmp_path, capsys):
    """GPU로 할 수 있는 작업이 말없이 CPU로 넘어가지 않는지."""
    if not has_gpu():
        pytest.skip("쓸 수 있는 NVIDIA GPU나 CuPy가 없음")
    work = (
        data.filter(col("id") >= 0)
        .with_columns(
            p=col("tags").previous("id"), w=when(col("id") > 2, col("n")), z=col("one")["age"]
        )
        .sort("id", descending=True)
        .explode("people")
        .with_columns(name=col("people")["name"], pair=gpp.array(col("id"), 0.5))
    )
    work.write(tmp_path / "x.parquet", device="gpu")
    shown = capsys.readouterr()
    assert "GPU + CPU" not in shown.out + shown.err


def test_every_step_carries_lists(data, rows):
    other = data.select("id", others=col("people"))
    got = rows(data.join(other, on="id").filter(col("id") != 1).sort("id", descending=True))
    assert [row["id"] for row in got] == [6, 5, 4, 3, 2, 0]
    for row in got:
        assert row["people"] == row["others"] == PEOPLE[row["id"]]
        assert (row["tags"], row["n"]) == (TAGS[row["id"]], NUMBERS[row["id"]])


def test_explode(data, rows):
    want = [(i, tag) for i, tags in enumerate(TAGS) for tag in tags or [None]]
    assert [(r["id"], r["tags"]) for r in rows(data.explode("tags"))] == want
    counted = data.explode("tags").group_by("tags").agg(rows=count()).sort("tags")
    assert rows(counted)[1] == {"tags": "a", "rows": 3}


def test_explode_repeats_long_text(tmp_path, rows, monkeypatch):
    """되풀이된 글이 한 번에 담을 양을 넘으면 나눠 내보낸다."""
    monkeypatch.setattr(gpp.steps.Explode, "BYTES_AT_ONCE", 100)
    path = tmp_path / "long.parquet"
    pq.write_table(pa.table({"t": ["가" * 500, "나"], "l": [list(range(50)), [7]]}), path)
    got = rows(gpp.read(path).explode("l"))
    assert [row["l"] for row in got] == [*range(50), 7]
    assert {row["t"] for row in got[:50]} == {"가" * 500}


def test_array(data, rows):
    x = gpp.array(col("id"), col("n")[0], 0.5)
    want = [[i, None if not n or n[0] is None else n[0], 0.5] for i, n in enumerate(NUMBERS)]
    assert results(rows, data.select(x=x)) == want


def test_object(data, rows):
    odd = {"top-k": col("n")[0], "말": col("tags")}
    got = results(rows, data.select(x=gpp.object(odd, id=col("id"), who="user", in_=[1, 2])))
    for i, row in enumerate(got):
        first = NUMBERS[i][0] if NUMBERS[i] else None
        want = {"top-k": first, "말": TAGS[i], "id": i, "who": "user", "in_": [1, 2]}
        assert row == want and list(row) == list(want)


@pytest.mark.parametrize(
    "expr, want",
    [
        (gpp.object(a=col("one"), b=1)["a"]["age"], lambda i: (PEOPLE[i] or [None])[0]),
        (gpp.object(a=1, b="가"), lambda i: {"a": 1, "b": "가"}),
        (gpp.object(a=gpp.object(b=col("id")))["a"]["b"], lambda i: i),
        (when(col("id") > 2, gpp.object(a=col("id"))), lambda i: {"a": i} if i > 2 else None),
        (
            when(col("id") > 2, gpp.object(a=col("id")), gpp.object(a=0)),
            lambda i: {"a": i if i > 2 else 0},
        ),
        (gpp.array(col("tags"), ["끝"]), lambda i: [TAGS[i], ["끝"]]),
        (gpp.array(col("one"), col("one"))[1], lambda i: (PEOPLE[i] or [None])[0]),
    ],
    ids=repr,
)
def test_objects_in_other_expressions(data, rows, expr, want):
    want = [want(i) for i in range(7)]
    if "age" in repr(expr):
        want = [one and one["age"] for one in want]
    assert results(rows, data.select(x=expr)) == want


def chat(*turns):
    return gpp.array(*(gpp.object(role=role, content=content) for role, content in turns))


def test_questions_and_answers_become_messages(tmp_path, rows):
    path = tmp_path / "qa.csv"
    path.write_text('system,q,a\n너는 요리사다,안녕,네\n,"줄\n""바꿈""",😀\n')
    turns = ("user", col("q")), ("assistant", col("a"))
    with_system = chat(("system", col("system")), *turns)
    data = gpp.read(path).select(
        messages=when(col("system").length() > 0, with_system, chat(*turns))
    )
    want = [
        [
            {"role": "system", "content": "너는 요리사다"},
            {"role": "user", "content": "안녕"},
            {"role": "assistant", "content": "네"},
        ],
        [{"role": "user", "content": '줄\n"바꿈"'}, {"role": "assistant", "content": "😀"}],
    ]
    assert [row["messages"] for row in rows(data)] == want
    last = data.explode("messages").select(x=col("messages")["content"])
    assert results(rows, last) == ["너는 요리사다", "안녕", "네", '줄\n"바꿈"', "😀"]


def test_objects_from_an_empty_table(tmp_path, rows):
    path = tmp_path / "empty.csv"
    path.write_text("q,a\n")
    data = gpp.read(path, types={"q": str, "a": str})
    x = gpp.array(gpp.object(a=col("q"), b=[1]), gpp.object(a="x", b=[2]))
    assert rows(data.with_columns(x=x, y=gpp.object(a=col("q"), b=["x"]))) == []


def test_objects_when_every_row_is_gone(data, rows):
    x = gpp.array(gpp.object(a=col("tags"), b=1), gpp.object(a=["x"], b=2))
    assert rows(data.filter(col("id") < 0).with_columns(x=x, y=gpp.object(a=col("one")))) == []


def test_bytes_and_times_in_an_object(tmp_path, rows):
    """바이너리가 든 객체는 GPU에서 다루지 못해 CPU가 이어받는다."""
    path = tmp_path / "bytes.parquet"
    when_ = pa.array([1, None], pa.timestamp("us", "UTC"))
    pq.write_table(pa.table({"b": [b"\xff\x00", None], "t": when_}), path)
    data = gpp.read(path)
    want = [{"b": b, "t": t} for b, t in zip([b"\xff\x00", None], when_.to_pylist(), strict=True)]
    assert results(rows, data.select(x=gpp.object(b=col("b"), t=col("t")))) == want
    assert results(rows, data.select(x=gpp.object(t=col("t"))["t"])) == when_.to_pylist()


def test_jsonl_lists(lines, rows):
    data = lines(
        {"a": [1, 2], "b": [1, 2.5], "c": [[True], []], "d": ['x\n"y', None], "e": []},
        '{"a": [ ], "b": null, "c": [ [false , null] ], "d": ["\\u00e9", "\\ud83d\\ude42"],"e":[]}',
        {"a": [None], "d": [{"k": [1]}, 3, True]},
    )
    kinds = [pa.list_(pa.int64()), pa.list_(pa.float64()), pa.list_(pa.list_(pa.bool_()))]
    assert data._schema.types == [*kinds, pa.list_(pa.string()), pa.list_(pa.string())]
    assert rows(data) == [
        {"a": [1, 2], "b": [1.0, 2.5], "c": [[True], []], "d": ['x\n"y', None], "e": []},
        {"a": [], "b": None, "c": [[False, None]], "d": ["é", "🙂"], "e": []},
        {"a": [None], "b": None, "c": None, "d": ['{"k": [1]}', "3", "true"], "e": None},
    ]


def test_messages(lines, rows):
    """대화로 된 학습 데이터에서 마지막 답을 꺼낸다."""
    data = lines(
        {"messages": [{"role": "user", "content": "안녕"}, {"role": "bot", "content": '네\n"응"'}]},
        {"messages": [{"role": "user", "content": None}]},
        {"messages": []},
    )
    last = col("messages")[-1]
    assert rows(data.select(who=last["role"], what=last["content"])) == [
        {"who": "bot", "what": '네\n"응"'},
        {"who": "user", "what": None},
        {"who": None, "what": None},
    ]


OBJECTS = [
    '{"k": 1, "s": "x"}',
    '{ "s" : "\\n\\u00e9" , "k" : [1, {"k": 2}] }',
    '{"k": 1, "k": "둘"}',
    '{"\\u006b": -0.5e3}',
    '{\n  "k": NaN\n}\n',
    '{"k": null}',
    "{}",
    "객체가 아닌 글",
    "",
    None,
]


def test_keys_of_objects_written_as_text(tmp_path, rows):
    path = tmp_path / "text.parquet"
    pq.write_table(pa.table({"t": OBJECTS}), path)
    data = gpp.read(path)
    want = ["1", '[1, {"k": 2}]', "둘", "-0.5e3", "NaN", None, None, None, None, None]
    assert len(want) == len(OBJECTS)
    assert results(rows, data.select(x=col("t")["k"])) == want
    assert results(rows, data.select(x=col("t")["s"]))[:2] == ["x", "\né"]
    # NaN이 없으면 GPU가 끝까지 읽는다.
    plain = data.filter(~col("t").contains("NaN"))
    assert results(rows, plain.select(x=col("t")["k"])) == [w for w in want[:-1] if w != "NaN"]


@pytest.mark.parametrize("broken", ['{"k": 1', '{"k" 1}', "{'k': 1}", '{"k": 01}', '{"k": 1} x'])
def test_broken_object(tmp_path, rows, broken):
    path = tmp_path / "text.parquet"
    pq.write_table(pa.table({"t": ['{"k": 1}', broken]}), path)
    with pytest.raises(gpp.ExpressionError, match="객체로 읽을 수 없는 글"):
        rows(gpp.read(path).select(x=col("t")["k"]))


def test_many_objects(tmp_path, rows):
    """여러 스레드가 나눠 읽을 만큼 많고, 긴 글이 앞에 몰려 있다."""
    texts = [json.dumps({"n": i, "t": "가" * (2000 if i < 500 else 5)}) for i in range(20_000)]
    path = tmp_path / "text.parquet"
    pq.write_table(pa.table({"t": texts}), path)
    data = gpp.read(path).select(x=col("t")["n"])
    assert results(rows, data) == [str(i) for i in range(20_000)]
    texts[15_000] = '{"n": 여기}'
    pq.write_table(pa.table({"t": texts}), path)
    with pytest.raises(gpp.ExpressionError, match='"n": 여기'):
        rows(gpp.read(path).select(x=col("t")["n"]))


NUMBERS_AS_TEXT = {
    "to_int": [
        "1",
        " -7 ",
        "+5",
        "",
        "NA",
        None,
        "007",
        "9223372036854775807",
        "-9223372036854775808",
    ],
    "to_float": [
        "1",
        "-0",
        ".5",
        "5.",
        "1e-3",
        "nan",
        "+2.5E10",
        "0.1",
        "123456789012345678901234",
        "inf",
    ],
}


@pytest.mark.parametrize("name", NUMBERS_AS_TEXT)
def test_text_to_number(tmp_path, rows, name):
    path = tmp_path / "text.parquet"
    texts = NUMBERS_AS_TEXT[name]
    pq.write_table(pa.table({"t": texts}), path)
    read = int if name == "to_int" else float
    want = [None if t in ("", "NA", "nan", None) else read(t) for t in texts]
    got = results(rows, gpp.read(path).select(x=getattr(col("t"), name)()))
    assert list(map(repr, got)) == list(map(repr, want))


@pytest.mark.parametrize(
    "name, bad", [("to_int", "1.5"), ("to_int", "0x1F"), ("to_int", "9" * 19), ("to_int", "1,000"),
                  # 파이썬은 4,300자리가 넘는 글자를 정수로 바꾸지 않는다.
                  ("to_int", "9" * 5000), ("to_float", "가" * 100_000),
                  ("to_int", "+-1"), ("to_float", "1.2.3"), ("to_float", "삼")]
)  # fmt: skip
def test_unreadable_number(tmp_path, rows, name, bad):
    path = tmp_path / "text.parquet"
    pq.write_table(pa.table({"t": ["1", bad, "2"]}), path)
    with pytest.raises(gpp.ExpressionError, match="읽을 수 없는 값") as caught:
        rows(gpp.read(path).select(x=getattr(col("t"), name)()))
    message = str(caught.value)
    if len(bad) <= 80:
        assert repr(bad) in message
    else:  # 칸 전체를 보여주면 오류를 읽을 수 없다.
        assert bad[:80] in message and len(message) < 300


def test_list_that_does_not_fit(tmp_path, rows):
    """앞부분을 보고 정한 자료형과 다른 항목이 뒤에 나온다."""
    path = tmp_path / "late.jsonl"
    filler = json.dumps({"a": [1, 2], "t": "x" * 200}) + "\n"
    path.write_text(filler * 8000 + '{"a": [1, 2.5]}\n' + filler * 5000)
    with pytest.raises(gpp.FileFormatError, match=r"정수 목록인데.*2.5.*소수 목록.*list\[float\]"):
        rows(gpp.read(path))
    got = rows(gpp.read(path, types={"a": list[float]}).filter(col("a").contains(2.5)))
    assert got[0]["a"] == [1.0, 2.5]
    assert rows(gpp.read(path, types={"a": str}))[8000]["a"] == "[1, 2.5]"


def test_lists_in_several_files(tmp_path, rows):
    for i, line in enumerate(['{"a": [1]}', '{"a": []}', '{"a": [0.5]}']):
        (tmp_path / "parts").mkdir(exist_ok=True)
        (tmp_path / "parts" / f"{i}.jsonl").write_text(line + "\n")
    assert rows(gpp.read(tmp_path / "parts")) == [{"a": [1.0]}, {"a": []}, {"a": [0.5]}]


@pytest.mark.parametrize(
    "kind",
    [
        pa.large_list(pa.large_string()),
        pa.list_(pa.string(), 2),
        pa.list_(pa.field("element", pa.string(), nullable=False)),
        pa.list_(pa.dictionary(pa.int32(), pa.string())),
    ],
    ids=str,
)
def test_other_ways_to_store_a_list(tmp_path, rows, kind):
    path = tmp_path / "x.parquet"
    pq.write_table(pa.table({"x": pa.array([["a", "b"], ["c", "d"]], kind)}), path)
    data = gpp.read(path)
    assert data._schema.field("x").type == pa.list_(pa.string())
    assert results(rows, data) == [["a", "b"], ["c", "d"]]


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda d: d.drop_duplicates(), "기준으로 쓸 수 없습니다"),
        (lambda d: d.group_by("tags").agg(rows=count()), "기준으로 쓸 수 없습니다"),
        (lambda d: d.join(d.select("tags"), on="tags"), "기준으로 쓸 수 없습니다"),
        (lambda d: d.explode("id"), "목록이 아니라"),
        (lambda d: d.select(x=col("one")["없음"]), "있는 키: .*age"),
        (lambda d: d.select(x=col("people")["없음"]), "있는 키: .*name"),
        (lambda d: d.select(x=col("n") + col("tags").length() + col("tags")), "숫자가 아닙니다"),
        (lambda d: d.filter(col("n") > 1), "contains"),
        (lambda d: d.select(x=col("id")[0]), "목록이 아닙니다"),
        (lambda d: d.select(x=col("n").contains("a")), "칸에 든 것은"),
        (lambda d: d.select(x=col("n").join(",")), "글자의 목록이 아닙니다"),
        (lambda d: d.select(x=col("n")[::2]), "건너뛸 수 없습니다"),
        (lambda d: d.select(x=col("n")[1.5]), "대괄호에는"),
        (lambda d: d.select(x=gpp.object()), "하나 이상"),
        (lambda d: d.select(x=gpp.object({1: col("id")})), "키는 문자열"),
        (
            lambda d: d.select(x=gpp.array(gpp.object(a=1), gpp.object(b=1))),
            r"키나 그 순서가 다릅니다: \(a\), \(b\)",
        ),
        (
            lambda d: d.select(x=gpp.array(gpp.object(a=1), gpp.object(a="1"))),
            "'a'에 든 자료형이 다릅니다: int64, string",
        ),
        (
            lambda d: d.select(x=when(col("id") > 1, gpp.object(a=1), gpp.object(a="1"))),
            "'a'에 든 자료형이 다릅니다",
        ),
        (lambda d: d.select(x=gpp.array(col("n"), col("tags"))), "서로 다릅니다"),
        (lambda d: d.select(x=gpp.array(col("n"), 1)), "서로 다릅니다"),
    ],
)
def test_errors_come_at_once(data, make, message):
    with pytest.raises(gpp.ExpressionError, match=message):
        make(data)


def test_csv_cannot_hold_lists(data, tmp_path):
    with pytest.raises(gpp.FileFormatError, match=r"목록이나 객체\(tags.*join"):
        data.write(tmp_path / "x.csv", progress=False)
    data.select("id", tags=col("tags").join("|")).write(tmp_path / "x.csv", progress=False)
    assert (tmp_path / "x.csv").read_text().splitlines()[1] == '0,"a|나"'


def test_gpu_reads_a_table_cut_from_the_middle():
    """메모리가 모자라면 표를 중간에서 자른다. libcudf의 몇몇 함수는 자른 자리를 잊는다."""
    if not has_gpu():
        pytest.skip("쓸 수 있는 NVIDIA GPU가 없음")
    from gpuprep.gpu.expr import Evaluator
    from gpuprep.gpu.table import GpuTable

    words = ["a/b", "/나/", None, "다", "a/b/c", "", "d/e"]
    table = pa.table({"words": words, "tags": TAGS, "n": NUMBERS})
    batch = table.combine_chunks().to_batches()[0]
    for expr in (
        col("words").split("/"),
        col("words").split("/")[-2],
        col("tags")[0],
        col("n")[-1],
        col("tags")[1:],
        col("tags").join(","),
        gpp.object(w=col("words"), t=col("tags"), n=1),
        gpp.array(gpp.object(w=col("words"), t=col("tags")), gpp.object(w="x", t=["y"])),
        col("n").contains(5),
        col("n").length(),
    ):
        right = evaluate(expr, batch).to_pylist()
        for first in range(7):
            cut = GpuTable.from_arrow(batch).rows(first, 7)
            assert Evaluator().evaluate([expr], cut)[0].to_arrow().to_pylist() == right[first:]


def test_gpu_objects_copy_sliced_fields_before_packing(device):
    if device != "gpu":
        pytest.skip("GPU의 잘린 열 처리 확인")
    import pylibcudf as plc

    from gpuprep.gpu import lists as gpu_lists
    from gpuprep.gpu.table import GpuColumn

    original = GpuColumn.from_arrow(pa.array(["앞", "가운데", "뒤"]))
    part = plc.copying.slice(original.data, [1, 3])[0]
    assert part.offset() == 1
    sliced = GpuColumn(part, pa.string())
    packed = gpu_lists.pack([sliced], pa.struct([("value", pa.string())]))
    # libcudf는 struct 자식이 중간부터 시작하면 일부 연산에서 다른 행을 읽는다.
    assert packed.data.child(0).offset() == 0
    assert packed.to_arrow().to_pylist() == [{"value": "가운데"}, {"value": "뒤"}]
