"""한 번에 계산하는 커널이 CPU와 같은 답을 내는지 무작위 식으로 확인한다."""

import random

import numpy as np
import pyarrow as pa
import pytest
from conftest import has_gpu

import gpuprep as gpp
from gpuprep import col, when

pytestmark = pytest.mark.skipif(not has_gpu(), reason="쓸 수 있는 NVIDIA GPU나 CuPy가 없음")

ROWS = 3001


def table(random_numbers):
    def column(values, kind):
        return pa.array(values, kind, mask=random_numbers.random(ROWS) < 0.2)

    integers = random_numbers.integers
    words = np.array(["", "a", "ab", "한글", "abcdefgh"], object)
    return pa.record_batch(
        {
            "i8": column(integers(-128, 128, ROWS), pa.int8()),
            "i32": column(integers(-1000, 1000, ROWS), pa.int32()),
            "i64": column(integers(-(10**6), 10**6, ROWS), pa.int64()),
            "u16": column(integers(0, 65536, ROWS), pa.uint16()),
            "u32": column(integers(0, 2**32, ROWS), pa.uint32()),
            "f32": column(random_numbers.normal(size=ROWS).astype(np.float32), pa.float32()),
            "f64": column(
                random_numbers.choice([0.0, -0.0, 1.5, np.nan, np.inf, -2.25], ROWS), pa.float64()
            ),
            "yes": column(random_numbers.random(ROWS) < 0.5, pa.bool_()),
            "text": column(random_numbers.choice(words, ROWS), pa.string()),
            "raw": column([random_numbers.bytes(n) for n in integers(0, 9, ROWS)], pa.binary()),
        }
    )


def number(rng, depth):
    if depth == 0 or rng.random() < 0.2:
        names = ["i8", "i32", "i64", "u16", "u32", "f32", "f64"]
        return rng.choice([col(rng.choice(names)), col(rng.choice(names)), rng.randrange(-9, 9)])
    kind = rng.randrange(8)
    left, right = number(rng, depth - 1), number(rng, depth - 1)
    if isinstance(left, int):
        left = col("i32")
    if kind < 4:
        return [left + right, left - right, left * right, left / right][kind]
    if kind == 4:
        return when(condition(rng, depth - 1), left, right)
    if kind == 5:
        return when(condition(rng, depth - 1), left)
    if kind == 6:
        return -left
    return rng.choice([col("raw").uint(rng.randrange(4), rng.randrange(1, 5)), col("text").size()])


def condition(rng, depth):
    kind = rng.randrange(8)
    if depth and kind < 3:
        left, right = condition(rng, depth - 1), condition(rng, depth - 1)
        return [left & right, left | right, ~left][kind]
    if kind == 3:
        return col("yes")
    if kind == 4:
        return col(rng.choice(["text", "i64", "f64", "raw"])).is_null()
    if kind == 5:
        return rng.choice([col("text") == "ab", col("text") != "한글", col("raw") == b""])
    left, right = number(rng, max(depth - 1, 0)), number(rng, 0)
    if isinstance(left, int):
        left = col("i8")
    return rng.choice([left < right, left <= right, left > right, left == right, left != right])


def same(a, b):
    """빈 값의 위치와 값의 비트까지 같은지. NaN끼리는 같다고 본다."""
    if a.type != b.type or not a.is_null().equals(b.is_null()):
        return False
    if not pa.types.is_floating(a.type):
        return a.equals(b)
    a, b = (np.asarray(c.fill_null(0.0)) for c in (a, b))
    return np.array_equal(a, b, equal_nan=True) and np.array_equal(
        np.signbit(a[~np.isnan(a)]), np.signbit(b[~np.isnan(b)])
    )


@pytest.mark.parametrize("seed", range(8))
def test_random_expressions(seed):
    from gpuprep.evaluate import evaluate
    from gpuprep.gpu.expr import Evaluator
    from gpuprep.gpu.fused import can_fuse
    from gpuprep.gpu.table import GpuTable

    rng = random.Random(seed)
    batch = table(np.random.default_rng(seed))
    on_gpu = GpuTable.from_arrow(batch)
    fused = 0
    for _ in range(12):
        exprs, expected = [], []
        while len(exprs) < 6:
            expr = number(rng, 3) if rng.random() < 0.5 else condition(rng, 3)
            if isinstance(expr, int):
                continue
            try:
                answer = evaluate(expr, batch)
            except (TypeError, gpp.ExpressionError, pa.ArrowException):
                continue  # 넘치거나 자료형이 맞지 않는 식
            exprs.append(expr)
            expected.append(answer)
        fused += sum(can_fuse(expr, batch.schema) for expr in exprs)
        try:
            results = list(Evaluator().evaluate(exprs, on_gpu))
        except Exception as error:
            raise AssertionError(exprs) from error
        for expr, answer, result in zip(exprs, expected, results, strict=True):
            got = GpuTable({"x": result}).to_batches()[0].column(0)
            assert same(got, answer), f"{expr!r}"
    assert fused > 40, "커널이 거의 쓰이지 않았다"


BIG = 2**63
VALUES = {
    pa.int8(): [0, 1, -128, 127],
    pa.int32(): [0, -1, 2**24 + 1, 2**31 - 1, -(2**31)],
    pa.int64(): [0, 1, -1, 2**24 + 1, 2**53, 2**53 + 1, -(2**53) - 1, BIG - 1, -BIG],
    pa.uint8(): [0, 255],
    pa.uint32(): [0, 2**24 + 1, 2**32 - 1],
    pa.uint64(): [0, 1, 2**53 + 1, BIG, 2**64 - 1],
    pa.float32(): [0.0, -0.0, 0.1, 1e-45, 2.0**24, np.nan, np.inf, 3e38],
    pa.float64(): [0.0, -0.0, 0.1, 5e-324, 2.0**53, np.nan, -np.inf, 1.7e308],
    pa.bool_(): [True, False],
    pa.date32(): [0, -1, 20000, 2**31 - 1],
    pa.timestamp("ns"): [0, 1, 1 - BIG, BIG - 1, 1700000000123456789],
    pa.timestamp("us"): [0, -1, 1700000000123456, 2**62],
    pa.timestamp("s", "UTC"): [0, 1700000000, 2**40],
    pa.string(): ["", "a", "한"],
    pa.binary(): [b"", b"a", b"\0"],
}
OPERATIONS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
    "<": lambda a, b: a < b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    "&": lambda a, b: a & b,
    "|": lambda a, b: a | b,
    "when": lambda a, b: when(col("yes"), a, b),
}


@pytest.mark.parametrize("left", VALUES, ids=str)
def test_every_pair_of_types(left):
    """모든 자료형 짝에 모든 연산. 값마다 따로 보아 오류가 나는지까지 CPU와 같아야 한다."""
    from gpuprep.evaluate import evaluate
    from gpuprep.gpu.expr import Evaluator
    from gpuprep.gpu.table import GpuTable, NotOnGpu

    def on_cpu(expr, batch):
        try:
            return evaluate(expr, batch)
        except gpp.ExpressionError:
            return None

    def on_gpu(expr, batch):
        try:
            [result] = Evaluator().evaluate([expr], GpuTable.from_arrow(batch))
        except (gpp.ExpressionError, pa.ArrowException):
            return None
        return GpuTable({"x": result}).to_batches()[0].column(0)

    for right in VALUES:
        pairs = [
            (a, b, y)
            for a in [None, *VALUES[left]]
            for b in [None, *VALUES[right]]
            for y in (True, False)
        ]
        rows = [dict(zip(("a", "b", "yes"), pair, strict=True)) for pair in pairs]
        schema = pa.schema({"a": left, "b": right, "yes": pa.bool_()})
        batch = pa.RecordBatch.from_pylist(rows, schema=schema)
        for name, make in OPERATIONS.items():
            expr = make(col("a"), col("b"))
            if on_cpu(expr, batch.slice(0, 0)) is None:
                continue  # 자료형이 맞지 않는 식은 write() 전에 걸러진다.
            rows = [batch.slice(i, 1) for i in range(len(batch))]
            fine = pa.array([on_cpu(expr, row) is not None for row in rows])
            where = f"{left} {name} {right}"
            try:
                kept = batch.filter(fine)
                assert same(on_gpu(expr, kept), on_cpu(expr, kept)), where
                for row, ok in zip(rows, fine.to_pylist(), strict=True):
                    assert ok or on_gpu(expr, row) is None, (where, row.to_pylist())
            except NotOnGpu:
                pass


def test_far_bytes_and_long_words():
    """글자를 읽는 위치를 레지스터 번호로 잘못 쓰면 GPU가 죽는다."""
    from gpuprep.evaluate import evaluate
    from gpuprep.gpu.expr import Evaluator
    from gpuprep.gpu.table import GpuTable

    long = "가나다" * 700
    raw = pa.array([bytes(range(256)) * 20, b"short", None, b""] * 500, pa.binary())
    batch = pa.record_batch({"raw": raw, "text": [long, long[:-1], None, "a"] * 500})
    exprs = [
        col("raw").uint(at, 4) for at in (0, 47, 48, 200, 5000, 5117, 10**6, 2**31 - 5, 2**31 - 1)
    ]
    exprs += [col("text") == long, col("text") != "a", col("text") == "b" * 3000 + "a"]
    exprs += [col("text") == f"{number:050}" for number in range(100)]
    results = Evaluator().evaluate(exprs, GpuTable.from_arrow(batch))
    for expr, result in zip(exprs, results, strict=True):
        got = GpuTable({"x": result}).to_batches()[0].column(0)
        assert got.equals(evaluate(expr, batch)), repr(expr)[:80]


def test_repeated_work_is_done_once():
    from gpuprep.gpu.fused import OP, Program

    schema = pa.schema({"a": pa.int32(), "b": pa.float64(), "t": pa.string()})
    x = col("a") * 2 + 1
    program = Program([x, x / col("b"), (col("t") == "yes") & (x == 1), col("t") != "yes"], schema)
    steps = program._instructions["op"].tolist()
    assert [steps.count(OP[name]) for name in ("MUL", "ADD", "TEXT_EQ")] == [1, 1, 1]


def everything():
    """여러 자료형이 든 표."""
    from gpuprep.arrays import from_rows

    rng = np.random.default_rng(3)
    rows = 700
    gone = rng.random(rows) < 0.2
    numbers = [None if g else rng.integers(-9, 9, rng.integers(0, 5)).tolist() for g in gone]
    pictures = rng.integers(0, 256, (rows, 2, 3, 3), np.uint8)
    words = [None, "", "a", "가나다", " Ab ", "x,y,,z", "12", "b" * 90]
    return pa.record_batch(
        {
            "i": pa.array(rng.integers(-99, 99, rows), pa.int32(), mask=rng.random(rows) < 0.2),
            "f": pa.array(rng.choice([0.0, -0.0, 1.5, np.nan, 7.25], rows), mask=gone),
            "yes": pa.array(rng.random(rows) < 0.5, mask=rng.random(rows) < 0.2),
            "t": pa.array(rng.choice(np.array(words, object), rows), pa.string()),
            "u": pa.array(rng.choice(np.array(words, object), rows), pa.string()),
            "raw": pa.array([rng.bytes(n) for n in rng.integers(0, 20, rows)], pa.binary()),
            "day": pa.array(rng.integers(-9999, 30000, rows).astype(np.int32), pa.date32()),
            "ms": pa.array(rng.integers(0, 10**12, rows), pa.timestamp("ms"), mask=gone),
            "us": pa.array(rng.integers(0, 10**15, rows), pa.timestamp("us")),
            "list": pa.array(numbers, pa.list_(pa.int16())),
            "real": pa.array(numbers, pa.list_(pa.float32())),
            "words": pa.array([["a", "B c", None][: r % 4] for r in range(rows)]),
            "deep": pa.array([[[1, 2], [], None, [3]][: r % 5] for r in range(rows)]),
            "image": from_rows(pictures, (2, 3, 3), ~gone),
            "sound": from_rows(rng.random((rows, 4), np.float32), (4,), ~gone),
        }
    )


ON_THE_GPU = [
    col("image") / 255,
    (col("image") / 255 - [0.5, 0.25, 0.125]) / [1.0, 2.0, 4.0],
    col("image") * col("i"),
    col("image") > 128,
    (col("image") > 128).contains(True),
    col("sound") * col("sound") + 1,
    when(col("sound") > 0.5, col("sound"), 0.0),
    col("sound").length(),
    col("image").to_int(16),
    col("list") * 2 + col("i"),
    (col("list") % 5).to_text(),
    -col("real"),
    col("list") == col("list"),
    col("list").pad(3, -1),
    col("real").pad(6),
    col("list").contains(3),
    col("words").lower(),
    col("words").starts_with("B"),
    col("words").is_null(),
    col("deep") + 1,
    col("deep")[0] * 2,
    when(col("yes"), col("sound")),
    when(col("yes"), col("image"), col("image")),
    when(col("yes"), col("list"), col("list")[:1]),
    when(col("yes"), col("t"), "없음"),
    when(col("i") > 3, "큼", None),
    when(col("yes"), col("day"), col("ms")),
    when(col("yes"), col("ms"), col("us")),
    col("us") - col("ms"),
    col("ms") - col("day"),
    col("day") < col("us"),
    col("ms").clip(col("day")),
    col("yes") == 1,
    col("yes") < col("f"),
    col("t") + "-" + col("u"),
    col("t") < col("u"),
    col("t") >= "a",
    col("t").strip().lower() == "ab",
    col("t").strip().size(),
    col("t")[:2],
    col("t")[1:3],
    col("i").to_text() + col("yes").to_text(),
    col("i").is_in([1, 2, 5]),
    col("i").is_in(range(-50, 50)),
    col("f").is_in([0, 7.25, float("nan")]),
    col("f").is_in([n / 4 for n in range(100)]),
    col("t").is_in(["a", "가나다"]),
    col("t").is_in(["a", *map(str, range(100))]),
    col("t").hash(10),
    col("raw").hash(1000, 7),
    col("ms").hash(97),
    col("day").hash(97),
    gpp.random(5, "t", "i"),
    gpp.array(col("i"), 1.5, None),
    gpp.object(role="user", content=col("t")),
    col("ms").hour() + col("day").weekday() * 24,
    col("ms").date(),
    (col("ms").second() / 60).to_float(32),
    col("i").to_int(8),
    col("i").to_float(32) ** 2,
]


@pytest.mark.parametrize("expr", ON_THE_GPU, ids=repr)
def test_stays_on_the_gpu_and_agrees(expr):
    from gpuprep.evaluate import evaluate
    from gpuprep.gpu.expr import Evaluator
    from gpuprep.gpu.table import GpuTable

    batch = everything()
    for part in (batch, batch.slice(13, 101), batch.slice(0, 0)):
        evaluator = Evaluator()
        [found] = evaluator.evaluate([expr], GpuTable.from_arrow(part))
        [answer] = GpuTable({"x": found}).to_batches()
        want = evaluate(expr, part)
        want.validate(full=True)
        assert answer.column(0).type == want.type
        assert repr(answer.column(0).to_pylist()) == repr(want.to_pylist())
        assert not evaluator.used_cpu


def test_mistakes_say_the_same():
    """값 때문에 나는 오류는 CPU가 다시 계산해 같은 말로 알린다."""
    from gpuprep.evaluate import evaluate
    from gpuprep.gpu.expr import Evaluator
    from gpuprep.gpu.table import GpuTable

    batch = pa.record_batch(
        {
            "big": [2**62, 1],
            "far": [300.5, float("nan")],
            "a": pa.array([[1, 2], [3]]),
            "b": pa.array([[1], [3]]),
            "t": ["1", "x"],
        }
    )
    wrong = [
        col("big") * 4,
        col("far").to_int(8),
        col("far").to_int(),
        col("a") + col("b"),
        col("a") * [1, 2],
        col("t").to_int(),
        col("t").to_datetime(),
        gpp.when(col("big") > 1, col("big") * 4, 0),
    ]
    for expr in wrong:
        with pytest.raises(gpp.ExpressionError) as on_cpu:
            evaluate(expr, batch)
        with pytest.raises(gpp.ExpressionError) as on_gpu:
            Evaluator().evaluate([expr], GpuTable.from_arrow(batch))
        assert str(on_cpu.value) == str(on_gpu.value)


def test_widened_float32_can_be_combined_with_float64(tmp_path, device):
    import pyarrow.parquet as pq

    import gpuprep as gpp
    from gpuprep import col

    path = tmp_path / "mixed.parquet"
    small = pa.array([0.1, None, -0.0, 1e-38], pa.float32())
    large = pa.array([2.0, 3.0, 4.0, 5.0], pa.float64())
    pq.write_table(pa.table({"small": small, "large": large}), path)
    data = gpp.read(path)
    widened = data.select(widened=col("small").to_float()).to_arrow(progress=False, device=device)
    assert widened.schema.field("widened").type == pa.float64()
    assert widened.column("widened").to_pylist() == small.cast(pa.float64()).to_pylist()
    # 별도 작업으로 실행해야 자료형을 잘못 넓힐 때 전체 단계가 CPU로 넘어가지 않는다.
    result = data.select(pair=gpp.array(col("large"), col("small"))).to_arrow(
        progress=False, device=device
    )
    assert result.column("pair").to_pylist() == [
        [a, b] for a, b in zip(large.to_pylist(), small.to_pylist(), strict=True)
    ]
