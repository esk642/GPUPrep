"""로그, 제곱근, 반올림 같은 함수. 정답은 60자리로 계산한 값과 파이썬의 math다."""

import math
from decimal import Context, Decimal, localcontext

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from conftest import has_gpu

import gpuprep as gpp
from gpuprep import col
from gpuprep.elementary import _BITS, NAMES
from gpuprep.evaluate import evaluate

SPECIAL = [0.0, -0.0, 1.0, -1.0, math.inf, -math.inf, math.nan, None, 5e-324, 1.8e308 / 2, 1e-310]


@pytest.fixture
def results(tmp_path, rows):
    """values를 x열로 저장해 식을 계산한 결과."""

    def compute(expr, values, kind=None):
        path = tmp_path / "numbers.parquet"
        pq.write_table(pa.table({"x": pa.array(values, kind)}), path)
        return [row["y"] for row in rows(gpp.read(path).select(y=expr))]

    return compute


def exact(name, value):
    """충분히 많은 자리로 계산한 답."""
    with localcontext(Context(prec=60, Emax=10**6, Emin=-(10**6))):
        number = Decimal(value)
        if name == "exp":
            return number.exp()
        if name == "log1p":
            return (1 + number).ln()
        return number.ln() / (Decimal(name.removeprefix("log") or 1).ln() if name != "log" else 1)


def circle(value):
    """충분히 많은 자리로 계산한 (사인, 코사인). value는 유리수로 정확히 바꾼 소수다."""
    with localcontext(Context(prec=400, Emax=10**6, Emin=-(10**6))):

        def slope(n):  # 1/n의 아크탄젠트
            total = term = Decimal(1) / n
            step = 1
            while abs(term) > Decimal(10) ** -395:
                term, step = -term / (n * n), step + 2
                total += term / step
            return total

        circle.pi = getattr(circle, "pi", None) or 4 * (4 * slope(5) - slope(239))
        angle = Decimal(value) % (2 * circle.pi)
    with localcontext(Context(prec=60, Emax=10**6, Emin=-(10**6))):
        angle, term, sums = +angle, Decimal(1), [Decimal(0), Decimal(0)]
        for step in range(1, 90):
            sums[step % 2] += term if (step - 1) % 4 < 2 else -term
            term = term * angle / step
        return sums[0], sums[1]


def test_waves_are_right_even_far_away(results):
    rng = np.random.default_rng(4)
    numbers = np.r_[
        rng.uniform(-10, 10, 700),
        rng.uniform(-2e6, 2e6, 300),
        rng.integers(0x3E0 << 52, 0x7FE << 52, 600).view(np.float64),
        # π/2의 배수 둘레는 앞자리가 지워져 틀리기 쉽다.
        [k * math.pi / 2 for k in (1, 2, 3, 4, 1000, 10**6, 10**9, 10**15)],
        [6381956970095103 * 2.0**797, 1647098.99, 1647099.0, 1647099.01],
    ]
    waves = zip(results(col("x").sin(), numbers), results(col("x").cos(), numbers), strict=True)
    for value, pair in zip(numbers.tolist(), waves, strict=True):
        for found, answer in zip(pair, circle(value), strict=True):
            assert abs(Decimal(found) - answer) < Decimal(math.ulp(float(answer))), value


def test_the_long_constant_is_two_over_pi():
    circle(0.0)
    with localcontext(Context(prec=395)):
        assert abs(Decimal(_BITS) / 2**1280 - 2 / circle.pi) < Decimal(2) ** -1279


def test_power(tmp_path, rows):
    rng = np.random.default_rng(5)
    base = np.r_[rng.integers(1, 0x7FE << 52, 1000).view(np.float64), rng.uniform(0, 5, 1000)]
    base = np.r_[base, 1 + rng.normal(size=1000) * 10.0 ** rng.integers(-15, -1, 1000)]
    base = base[base != 1]
    with np.errstate(all="ignore"):
        wanted = rng.uniform(-744, 709, len(base))  # 답의 로그. 지수를 여기에 맞춘다.
        exponent = np.where(rng.random(len(base)) < 0.7, wanted / np.log(base), rng.normal(size=1))
    path = tmp_path / "pairs.parquet"
    pq.write_table(pa.table({"x": base, "y": exponent}), path)
    found = [row["z"] for row in rows(gpp.read(path).select(z=col("x") ** col("y")))]
    with localcontext(Context(prec=60, Emax=10**6, Emin=-(10**6))):
        for x, y, z in zip(base.tolist(), exponent.tolist(), found, strict=True):
            answer = (Decimal(y) * Decimal(x).ln()).exp()
            if math.isfinite(z):
                assert abs(Decimal(z) - answer) < Decimal(math.ulp(float(answer))), (x, y)
            else:
                assert answer > Decimal(1.79e308), (x, y)


def test_power_of_special_values(tmp_path, rows):
    """C 표준이 정한 답이고, 파이썬의 math.pow가 그것을 따른다."""
    numbers = [0.0, -0.0, 1.0, -1.0, 0.5, -2.0, -3.0, 4.0, 1e300, 5e-324, 2.0**53, -(2.0**70)]
    numbers += [math.inf, -math.inf, math.nan]
    pairs = [(x, y) for x in numbers for y in numbers]
    path = tmp_path / "pairs.parquet"
    pq.write_table(pa.table({"x": [x for x, _ in pairs], "y": [y for _, y in pairs]}), path)
    found = [row["z"] for row in rows(gpp.read(path).select(z=col("x") ** col("y")))]
    for (x, y), z in zip(pairs, found, strict=True):
        try:
            answer = math.pow(x, y)
        except OverflowError:
            answer = -math.inf if x < 0 and math.fmod(y, 2) else math.inf
        except ValueError:  # 0의 음수 제곱은 inf, 음수의 소수 제곱은 NaN
            odd = abs(y) < 2**53 and y % 2 == 1
            answer = math.copysign(math.inf, x if odd else 1) if x == 0 else math.nan
        assert repr(z) == repr(answer), (x, y)


def test_whole_powers_stay_integers(results):
    x = col("x")
    assert results(x**3, [-3, None, 2_000_000], pa.int32()) == [-27, None, 8 * 10**18]
    assert results(x**0, [0, 5, None]) == [1, 1, None]
    assert results(x**63, [-2, 1, 0]) == [-(2**63), 1, 0]
    # 지수가 음수거나 열이면 소수다.
    assert results(x**-1, [2, 4]) == [0.5, 0.25]
    assert results(2**x, [-1, 10, None]) == [0.5, 1024.0, None]
    assert results(x**2, [1.1, None]) == [1.1 * 1.1, None]
    with pytest.raises(gpp.ExpressionError, match="overflow"):
        results(x**3, [1, 3_000_000])


def test_remainder_follows_the_divisor(tmp_path, rows):
    whole = [7, -7, 0, -(2**63), 2**63 - 1, None]
    small = [7.5, -7.5, 0.0, -0.0, 1e300, 5e-324, math.inf, math.nan, None]
    path = tmp_path / "pairs.parquet"
    for left, right in ((whole, [3, -3, -1, 1, None]), (small, [*small, 0.1, -3.0, -math.inf])):
        pairs = [(a, b) for a in left for b in right]
        pq.write_table(pa.table({"a": [a for a, _ in pairs], "b": [b for _, b in pairs]}), path)
        found = [row["r"] for row in rows(gpp.read(path).select(r=col("a") % col("b")))]
        for (a, b), r in zip(pairs, found, strict=True):
            if a is None or b is None:
                assert r is None
            elif not b or a == math.inf:
                assert math.isnan(r)
            else:
                assert repr(r) == repr(a % b), (a, b)


def test_remainder_with_constants(results):
    x = col("x")
    assert results(x % 10, [13, -1, None]) == [3, 9, None]
    assert results(100 % x, [7, 0, None]) == [2, None, None]  # 0으로 나눈 나머지는 없다.
    assert results(x % 0, [7, 0]) == [None, None]
    assert results(x % 0.5, [1, 2]) == [0.0, 0.0]
    assert results(x % 10, [13, 2**62], pa.uint64()) == [3, 2**62 % 10]


def test_empty_values_stay_in_their_rows():
    """빈 값 표시를 비트 그대로 물려받는다. 잘라 온 열과, 열 두 개를 쓰는 식에서도 맞다."""
    rng = np.random.default_rng(6)
    columns = {"n": rng.integers(-9, 9, 1000), "k": rng.integers(-2, 3, 1000)}
    columns |= {"x": rng.normal(size=1000), "y": rng.normal(size=1000)}
    full = {name: pa.array(values) for name, values in columns.items()}
    holes = {name: rng.random(1000) < 0.2 for name in columns}
    batch = pa.record_batch({name: pa.array(columns[name], mask=holes[name]) for name in columns})
    n, k, x, y = map(col, "nkxy")
    nothing = gpp.when(False, 1)
    for expr, used in [
        (x.exp(), "x"),
        (n % k, "nk"),
        (n % 3, "n"),
        (7 % k, "k"),
        (x % y, "xy"),
        (x.abs() ** y, "xy"),
        (x**2, "x"),
        (x**nothing, None),
        (n % nothing, None),
    ]:
        answer = evaluate(expr, pa.record_batch(full)).to_pylist()
        empty = np.any([holes[name] for name in used], axis=0) if used else np.ones(1000, bool)
        if "k" in (used or ""):
            empty = empty | (columns["k"] == 0)
        expected = [None if gone else value for gone, value in zip(empty, answer, strict=True)]
        found = evaluate(expr, batch)
        assert found.to_pylist() == expected and found.null_count == empty.sum(), expr
        for first in (0, 3, 8, 501):
            assert evaluate(expr, batch.slice(first, 333)).equals(found.slice(first, 333)), expr


def test_large_unsigned_integers(results):
    x = col("x")
    assert results(x.sqrt(), [4, 9], pa.uint64()) == [2.0, 3.0]
    assert results(x**2, [3, 4], pa.uint64()) == [9, 16]


@pytest.mark.parametrize("name", ["log", "log2", "log10", "log1p", "exp"])
def test_last_digit_is_off_by_one_at_most(name, results):
    rng = np.random.default_rng(3)
    if name == "exp":
        numbers = np.r_[rng.uniform(-745, 709.7, 1000), rng.normal(size=1000)]
    else:
        any_size = rng.integers(1, 0x7FE << 52, 1000).view(np.float64)
        near_one = 1 + rng.normal(size=1000) * 10.0 ** rng.integers(-15, -1, 1000)
        numbers = np.r_[any_size, near_one]
    if name == "log1p":
        numbers = np.r_[numbers[numbers > 1e-20], rng.uniform(-1, 1, 1000)]
    answers = results(getattr(col("x"), name)(), numbers)
    for value, found in zip(numbers.tolist(), answers, strict=True):
        answer = exact(name, value)
        assert abs(Decimal(found) - answer) < Decimal(math.ulp(float(answer))), value


def test_powers_have_exact_logs(results):
    powers = list(range(-1074, 1024))
    assert results(col("x").log2(), [2.0**p for p in powers]) == powers
    powers = list(range(-22, 23))
    assert results(col("x").log10(), [float(f"1e{p}") for p in powers]) == powers


@pytest.mark.parametrize(
    "name, answers",
    [
        ("abs", [0.0, 0.0, 1.0, 1.0, math.inf, math.inf]),
        ("sqrt", [0.0, -0.0, 1.0, math.nan, math.inf, math.nan]),
        ("floor", [0.0, -0.0, 1.0, -1.0, math.inf, -math.inf]),
        ("ceil", [0.0, -0.0, 1.0, -1.0, math.inf, -math.inf]),
        ("round", [0.0, -0.0, 1.0, -1.0, math.inf, -math.inf]),
        ("log", [-math.inf, -math.inf, 0.0, math.nan, math.inf, math.nan]),
        ("log2", [-math.inf, -math.inf, 0.0, math.nan, math.inf, math.nan]),
        ("log10", [-math.inf, -math.inf, 0.0, math.nan, math.inf, math.nan]),
        ("log1p", [0.0, -0.0, math.log(2), -math.inf, math.inf, math.nan]),
        ("exp", [1.0, 1.0, math.e, 1 / math.e, math.inf, 0.0]),
        ("sin", [0.0, -0.0, math.sin(1), -math.sin(1), math.nan, math.nan]),
        ("cos", [1.0, 1.0, math.cos(1), math.cos(1), math.nan, math.nan]),
    ],
)
def test_special_values(name, answers, results):
    found = results(getattr(col("x"), name)(), SPECIAL[:8])
    for ours, answer in zip(found, [*answers, math.nan, None], strict=True):
        near = answer and math.isfinite(answer) and abs(ours - answer) <= math.ulp(answer)
        assert near or repr(ours) == repr(answer)


def test_round_goes_to_the_even_side(results):
    numbers = [0.5, 1.5, 2.5, -0.5, -1.5, 1234.5678, 2.0**52 + 1, 1e300]
    assert results(col("x").round(), numbers) == np.round(numbers).tolist()
    assert results(col("x").round(2), numbers[:6]) == np.round(numbers[:6], 2).tolist()
    # 곱했다가 나누면 끝자리가 달라질 만큼 큰 수는 그대로 둔다.
    assert results(col("x").round(15), numbers[5:]) == numbers[5:]


def test_integers_stay_integers(results):
    assert results(col("x").abs(), [-3, None, 5, -128], pa.int8()) == [3, None, 5, 128]
    for name in ("floor", "ceil", "round"):
        assert results(getattr(col("x"), name)(), [2**60 + 1, -7]) == [2**60 + 1, -7]
    assert results(col("x").sqrt(), [9, 2]) == [3.0, math.sqrt(2)]


def test_too_large_absolute_value_stops(results):
    with pytest.raises(gpp.ExpressionError, match="overflow"):
        results(col("x").abs(), [1, -(2**63)])


def test_clip(results):
    numbers = [-5.0, 0.5, 7.0, math.nan, None, math.inf]
    x = col("x")
    assert results(x.clip(0, 1), numbers)[:3] == [0.0, 0.5, 1.0]
    assert math.isnan(results(x.clip(0, 1), numbers)[3])
    assert results(x.clip(0, 1), numbers)[4:] == [None, 1.0]
    assert results(x.clip(high=2), numbers[:3]) == [-5.0, 0.5, 2.0]
    assert results(x.clip(1), [-5, 3, None]) == [1, 3, None]
    assert results(x.clip(0.5), [0, 3]) == [0.5, 3.0]
    assert results(x.clip(0.5), [2**60 + 1, 0]) == [2.0**60, 0.5]  # 소수로 정확히 못 바꾸는 정수
    # 경계가 빈 값인 행은 막지 않는다.
    assert results(x.clip(low=gpp.when(x > 0, 5)), [-1, 2, 9]) == [-1, 5, 9]
    assert results(x.clip(high=x.mean()), [0, 2, 4]) == [0.0, 2.0, 2.0]
    assert results(x.clip(1, 3), [0, 2**62], pa.uint64()) == [1, 3]


def test_works_on_what_the_gpu_cannot_do_at_once(results):
    """글자를 다루는 식처럼 따로 계산한 값 위에도 쓴다."""
    x = col("x")
    assert results(x.to_float().sqrt().round(1), ["4", "2", None]) == [2.0, 1.4, None]
    deep = x
    for number in range(60):  # 레지스터가 모자라게 오른쪽으로 깊은 식
        deep = (x + number).abs() + deep.clip(low=number)
    evaluated = evaluate(deep, pa.record_batch({"x": pa.array([-3, 4])})).to_pylist()
    assert results(deep, [-3, 4]) == evaluated


def test_builtins_and_names():
    x = col("x")
    assert repr(abs(x)) == repr(x.abs()) and repr(round(x, 2)) == 'col("x").round(2)'
    assert repr(x.clip(0, 5)) == 'col("x").clip(low=0, high=5)'


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda x: x.round(-2), "digits"),
        (lambda x: x.round(1.5), "digits"),
        (lambda x: x.clip(), "경계를 하나"),
        (lambda x: x.clip(5, 1), "보다 큽니다"),
    ],
)
def test_wrong_use_is_explained(make, message):
    with pytest.raises(gpp.ExpressionError, match=message):
        make(col("x"))


@pytest.mark.parametrize(
    "make", [lambda x: x.log(), lambda x: x.clip(0, 1), lambda x: x**2, lambda x: x % 2]
)
def test_text_is_refused(make, results):
    with pytest.raises(gpp.ExpressionError, match="숫자가 아닙니다"):
        results(make(col("x")), ["3", "4"])


def hard_numbers():
    """CPU와 GPU를 견줄 숫자 두 열. 비트를 무작위로 채운 것과, 계산이 갈리는 자리 둘레의 것."""
    rng = np.random.default_rng(11)
    any_bits = rng.integers(-(2**63), 2**63 - 1, 400_000).view(np.float64)
    usual = rng.normal(size=400_000) * 10.0 ** rng.integers(-18, 4, 400_000)
    edges = [2**0.5, 2**-0.5, 2**0.5 - 1, 2**-0.5 - 1, 709.782712893384, -745.1332191, 2.0**52]
    edges = [at * (1 + step * 2.0**-52) for at in [*edges, 1647099.0] for step in range(-50, 51)]
    # π/2의 배수에 가까울수록 사인이 π의 자리를 더 쓴다. 무작위로는 거의 나오지 않는다.
    turns = np.r_[np.arange(1, 2000), 2.0 ** np.arange(11, 60)] * (math.pi / 2)
    turns = np.outer(turns, 1 + np.r_[0, 2.0 ** -np.arange(20, 53), -(2.0 ** -np.arange(20, 53))])
    special = [value for value in SPECIAL if value is not None]
    x = np.r_[any_bits, usual, 1 + usual, edges, turns.ravel(), special]
    # 지수는 답이 0이나 inf로만 몰리지 않게 작은 것을 섞는다.
    y = np.where(rng.random(len(x)) < 0.3, rng.permutation(x), 0)
    y = np.where(np.isfinite(y), y, 3.0)
    y += rng.normal(size=len(x)) * 10.0 ** rng.integers(-2, 3, len(x))
    # 거듭제곱이 갈리는 밑(윗자리)과, 답이 0이나 inf가 되기 직전인 지수
    count = 200_000
    heads = rng.choice([0x3988E, 0x3988F, 0xBB679, 0xBB67A, 0xBB67B, 0, 0xFFFFF], count)
    base = rng.integers(1, 2046, count) << 52 | heads << 32 | rng.integers(0, 2**32, count)
    base = base.view(np.float64)
    ends = rng.choice([1024, -1075, -1074, -1022, 0.5, 7], count) * math.log(2)
    ends *= 1 + rng.normal(size=count) * 10.0 ** -rng.integers(3, 18, count)
    x, y = np.r_[x, base], np.r_[y, ends / np.log(base)]
    # 1에 아주 가까운 밑의 아주 큰 지수
    near_one = 1 + rng.normal(size=count) * 2.0 ** -rng.integers(20, 53, count)
    huge = rng.choice([2.0**31, 2.0**64, 1e10, 1e15], count)
    return np.r_[x, near_one], np.r_[y, huge * (1 + rng.integers(-3, 4, count) * 2.0**-52)]


@pytest.mark.skipif(not has_gpu(), reason="쓸 수 있는 NVIDIA GPU나 CuPy가 없음")
def test_gpu_gives_the_same_bits():
    """어떤 숫자에서도 CPU와 끝자리까지 같다."""
    from gpuprep.gpu.expr import Evaluator
    from gpuprep.gpu.table import GpuTable

    x, y = hard_numbers()
    with np.errstate(all="ignore"):
        batch = pa.record_batch({"x": x, "f": x.astype(np.float32), "y": y})
    exprs = [getattr(col(name), f)() for name in ("x", "f") for f in NAMES]
    exprs += [col("x").round(2), col("x").round(15), col("x") % col("y"), col("y") % 0.7]
    exprs += [col("x") ** col("y"), col("x").abs() ** col("y"), 10 ** col("y"), col("x") ** 3]
    found = Evaluator().evaluate(exprs, GpuTable.from_arrow(batch))
    for expr, column in zip(exprs, found, strict=True):
        ours = evaluate(expr, batch).to_numpy()
        theirs = column.to_arrow().to_numpy()
        nan = np.isnan(ours)
        assert (nan == np.isnan(theirs)).all(), expr
        assert (ours.view(np.int64)[~nan] == theirs.view(np.int64)[~nan]).all(), expr


@pytest.mark.skipif(not has_gpu(), reason="쓸 수 있는 NVIDIA GPU나 CuPy가 없음")
def test_gpu_clips_a_constant_one_step_at_a_time():
    """한 번에 계산하지 못해 하나씩 할 때, 값과 한쪽 경계가 상수여도 된다."""
    from gpuprep.gpu.expr import Evaluator
    from gpuprep.gpu.table import GpuTable

    table = GpuTable.from_arrow(pa.record_batch({"x": pa.array([3, 9, None])}))
    clipped = gpp.when(True, 5).clip(1, col("x"))
    found = Evaluator()._alone(clipped, [pa.scalar(5), pa.scalar(1), table.column("x")], 3)
    assert found.to_arrow().to_pylist() == [3, 5, 5]
