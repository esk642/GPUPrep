"""소수 합계가 더하는 순서와 나누는 방법에 상관없이 같은지."""

import math
from fractions import Fraction

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from conftest import has_gpu

from gpuprep import exact_sum
from gpuprep.arrays import numpy_type


def total(values, pieces=1):
    """여러 조각으로 나눠 구한 뒤 합친다."""
    merged = {}
    for piece in np.array_split(np.asarray(values, np.float64), pieces):
        for key, amounts in exact_sum.split(piece, np.ones(len(piece), bool)).items():
            merged[key] = merged.get(key, 0) + amounts.sum(keepdims=True)
    return float(exact_sum.join(merged, 1)[0])


def cases():
    random = np.random.default_rng(0)
    yield random.normal(size=5000) / 1500
    yield random.normal(size=5000) * 10.0 ** random.integers(-300, 300, 5000)
    yield np.array([1e308, -1e308, 5e-324, -1e-300, 3.0])
    yield np.array([5e-324] * 7)
    yield -random.random(1000)
    yield np.array([1e16, 1.0, -1e16])
    yield np.array([0.1] * 10 + [-1.0])
    yield np.array([0.0, -0.0])


@pytest.mark.parametrize("values", cases())
def test_matches_exact_arithmetic(values):
    exact = sum(map(Fraction, values.tolist()), Fraction(0))
    result = total(values)
    assert result == float(exact)
    shuffled = np.random.default_rng(1).permutation(values)
    assert {total(values, 7), total(shuffled, 3), total(shuffled, 50)} == {result}


def test_rounds_only_once():
    random = np.random.default_rng(3)
    for _ in range(3000):
        size = random.integers(1, 30)
        values = random.uniform(-1, 1, size) * 10.0 ** random.integers(-12, 12, size)
        assert total(values) == math.fsum(values)
    # 두 소수의 한가운데보다 아주 조금 큰 값
    assert total([2.0**53, 1.0, 2.0**-1000]) == 2.0**53 + 2
    assert total([2.0**53, 1.0]) == 2.0**53


@pytest.mark.parametrize("kind", [pa.int64(), pa.uint64()])
def test_integers_in_parts(kind):
    random = np.random.default_rng(4)
    low, high = (-(2**63), 2**63) if kind == pa.int64() else (0, 2**64)
    dtype = numpy_type(kind)
    for size in (1, 2, 50):
        for _ in range(50):
            values = random.integers(low, high, size, dtype) >> dtype(random.integers(0, 60))
            exact = sum(values.tolist())
            split = exact_sum.split_integers(pa.array(values))
            parts = {name: pa.array([pc.sum(part).as_py()], kind) for name, part in split.items()}
            whole, number, fits = exact_sum.join_integers(parts | {"sum": pa.array([7], kind)})
            assert fits[0] == (low <= exact + 7 < high)
            assert number[0] == float(exact + 7)
            if fits[0]:
                assert whole[0] == exact + 7 and whole.dtype == dtype


@pytest.mark.parametrize(
    ("values", "expected"),
    [([math.inf, 1.0], math.inf), ([-math.inf, 1.0], -math.inf)],
)
def test_infinity(values, expected):
    assert total(values, 2) == expected


@pytest.mark.parametrize("values", [[math.nan, 1.0], [math.inf, -math.inf]])
def test_not_a_number(values):
    assert math.isnan(total(values, 2))


@pytest.mark.skipif(not has_gpu(), reason="쓸 수 있는 NVIDIA GPU나 CuPy가 없음")
@pytest.mark.parametrize("kind", [pa.float64(), pa.float32()])
@pytest.mark.parametrize("special", [[], [math.nan, math.inf], [math.inf, -math.inf]])
def test_gpu_gives_the_same_bits(kind, special):
    from gpuprep.gpu import exact_sum as on_gpu
    from gpuprep.gpu.table import GpuColumn

    random = np.random.default_rng(2)
    values = random.normal(size=9000) * 10.0 ** random.integers(-320, 300, 9000)
    values = np.concatenate([values, [0.0, -0.0, 5e-324, 1.7e308, 1e-310], special])
    with np.errstate(over="ignore"):
        values = values.astype(numpy_type(kind))
    if not special:
        values = values[np.isfinite(values)]
    missing = random.random(len(values)) < 0.2
    # 앞을 잘라 낸 열도 제자리의 값을 읽는지 함께 본다.
    column = pa.array(values, kind, mask=missing).slice(5)
    numbers, valid = values[5:].astype(np.float64), ~missing[5:]

    want = exact_sum.split(np.where(valid, numbers, 0.0), valid)
    got = on_gpu.split(GpuColumn.from_arrow(column))
    assert {name: part.data.to_arrow().to_pylist() for name, part in got.items()} == {
        name: part.tolist() for name, part in want.items()
    }

    # 행 하나를 그룹 하나로 보고 다시 합친다.
    count = GpuColumn.from_arrow(pa.array(valid.astype(np.int64)))
    joined = on_gpu.join(got, count).data.to_arrow()
    expected = pa.array(exact_sum.join(want, len(valid)), mask=~valid)
    assert joined.is_valid().equals(expected.is_valid())
    joined, expected = (x.drop_null().to_numpy().view(np.uint64) for x in (joined, expected))
    assert joined.tolist() == expected.tolist()
