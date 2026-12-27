"""가짜 GPU가 틀린 코드를 정말 잡는지, 가짜 libcudf의 답이 맞는지.

framework가 이미 부르는 함수는 다른 테스트가 CPU의 답과 견준다. 여기서는 아직 부르지 않는 함수와,
틀린 코드에서 나야 하는 오류를 본다.
"""

import contextlib
import math
import statistics

import numpy as np
import pretend_gpu
import pyarrow as pa
import pytest

pytestmark = pytest.mark.skipif(not pretend_gpu.ON, reason="PRETEND_GPU=1로 켜야 함")

if pretend_gpu.ON:
    import cupy as cp
    import pylibcudf as plc
    import rmm
    from pretend_device import WALL, PretendGpuError, view

    ASCENDING, DESCENDING = plc.types.Order
    AFTER, BEFORE = plc.types.NullOrder


@contextlib.contextmanager
def refused(words):
    """이 문제를 찾아 알려야 한다. 일부러 낸 것이라 문제의 목록에서는 뺀다."""
    before = len(pretend_gpu.PROBLEMS)
    with pytest.raises(PretendGpuError, match=words):
        yield
    del pretend_gpu.PROBLEMS[before:]


# ------------------------------------------------------------------ 커널


def run(body, *args, threads=256, declared="int *out, int n"):
    code = f'extern "C" __global__ void test({declared}) {{ const int i = threadIdx.x; {body} }}'
    module = cp.RawModule(code=code, options=("-fmad=false",))
    module.get_function("test")((1,), (threads,), args)


def test_a_kernel_runs_every_thread_once():
    for _ in range(3):  # 부를 때마다 순서가 바뀐다.
        out = cp.zeros(100, cp.int32)
        run("if (i < n) out[i] += i;", out, cp.int32(100))
        assert out.tolist() == list(range(100))


@pytest.mark.parametrize(
    "body",
    [
        pytest.param("if (i <= n) out[i] = i;", id="write_past_the_end"),
        pytest.param("if (i < 1) out[-1] = 0;", id="write_before_the_start"),
        pytest.param("if (i < 1) out[0] = 7 / (n - 10);", id="divide_by_zero"),
        pytest.param("if (i < 1) out[0] = 1 << (n + 22);", id="shift_too_far"),
        pytest.param("if (i < 1) out[0] = (int)(1e9 * n);", id="number_too_large"),
        pytest.param("int a[4] = {}; if (i < 1) out[0] = a[n - 6];", id="local_array"),
    ],
)
def test_undefined_things_in_a_kernel_are_caught(body):
    with refused("커널 test"):
        run(body, cp.zeros(10, cp.int32), cp.int32(10))


@pytest.mark.parametrize("wall, at", [("back", "n"), ("front", "-1")])
def test_reading_outside_is_caught_where_the_wall_is(wall, at):
    if WALL != wall:
        pytest.skip(f"PRETEND_GPU_WALL={wall}에서만 찾는다")
    with refused("할당 밖을 읽었습니다"):
        run(f"if (i < 1) out[0] = out[{at}];", cp.zeros(10, cp.int32), cp.int32(10))


def test_using_freed_memory_is_caught():
    kept = cp.zeros(1, cp.int64)
    kept[0] = cp.zeros(10, cp.int32).data.ptr  # 배열은 바로 사라지고 주소만 남는다.
    with refused("이미 해제한"):
        run("if (i < 1) *out[0] = 1;", kept, cp.int32(1), declared="int **out, int n")


@pytest.mark.parametrize(
    "args",
    [
        lambda out: (out,),
        lambda out: (out, 10),  # 파이썬의 수는 64비트로 간다.
        lambda out: (out, cp.float32(10)),
        lambda out: (cp.int32(10), out),
        lambda out: (out.astype(cp.int64), cp.int32(10)),
    ],
)
def test_wrong_arguments_are_caught(args):
    with refused("커널 test"):
        run("if (i < n) out[i] = i;", *args(cp.zeros(10, cp.int32)))


def test_the_order_of_threads_changes():
    """앞 스레드가 먼저 끝났다고 믿는 커널은 답이 달라진다."""
    found = set()
    for _ in range(3):
        out = cp.zeros(100, cp.int32)
        run("if (i < n) out[i] = i ? out[i - 1] + 1 : 1;", out, cp.int32(100))
        found.add(tuple(out.tolist()))
    assert len(found) == 3


def test_tiny_float32_is_flushed_to_zero():
    """CuPy는 -ftz=true로 컴파일한다. float64는 그대로다."""
    out = cp.zeros(2, cp.float64)
    body = "if (i < 1) { out[0] = (double)(tiny * 1.0f); out[1] = 1e-40 * 1.0; }"
    run(body, out, cp.float32(1e-40), declared="double *out, float tiny")
    assert out.tolist() == [0.0, 1e-40]


# ------------------------------------------------------------------ cupy와 rmm


def test_cupy_does_not_mix_with_numpy():
    ours, theirs = cp.zeros(3, cp.int64), np.zeros(3, np.int64)
    for wrong in (
        lambda: ours + theirs,
        lambda: theirs + ours,
        lambda: np.asarray(ours),
        lambda: np.cumsum(ours),
        lambda: cp.concatenate([ours, theirs]),
    ):
        with pytest.raises(TypeError):
            wrong()
    with pytest.raises((TypeError, IndexError)):
        ours[theirs]


def test_new_memory_is_garbage():
    assert set(cp.empty(8, cp.uint8).tolist()) == {0xA5}


def test_picking_outside_an_array_is_caught():
    with refused("밖을 골랐습니다"):
        cp.zeros(3, cp.int64)[cp.asarray([0, 3])]


def test_the_pool_has_a_limit():
    before = rmm.mr.get_current_device_resource()
    limited = rmm.mr.LimitingResourceAdaptor(rmm.mr.CudaAsyncMemoryResource(), 1000)
    rmm.mr.set_current_device_resource(limited)
    try:
        held = rmm.DeviceBuffer(size=600)
        with pytest.raises(MemoryError):
            rmm.DeviceBuffer(size=600)
        del held
        rmm.DeviceBuffer(size=600)
    finally:
        rmm.mr.set_current_device_resource(before)


# ------------------------------------------------------------------ libcudf


def up(values, kind=None):
    return plc.Column.from_arrow(pa.array(values, kind))


def down(column):
    if column.type().id() == plc.TypeId.LIST:
        ends = down(plc.copying.slice(column.child(0), [column.offset(), len_of(column) + 1])[0])
        items, valid = down(column.child(1)), down(plc.unary.is_valid(column))
        pairs = zip(ends, ends[1:], valid, strict=False)
        return [items[a:b] if there else None for a, b, there in pairs]
    return column.to_arrow().to_pylist()


def len_of(column):
    return column.offset() + column.size()


def table(*columns):
    return plc.Table(list(columns))


def rows_of(made):
    return list(zip(*map(down, made.columns()), strict=True))


NUMBERS = [3, None, 1, 2, None, 3, -5, 2]
WORDS = ["b", None, "", "가나", "a", "b", "é", "ab"]


@pytest.mark.parametrize("order", ["ASCENDING", "DESCENDING"])
@pytest.mark.parametrize("nulls", ["AFTER", "BEFORE"])
def test_sorting(order, nulls):
    """내림차순은 빈 값의 자리까지 뒤집는다. NaN은 가장 크다."""
    values = [2.0, None, math.nan, -1.0, 0.0]
    how = [plc.types.Order[order]], [plc.types.NullOrder[nulls]]
    order_of = down(plc.sorting.stable_sorted_order(table(up(values)), *how))
    expected = [3, 4, 0, 2]
    expected = [1, *expected] if nulls == "BEFORE" else [*expected, 1]
    assert order_of == (expected if order == "ASCENDING" else expected[::-1])


def test_equal_rows_keep_their_order_only_when_promised():
    same = table(up([1] * 50))
    how = [ASCENDING], [AFTER]
    assert down(plc.sorting.stable_sorted_order(same, *how)) == list(range(50))
    shuffled = down(plc.sorting.sorted_order(same, *how))
    assert shuffled != list(range(50)) and sorted(shuffled) == list(range(50))


def test_groups_come_in_no_particular_order():
    keys = table(up(list(range(50))))
    found = down(plc.groupby.GroupBy(keys).aggregate([])[0].columns()[0])
    assert found != list(range(50)) and sorted(found) == list(range(50))


def test_group_statistics():
    keys = [1, 2, 1, 2, None, 1, 1, 2]
    a = plc.aggregation
    asked = [
        *(a.nunique(), a.median(), a.quantile([0.25]), a.nth_element(0), a.nth_element(-1)),
        *(a.sum(), a.count(), a.count(plc.types.NullPolicy.INCLUDE), a.mean(), a.std(), a.max()),
    ]
    grouped = plc.groupby.GroupBy(table(up(keys)))
    unique, [found] = grouped.aggregate([plc.groupby.GroupByRequest(up(NUMBERS), asked)])
    answers = {}
    for key in (1, 2):
        rows = [value for one, value in zip(keys, NUMBERS, strict=True) if one == key]
        kept = [value for value in rows if value is not None]
        answers[key] = (
            *(len(set(kept)), statistics.median(kept), np.quantile(kept, 0.25), rows[0], rows[-1]),
            *(sum(kept), len(kept), len(rows), statistics.mean(kept)),
            *(pytest.approx(statistics.stdev(kept)), max(kept)),
        )
    assert dict(zip(down(unique.columns()[0]), rows_of(found), strict=True)) == answers


def test_join_marks_rows_without_a_match():
    left, right = table(up([1, 2, None, 2])), table(up([2, None, 5, 2]))
    equal = plc.types.NullEquality
    for nulls, expected in (
        (equal.EQUAL, {(1, 0), (1, 3), (3, 0), (3, 3), (2, 1)}),
        (equal.UNEQUAL, {(1, 0), (1, 3), (3, 0), (3, 3)}),
    ):
        pairs = map(down, plc.join.inner_join(left, right, nulls))
        assert set(zip(*pairs, strict=True)) == expected
        alone = {(row, -(2**31)) for row in range(4)} - {(row, -(2**31)) for row, _ in expected}
        pairs = map(down, plc.join.left_join(left, right, nulls))
        assert set(zip(*pairs, strict=True)) == expected | alone


def test_contains_and_replace_nulls():
    found = plc.search.contains(up([1, 2, None]), up([2, 3, None]))
    assert down(found) == [True, False, None]
    before, after = plc.replace.ReplacePolicy
    column = up(NUMBERS)
    zero = plc.Scalar.from_arrow(pa.scalar(0, pa.int64()))
    assert down(plc.replace.replace_nulls(column, zero)) == [3, 0, 1, 2, 0, 3, -5, 2]
    assert down(plc.replace.replace_nulls(column, before)) == [3, 3, 1, 2, 2, 3, -5, 2]
    assert down(plc.replace.replace_nulls(column, after)) == [3, 1, 1, 2, 3, 3, -5, 2]
    assert down(plc.replace.replace_nulls(up(WORDS), up(["x"] * 8)))[1] == "x"
    with pytest.raises(TypeError):
        plc.replace.replace_nulls(column, up([1.0] * 8))


def test_repeat_and_tile():
    source = table(up([1, None]), up(["a", "b"]))
    assert rows_of(plc.filling.repeat(source, 2)) == [(1, "a")] * 2 + [(None, "b")] * 2
    times = up([0, 3], pa.int32())
    assert rows_of(plc.filling.repeat(source, times)) == [(None, "b")] * 3
    assert rows_of(plc.reshape.tile(source, 2)) == [(1, "a"), (None, "b")] * 2


def test_scatter_and_shift():
    target = table(up([10, 11, 12]), up(["a", "b", "c"]))
    source = table(up([1, None]), up(["x", "y"]))
    places = up([2, 0], pa.int32())
    assert rows_of(plc.copying.scatter(source, places, target)) == [
        (None, "y"),
        (11, "b"),
        (1, "x"),
    ]
    flags = up([True, None, True])
    found = plc.copying.boolean_mask_scatter(source, target, flags)
    assert rows_of(found) == [(1, "x"), (11, "b"), (None, "y")]
    with refused("같은 행에 두 번"):
        plc.copying.scatter(source, up([1, 1], pa.int32()), target)
    fill = plc.Scalar.from_arrow(pa.scalar(0, pa.int64()))
    assert down(plc.copying.shift(up([1, 2, 3]), 1, fill)) == [0, 1, 2]
    assert down(plc.copying.shift(up([1, 2, 3]), -2, fill)) == [3, 0, 0]


def test_merge_needs_sorted_tables():
    how = [0], [ASCENDING], [AFTER]
    merged = plc.merge.merge([table(up([1, 3, None])), table(up([2, 3]))], *how)
    assert rows_of(merged) == [(1,), (2,), (3,), (3,), (None,)]
    with refused("정렬되지 않은"):
        plc.merge.merge([table(up([3, 1])), table(up([2]))], *how)


def test_the_same_key_goes_to_the_same_partition():
    places = []
    for keys in (WORDS, WORDS[::-1]):
        rows, ends = plc.partitioning.hash_partition(table(up(keys)), [0], 3)
        found = down(rows.columns()[0])
        assert len(ends) == 4 and sorted(map(repr, found)) == sorted(map(repr, keys))
        places.append({word: sum(i >= end for end in ends[1:-1]) for i, word in enumerate(found)})
    assert places[0] == places[1]


def test_rounding():
    ops = plc.unary.UnaryOperator
    values = up([0.5, 1.5, -0.5, 2.4, None])
    assert down(plc.unary.unary_operation(values, ops.RINT)) == [0.0, 2.0, -0.0, 2.0, None]
    how = plc.round.RoundingMethod
    assert down(plc.round.round(values)) == [1.0, 2.0, -1.0, 2.0, None]
    assert down(plc.round.round(values, 0, how.HALF_EVEN)) == [0.0, 2.0, -0.0, 2.0, None]


def test_list_functions():
    lists = up([[3, None, 1], [], None, [2]])
    assert down(plc.lists.sort_lists(lists, ASCENDING, AFTER)) == [[1, 3, None], [], None, [2]]
    assert down(plc.lists.sort_lists(lists, DESCENDING, BEFORE)) == [[3, 1, None], [], None, [2]]
    found = plc.lists.explode_outer(table(up([1, 2, 3, 4]), lists), 1)
    assert rows_of(found) == [(1, 3), (1, None), (1, 1), (2, None), (3, None), (4, 2)]
    assert down(plc.lists.extract_list_element(lists, -1)) == [1, None, None, 2]


def test_numbers_and_words():
    convert = plc.strings.convert
    assert down(convert.convert_integers.from_integers(up([-12, None, 0]))) == ["-12", None, "0"]
    whole = plc.DataType(plc.TypeId.INT64)
    found = convert.convert_integers.to_integers(up(["12x", "-3", "", None]), whole)
    assert down(found) == [12, -3, 0, None]
    yes, no = (plc.Scalar.from_arrow(pa.scalar(word)) for word in ("yes", "no"))
    found = convert.convert_booleans.from_booleans(up([True, None, False]), yes, no)
    assert down(found) == ["yes", None, "no"]
    program = plc.strings.regex_program.RegexProgram.create(r"([ab])(\d)")
    assert rows_of(plc.strings.extract.extract(up(["xa1", "c1", None]), program)) == [
        ("a", "1"),
        (None, None),
        (None, None),
    ]
    words = up(["안녕하세요", "ab", None])
    assert down(plc.strings.slice.slice_strings(words, 1, 3)) == ["녕하", "b", None]
    ends = up([2, 0, 0], pa.int32()), up([-1, 1, 1], pa.int32())
    assert down(plc.strings.slice.slice_strings(words, *ends)) == ["하세요", "a", None]


def test_mixed_types_follow_cpp():
    """음수와 부호 없는 수를 견주면 음수가 아주 큰 수가 된다."""
    less, boolean = plc.binaryop.BinaryOperator.LESS, plc.DataType(plc.TypeId.BOOL8)
    left, right = up([-1], pa.int64()), up([1], pa.uint64())
    assert down(plc.binaryop.binary_operation(left, right, less, boolean)) == [False]


# ------------------------------------------------------------------ 진짜 libcudf가 조용히 틀리는 것


def test_a_wrong_null_count_is_caught():
    column = up([1, None, 3])
    shape = column.type(), 3, column.data(), column.null_mask()
    with refused("null_count"):
        plc.unary.is_null(plc.Column(*shape, 0, 0, []))


def test_functions_that_forget_the_offset_are_caught():
    [lists] = plc.copying.slice(up([[1], [2], [3]]), [1, 3])
    with refused("중간부터 잘라 온"):
        plc.lists.extract_list_element(lists, 0)
    [words] = plc.copying.slice(up(["a,b", "c", "d"]), [1, 3])
    with refused("중간부터 잘라 온"):
        plc.strings.split.split.split_record(words, plc.Scalar.from_arrow(pa.scalar(",")), -1)


def test_content_under_an_empty_list_is_caught():
    whole, hollow = up([[1], [2], [3]]), up([1, None, 3])
    mask = hollow.null_mask(), hollow.null_count()
    with refused("내용이 남아"):
        plc.lists.count_elements(whole.with_mask(*mask))


def test_gathering_outside_a_table_is_caught():
    policy = plc.copying.OutOfBoundsPolicy
    places = up([0, 5], pa.int32())
    assert rows_of(plc.copying.gather(table(up([1, 2])), places, policy.NULLIFY)) == [(1,), (None,)]
    with refused("밖을 가리킵니다"):
        plc.copying.gather(table(up([1, 2])), places, policy.DONT_CHECK)


def test_garbage_is_left_under_empty_values():
    column = up([1, None], pa.int64())
    assert view(column.data().ptr, 2, np.uint64)[1] == 0xA5A5A5A5A5A5A5A5
