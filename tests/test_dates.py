"""글자로 적힌 날짜 읽기와 시각에서 시, 요일 꺼내기."""

import math
import random
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col
from gpuprep.dates import compile_format, parse
from gpuprep.evaluate import evaluate


@pytest.fixture
def table(tmp_path):
    def open_table(**columns):
        path = tmp_path / "in.parquet"
        pq.write_table(pa.table(columns), path)
        return gpp.read(path)

    return open_table


def read_dates(table, rows, texts, *form):
    return [row["t"] for row in rows(table(x=texts).select(t=col("x").to_datetime(*form)))]


def test_usual_shapes(table, rows):
    second = datetime(2024, 1, 31, 9, 30, 5)
    expected = {
        "2024-01-31": datetime(2024, 1, 31),
        " 2024-1-31\t": datetime(2024, 1, 31),
        "2024-01-31 09:30": datetime(2024, 1, 31, 9, 30),
        "2024-01-31T09:30:05": second,
        "2024-01-31 09:30:05.1": second.replace(microsecond=100_000),
        "2024-01-31 09:30:05.123456000": second.replace(microsecond=123_456),
        "2024-02-29": datetime(2024, 2, 29),
        "2000-02-29": datetime(2000, 2, 29),
        "0001-01-01": datetime(1, 1, 1),
        "9999-12-31 23:59:59.999999": datetime(9999, 12, 31, 23, 59, 59, 999_999),
        **dict.fromkeys(["", "  ", "NA", "null", "NaT", None]),
    }
    assert read_dates(table, rows, list(expected)) == list(expected.values())


@pytest.mark.parametrize(
    "bad",
    ["2024-02-30", "1900-02-29", "2024-13-01", "2024-00-10", "2024-01-00", "0000-00-00", "24-01-31"]
    + ["2024-01-31 24:00", "2024-01-31 10:60", "2024-01-31 10:00:60", "2024-01-31 9", "2024-01-31 "]
    + ["2024-01-31 10:00:00.", "2024-01-31 10:00:00.1234567", "2024/01/31", "x", "2024-01-31x"],
)
def test_nothing_is_guessed(table, rows, bad):
    if bad.endswith(" "):
        assert read_dates(table, rows, [bad]) == [datetime(2024, 1, 31)]
        return
    # 가장 앞의 잘못된 값을 알려준다.
    texts = ["2024-01-01"] * 100 + [bad] + ["later"] * 100
    with pytest.raises(gpp.ExpressionError) as error:
        read_dates(table, rows, texts)
    assert repr(bad) in str(error.value) and "to_datetime(" in str(error.value)


FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%d/%m/%Y %H:%M",
    "%m/%d/%Y %I:%M:%S %p",
    "%d/%b/%Y:%H:%M:%S %z",
    "%Y%m%d%H%M%S",
    "%y.%m.%d",
    "%Y년 %m월 %d일",
    "%Y-%m-%dT%H:%M:%S.%f%z",
    "100%% %Y-%m",
    "%Y %d %b",  # 달의 이름이 끝에 오면 값의 끝을 넘어 읽기 쉽다.
]


@pytest.mark.parametrize("form", FORMATS)
def test_same_as_python(table, rows, form):
    rng = random.Random(form)
    zone = timezone(timedelta(minutes=rng.randrange(-720, 720, 15)))
    times = [
        datetime(1970, 1, 1, tzinfo=zone) + timedelta(seconds=rng.uniform(-3e7, 2e9))
        for _ in range(500)
    ]
    texts = [time.strftime(form) for time in times]
    expected = [datetime.strptime(text, form) for text in texts]
    if "%z" in form:
        expected = [time.astimezone(timezone.utc) for time in expected]
    assert read_dates(table, rows, texts, form) == expected


RIGHT = {"Y": "2024", "y": "24", "m": "02", "d": "28", "H": "09", "I": "09", "M": "05", "S": "07"}
RIGHT |= {"f": "120000", "p": "PM", "b": "Feb", "z": "+0930"}
ODD = ["", " 1", *"0 00 1 9 12 13 23 24 29 30 31 32 59 60 68 69 99 0000 124 20245".split()]
ODD += "AM pm XM Pa P Jan dec Jax J Z z U x 1234567 -0000 +09 +09: +09:00 +9:00 +093".split()
ODD += "+0960 +2400 +23:59".split()


def odd_texts(form):
    """올바른 날짜에서 칸 하나만 이상한 값으로 바꾼 것들. 칸마다 하나씩 모두 해 본다."""
    first, *parts = form.replace("%%", "\0").split("%")
    for at in range(len(parts)):
        for odd in ODD:
            words = [
                (odd if i == at else RIGHT[part[0]]) + part[1:] for i, part in enumerate(parts)
            ]
            yield (first + "".join(words)).replace("\0", "%")


@pytest.mark.parametrize("form", FORMATS)
def test_never_reads_what_python_refuses(form):
    """우리가 읽었으면 파이썬도 같은 값으로 읽는다. 거절해야 할 값을 받으면 틀린 날짜가 생긴다."""
    codes = compile_format(form)
    read = 0
    for text in odd_texts(form):
        try:
            found = parse(pa.array([text]), codes)[0].as_py()
        except pa.ArrowInvalid:
            continue
        expected = datetime.strptime(text.strip(), form)
        assert found == (expected.astimezone(timezone.utc) if "%z" in form else expected), text
        read += 1
    assert read


@pytest.mark.parametrize("form", [None, *FORMATS])
def test_letters_outside_the_value_are_not_read(form):
    """모든 행의 글자는 한 덩어리로 이어져 있다. 잘린 날짜 뒤에 나머지가 와도 안 읽는다."""
    whole = datetime(2024, 2, 28, 21, 5, 7, 120_000, timezone(timedelta(hours=-3)))
    whole, codes = whole.strftime(form or "%Y-%m-%dT%H:%M:%S.%f"), compile_format(form)

    def answer(texts):
        try:
            return parse(texts, codes).to_pylist()
        except pa.ArrowInvalid:
            return "거절"

    for at in range(len(whole) + 1):
        cut = pa.array([whole[:at], whole[at:]]).slice(0, 1)
        assert answer(cut) == answer(pa.array([whole[:at]])), cut
    # 빈 값인 행에 남아 있는 글자도 읽지 않는다.
    ends = pa.array([0, 3, 3 + len(whole.encode())], pa.int32()).buffers()[1]
    buffers = [pa.py_buffer(b"\2"), ends, pa.py_buffer(b"bad" + whole.encode())]
    hidden = pa.Array.from_buffers(pa.string(), 2, buffers)
    assert answer(hidden) == [None, *answer(pa.array([whole]))]


@pytest.mark.parametrize("device", ["gpu"], indirect=True)
@pytest.mark.parametrize("form", [None, *FORMATS])
def test_damaged_text_gives_the_same_answer_everywhere(device, form):
    """칸이나 글자를 하나씩 망가뜨린 값을 CPU와 GPU가 똑같이 읽거나 거절하는지."""
    from gpuprep.gpu import dates as on_gpu
    from gpuprep.gpu.memory import GpuMemory
    from gpuprep.gpu.table import GpuColumn

    rng = random.Random(1)
    codes = compile_format(form)
    texts = list(odd_texts(form or "%Y-%m-%dT%H:%M:%S.%f"))
    for _ in range(3000):
        time = datetime(1960, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=rng.uniform(0, 4e9))
        text = list(time.strftime(form or "%Y-%m-%dT%H:%M:%S.%f"))
        for _ in range(rng.choice([0, 1, 1, 2])):
            at = rng.randrange(len(text))
            text[at : at + rng.randrange(2)] = rng.choice([*"0123456789:-+ /.TZAPMapmé", "", ""])
        texts.append("".join(text)[: rng.choice([99, 99, 8, 12, 17])])

    good, bad = [], []
    for text in texts:
        try:
            parse(pa.array([text]), codes)
            good.append(text)
        except pa.ArrowInvalid:
            bad.append(text)
    assert len(good) > 300 and len(bad) > 300
    with GpuMemory(None):
        column = GpuColumn.from_arrow(pa.array(good))
        assert on_gpu.parse(column, codes).to_arrow().equals(parse(pa.array(good), codes))
        # GPU를 하나씩 부르면 느려서 거절하는지는 일부만 본다. 칸을 바꾼 것이 앞에 있다.
        for text in bad[:600]:
            with pytest.raises(pa.ArrowInvalid):
                on_gpu.parse(GpuColumn.from_arrow(pa.array([text])), codes)


@pytest.mark.parametrize(
    "form, message",
    [
        ("%Y-%q", "%q.*%m 월.*%M 분"),
        ("%-m/%-d/%Y", "한 자리로 적힌 것도"),
        ("%m-%d", "연도"),
        ("%Y %I", "%p"),
        ("%Y%", "쓸 수 없습니다"),
        (3, "글자로"),
        (["%Y"], "글자로"),
        # %m과 %M을 바꿔 적은 것. 그대로 읽으면 오류 없이 틀린 날짜가 된다.
        ("%Y-%M-%d", "일 칸은 있는데 월 칸이 없습니다.*%m 월.*%M 분"),
        ("%Y-%m-%d %H:%m:%S", "월 칸이 두 번 있습니다.*%M 분"),
        ("%M/%d/%Y", "월 칸이 없습니다"),
        ("%d %b %m %Y", "월 칸이 두 번 있습니다: %b, %m"),
        ("%Y-%m-%d %M:%S", "시 칸이 없습니다"),
        ("%Y-%m-%d %H:%M.%f", "초 칸이 없습니다"),
        ("%Y-%m-%d%z%z", "시간대 칸이 두 번"),
    ],
)
def test_formats_are_checked_right_away(form, message):
    with pytest.raises(gpp.ExpressionError, match=message):
        col("x").to_datetime(form)


def test_blanks_around_the_format_do_not_matter(table, rows):
    assert (
        read_dates(table, rows, ["2024-01-31", "2024-1-31 "], " %Y-%m-%d ")
        == [datetime(2024, 1, 31)] * 2
    )


@pytest.mark.parametrize(
    "text, form",
    [
        ("2024-01-31T09:30:00.5+09:00", None),
        ("2024-01-31T09:30:00.500000001Z", None),
        (" 2024-01-31T09:30:00.500000001Z ", None),
        ("2024-01-31 09:30:00.5000001", None),
        ("2024-01-31T09:30:00.50000012+0900", "%Y-%m-%dT%H:%M:%S.%f%z"),
    ],
)
def test_hints_can_be_pasted(table, rows, text, form):
    """오류가 알려준 대로 적으면 읽힌다."""
    with pytest.raises(gpp.ExpressionError) as error:
        read_dates(table, rows, [text], form)
    hint = str(error.value).split("이렇게 적습니다: ")[1]
    expected = datetime(2024, 1, 31, 9, 30, 0, 500_000)
    if "+" in text:
        expected -= timedelta(hours=9)
    if form or "Z" in text or "+" in text:
        expected = expected.replace(tzinfo=timezone.utc)
    if form:
        hint = hint.replace("...", repr(form))
    fixed = eval(f'col("x"){hint}', {"col": col})
    assert rows(table(x=[text]).select(t=fixed)) == [{"t": expected}]


def test_first_bad_value_is_reported_from_many_threads(table, rows):
    """행을 나눠 읽어도 가장 앞의 것을 알리고, 읽은 값은 제자리에 있다."""
    seconds = np.arange(200_000) * 7919
    array = pa.array(seconds).cast(pa.timestamp("s"))
    texts = np.array(array.cast(pa.string()).to_pylist())
    assert parse(pa.array(texts), compile_format(None)).equals(array.cast(pa.timestamp("us")))
    texts[[70_001, 120_000, 199_999]] = "bad", "worse", "worst"
    with pytest.raises(gpp.ExpressionError, match="'bad'"):
        read_dates(table, rows, texts)


def test_long_text_is_cut_in_the_error(table, rows):
    """날짜가 아닌 열을 잘못 고르면 칸 하나가 책 한 권일 수도 있다."""
    with pytest.raises(gpp.ExpressionError, match="책책책[.]{3}'") as error:
        read_dates(table, rows, ["2024-01-31", "책" * 100_000])
    assert len(str(error.value)) < 500


def test_text_that_is_not_utf8_is_shown(table, rows):
    broken = pa.array([b"2024-01-31", b"2024-01-31\xe9"]).view(pa.string())
    with pytest.raises(gpp.ExpressionError, match="2024-01-31\ufffd"):
        read_dates(table, rows, broken)


PER_SECOND = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}


@pytest.mark.parametrize("unit", PER_SECOND)
def test_counts_from_1970(tmp_path, table, device, unit):
    """정수는 자릿수를 하나도 잃지 않는다. 결과는 UTC다."""
    ticks = PER_SECOND[unit]
    first = datetime(1, 1, 1) if unit != "ns" else datetime(1677, 9, 22)
    last = datetime(9999, 12, 31, 23, 59, 59) if unit != "ns" else datetime(2262, 4, 11)
    edges = [int((time - datetime(1970, 1, 1)).total_seconds()) for time in (first, last)]
    rng = random.Random(unit)
    numbers = [rng.randrange(edges[0] * ticks, edges[1] * ticks) for _ in range(300)]
    numbers += [None, 0, -1, 1, 1_706_693_400 * ticks, edges[0] * ticks, (edges[1] + 1) * ticks - 1]
    table(x=pa.array(numbers, pa.int64())).select(t=col("x").to_datetime(unit=unit)).write(
        tmp_path / "t.parquet", device=device, progress=False
    )
    found = pq.read_table(tmp_path / "t.parquet")["t"]
    assert found.type == pa.timestamp("ns" if unit == "ns" else "us", "UTC")
    scale = 1 if unit == "ns" else 10**6 // ticks
    expected = [None if number is None else number * scale for number in numbers]
    assert found.cast(pa.int64()).to_pylist() == expected


def test_counts_of_any_number_type(table, rows):
    time = datetime(2024, 1, 31, 9, 30, tzinfo=timezone.utc)
    second = col("x").to_datetime(unit="s")
    for kind in (pa.int32(), pa.uint32(), pa.uint64(), pa.float64(), pa.decimal128(21, 2)):
        values = pa.array([1_706_693_400, None]).cast(kind)
        assert rows(table(x=values).select(t=second)) == [{"t": time}, {"t": None}]
    # 소수는 가장 가까운 마이크로초로 하고, NaN은 글자로 적힌 NaN처럼 빈 값이다.
    values = [1706693400.123456, -0.0000015, 1706693399.9999999, math.nan, 0.0000025]
    micro = timedelta(microseconds=1)
    start = datetime(1970, 1, 1, tzinfo=timezone.utc)
    expected = [time + 123_456 * micro, start - 2 * micro, time, None, start + 2 * micro]
    assert [row["t"] for row in rows(table(x=values).select(t=second))] == expected
    edges = table(x=[-62_135_596_800.0, 253_402_300_799.0]).select(t=second)
    last = datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
    assert rows(edges) == [{"t": datetime(1, 1, 1, tzinfo=timezone.utc)}, {"t": last}]
    days = table(x=[1_706_693_400_000]).select(d=col("x").to_datetime(unit="ms").date())
    assert rows(days) == [{"d": date(2024, 1, 31)}]


def test_first_bad_count_is_reported_from_many_threads(table, rows):
    seconds = np.arange(500_000) * 7919
    array = pa.array(seconds)
    data = col("x").to_datetime(unit="s")
    found = evaluate(data, pa.record_batch({"x": array}))
    assert found.equals(array.cast(pa.timestamp("s", "UTC")).cast(pa.timestamp("us", "UTC")))
    seconds[[300_001, 400_000, 499_999]] = 2**60 + 1, 2**60 + 2, 2**60 + 3
    with pytest.raises(gpp.ExpressionError, match=str(2**60 + 1)):
        rows(table(x=seconds).select(t=data))


def test_counts_in_a_file_with_holes(tmp_path, rows):
    """빈칸이 섞인 정수 열은 1706693400.0처럼 소수로 저장된 것이 많다."""
    path = tmp_path / "log.csv"
    path.write_text("n,t\n1,1706693400.0\n2,\n3,1706693460.5\n")
    first = datetime(2024, 1, 31, 9, 30, tzinfo=timezone.utc)
    for chunk_size in (1, None):
        data = gpp.read(path, chunk_size=chunk_size).select(t=col("t").to_datetime(unit="s"))
        assert [row["t"] for row in rows(data)] == [first, None, first + timedelta(seconds=60.5)]


@pytest.mark.parametrize(
    "number, unit, message",
    [
        (1_706_693_400_000, "s", 'unit="ms"이면 2024-01-31'),
        (1_706_693_400_000_000.0, "ms", 'unit="us"이면 2024-01-31'),
        (253_402_300_800, "s", "9999년"),
        (253_402_300_800.0, "s", "9999년"),
        (-62_135_596_801, "s", "9999년"),
        (-62_135_596_800.00001, "s", "9999년"),
        (2.0**63, "ns", "2262년"),
        (math.inf, "us", "inf.*먼저 비워"),
    ],
)
def test_counts_outside_the_calendar_stop(table, rows, number, unit, message):
    """단위를 잘못 적은 것이다. 받아들이면 연도가 엉뚱한 시각이 조용히 생긴다."""
    data = table(x=[0, None, number, number + 1])
    with pytest.raises(gpp.ExpressionError, match=message) as error:
        rows(data.select(t=col("x").to_datetime(unit=unit)))
    assert repr(number) in str(error.value)


def test_units_are_never_guessed(table):
    data = table(n=[1_706_693_400], s=["2024-01-31"], d=[date(2024, 1, 31)], b=[True])
    for expr, message in [
        (lambda: col("n").to_datetime(), 'unit="s"'),
        (lambda: col("n").hour(), 'unit="s"'),
        (lambda: col("s").to_datetime(unit="s"), "to_int"),
        (lambda: col("d").to_datetime(unit="s"), "이미 날짜"),
        (lambda: col("b").to_datetime(unit="s"), "숫자가 아닙니다"),
        (lambda: col("n").to_datetime("%Y", unit="s"), "하나만"),
        (lambda: col("n").to_datetime(unit="초"), '"ms"\\(밀리초\\)'),
        (lambda: col("n").to_datetime(unit=["s"]), "unit은"),
        (lambda: col("n").to_datetime("%Y%m%d"), '{"열": str}'),
    ]:
        with pytest.raises(gpp.ExpressionError, match=message):
            data.select(x=expr())


def test_dates_written_as_plain_numbers(tmp_path, rows):
    """숫자로 짐작하는 날짜. 오류가 알려준 대로 글자로 읽으면 된다."""
    path = tmp_path / "days.csv"
    path.write_text("d\n20240131\n20231201\n")
    day = col("d").to_datetime("%Y%m%d").date()
    with pytest.raises(gpp.ExpressionError, match="types="):
        gpp.read(path).select(d=day)
    found = rows(gpp.read(path, types={"d": str}).select(d=day))
    assert found == [{"d": date(2024, 1, 31)}, {"d": date(2023, 12, 1)}]


def test_clip_works_on_times(table, rows):
    """견주고 고르는 일이라 숫자와 다를 것이 없다."""
    early, middle, late = datetime(2023, 1, 1), datetime(2024, 5, 5), datetime(2026, 1, 1)
    low, high = datetime(2024, 1, 1), datetime(2024, 12, 31)
    for unit in PER_SECOND:
        times = pa.array([early, None, middle, late], pa.timestamp(unit))
        found = rows(table(t=times).select(t=col("t").clip(low, high)))
        assert [row["t"] for row in found] == [low, None, middle, high]
    data = table(d=[early.date(), None, late.date()], z=pa.array([early] * 3, pa.timestamp("s")))
    assert rows(data.select(d=col("d").clip(high=high.date()))) == [
        {"d": early.date()},
        {"d": None},
        {"d": high.date()},
    ]
    assert rows(data.select(z=col("z").clip(low=col("d"))))[2] == {"z": late}
    for bounds, message in [((high, low), "보다 큽니다"), ((5,), "숫자가 아닙니다")]:
        with pytest.raises(gpp.ExpressionError, match=message):
            data.select(z=col("z").clip(*bounds))


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
@pytest.mark.parametrize("zone", [None, "UTC", "Asia/Seoul", "America/New_York"])
def test_parts(table, rows, unit, zone):
    rng = random.Random(0)
    ticks = {"s": 1, "ms": 10**3, "us": 10**6, "ns": 10**9}[unit]
    # 표준시가 없던 때와 2038년 뒤의 서머타임은 파이썬과 Arrow가 다르게 다룬다.
    first, last = (-(2**33), 2**33) if zone in (None, "UTC") else (0, 2**31)
    numbers = [None, 0] + [rng.randrange(first * ticks, last * ticks) for _ in range(300)]
    if first:
        numbers += [-1, -86400 * ticks]
    array = pa.array(numbers, pa.int64()).cast(pa.timestamp(unit, zone))
    names = ["year", "month", "day", "weekday", "hour", "minute", "second", "date"]
    found = rows(table(t=array).select(**{name: getattr(col("t"), name)() for name in names}))
    for row, number in zip(found, numbers, strict=True):
        time = None
        if number is not None:
            seconds = timedelta(seconds=number // ticks)
            time = datetime(1970, 1, 1, tzinfo=timezone.utc) + seconds
            time = time.astimezone(ZoneInfo(zone or "UTC"))
        if time is None:
            assert set(row.values()) == {None}
            continue
        for name in names:
            value = getattr(time, name)
            assert row[name] == (value() if callable(value) else value), (time, name)


def test_dates_without_a_clock(table, rows):
    data = table(d=pa.array([date(2024, 1, 31), None, date(1969, 12, 31)]))
    names = ["year", "month", "day", "weekday", "date"]
    result = rows(data.select(**{name: getattr(col("d"), name)() for name in names}))
    assert list(result[0].values()) == [2024, 1, 31, 2, date(2024, 1, 31)]
    assert list(result[2].values()) == [1969, 12, 31, 2, date(1969, 12, 31)]
    for bad, message in [
        (col("d").hour(), "시각이 없습니다"),
        (col("d").to_datetime(), "이미 날짜"),
    ]:
        with pytest.raises(gpp.ExpressionError, match=message):
            data.select(x=bad)


def test_from_csv_to_statistics(tmp_path, rows):
    path = tmp_path / "trips.csv"
    path.write_text(
        "start,end\n"
        "2024-01-01 09:59:59.500,2024-01-01 10:00:01\n"
        '"2024-01-01 09:00","2024-01-01 09:10"\n'
        ",2024-01-02\n"
        "2024-01-06 23:00:00,2024-01-07\n"
    )
    start, end = col("start").to_datetime(), col("end").to_datetime()
    for chunk_size in (1, None):
        data = gpp.read(path, chunk_size=chunk_size)
        with pytest.raises(gpp.ExpressionError, match="to_datetime"):
            data.select(x=col("end") - col("start"))
        with pytest.raises(gpp.ExpressionError, match="to_datetime"):
            data.select(x=col("end").hour())
        trips = data.with_columns(seconds=end - start, day=start.date(), hour=start.hour())
        assert rows(trips.group_by("day", "hour").agg(s=col("seconds").sum())) == [
            {"day": date(2024, 1, 1), "hour": 9, "s": 601.5},
            {"day": None, "hour": None, "s": None},
            {"day": date(2024, 1, 6), "hour": 23, "s": 3600.0},
        ]
        late = data.filter(start >= datetime(2024, 1, 2)).select(w=start.weekday())
        assert rows(late) == [{"w": 5}]


def test_saved_times_can_be_read_again(table, tmp_path, rows, device):
    times = [datetime(2024, 1, 31, 9, 30, 0, 5), None]
    table(n=[1, 2], t=pa.array(times, pa.timestamp("us"))).write(
        tmp_path / "t.csv", device=device, progress=False
    )
    data = gpp.read(tmp_path / "t.csv")
    assert rows(data.select(t=col("t").to_datetime())) == [{"t": time} for time in times]
