"""글자나 숫자로 적힌 날짜와 시각을 읽는다.

형식은 파이썬의 strptime처럼 적는다. Arrow의 strptime은 소수점 아래 초를 못 읽고 운영체제마다
결과가 달라서 쓰지 않는다. 읽는 규칙은 gpu/dates.py의 커널에도 똑같이 있으니 함께 고친다.
"""

import re
from datetime import datetime, timedelta
from functools import cache

import numpy as np
import pyarrow as pa
from numba import njit

from gpuprep.elementary import numbers_of
from gpuprep.errors import ExpressionError
from gpuprep.text import MISSING_WORDS, unpacked
from gpuprep.threads import over_rows

# 256보다 작은 숫자는 그 바이트가 그대로 있어야 한다는 뜻이다. 한글도 바이트로 견준다.
CODES = {
    "Y": 256,
    "y": 257,  # 69~99는 1900년대, 00~68은 2000년대로 본다(파이썬과 같다).
    "m": 258,
    "d": 259,
    "H": 260,
    "I": 261,
    "M": 262,
    "S": 263,
    "f": 264,
    "p": 265,
    "b": 266,
    "z": 267,  # Z, +0900, +09:00
}
T_OR_SPACE = 268
MAY_END = 269  # 글자가 여기서 끝나도 된다.

MEANINGS = {
    "Y": "연도 네 자리",
    "y": "연도 두 자리",
    "m": "월",
    "b": "월(Jan)",
    "d": "일",
    "H": "시",
    "I": "12시간제의 시",
    "p": "AM이나 PM",
    "M": "분",
    "S": "초",
    "f": "소수점 아래 초",
    "z": "시간대",
}
# 큰 것부터 늘어놓은 칸과, 그것을 적는 글자들.
FIELDS = {
    "연도": "Yy",
    "월": "mb",
    "일": "d",
    "시": "HI",
    "분": "M",
    "초": "S",
    "소수점 아래 초": "f",
}

MONTHS = b"janfebmaraprmayjunjulaugsepoctnovdec"

USUAL = "2024-01-31, 2024-01-31 09:30, 2024-01-31T09:30:00.123"
# 오류에 보여줄 글자의 수. 날짜가 아닌 열을 고르면 칸 하나가 책 한 권일 수도 있다.
MOST_SHOWN = 80


def compile_format(text):
    """형식을 숫자 목록으로 바꾼 것. text가 None이면 USUAL에 있는 모양들이다."""
    if text is None:
        date, clock = [256, ord("-"), 258, ord("-"), 259], [260, ord(":"), 262]
        seconds, fraction = [ord(":"), 263], [ord("."), 264]
        parts = [*date, MAY_END, T_OR_SPACE, *clock, MAY_END, *seconds, MAY_END, *fraction]
        return np.array(parts, np.int32)
    if not isinstance(text, str):
        raise ExpressionError(f'날짜 형식은 "%Y-%m-%d"처럼 글자로 적어 주세요: {text!r}')
    found, codes = [], []
    # 값의 앞뒤 빈칸은 읽기 전에 지우므로 형식에 남겨 두면 어떤 값과도 맞지 않는다.
    for letter, other in re.findall(r"%(.?)|([^%]+)", text.strip(" \t"), re.DOTALL):
        if other:
            codes += other.encode()
        elif letter == "%":
            codes.append(ord("%"))
        elif letter in CODES:
            found.append(letter)
            codes.append(CODES[letter])
        else:
            hint = " %m과 %d는 한 자리로 적힌 것도 읽으니 -를 빼 주세요." if letter == "-" else ""
            raise ExpressionError(
                f"날짜 형식 {text!r}의 %{letter}은(는) 쓸 수 없습니다.{hint} "
                f"쓸 수 있는 것: {', '.join(f'%{one} {what}' for one, what in MEANINGS.items())}"
            )
    _check_fields(text, found)
    return np.array(codes, np.int32)


def _check_fields(text, found):
    """같은 칸을 두 번 적었거나 큰 칸이 빠진 형식을 막는다.

    %m과 %M을 바꿔 적으면 그렇게 된다. 그대로 읽으면 틀린 날짜가 오류 없이 만들어진다.
    """
    if ("I" in found) != ("p" in found):
        raise ExpressionError(
            f"날짜 형식 {text!r}에는 %I(12시간제)와 %p(AM, PM)가 함께 있어야 합니다. "
            "24시간제는 %H입니다."
        )
    problem = None
    names = list(FIELDS)
    written = [bool(set(FIELDS[name]) & set(found)) for name in names]
    for name, letters in {**FIELDS, "AM과 PM": "p", "시간대": "z"}.items():
        same = [f"%{letter}" for letter in found if letter in letters]
        if len(same) > 1:
            problem = f"{name} 칸이 두 번 있습니다: {', '.join(same)}"
            break
    if not written[0]:
        problem = "연도 칸(%Y나 %y)이 없습니다"
    elif not problem and written != sorted(written, reverse=True):
        gap = written.index(False)
        smaller = names[written.index(True, gap)]
        problem = f"{smaller} 칸은 있는데 {names[gap]} 칸이 없습니다"
    if problem:
        raise ExpressionError(
            f"날짜 형식 {text!r}에 {problem}. 대문자와 소문자의 뜻이 다릅니다: "
            "%Y 연도, %m 월, %d 일, %H 시, %M 분, %S 초"
        )


def result_type(codes):
    """시간대까지 읽으면 UTC로 맞춘 시각, 아니면 적힌 그대로의 시각."""
    return pa.timestamp("us", "UTC" if CODES["z"] in codes else None)


@cache
def missing_words():
    """값이 없다는 뜻으로 보는 글자들을 이은 바이트와 경계. 숫자 열을 읽을 때와 같다."""
    words = [word.encode() for word in MISSING_WORDS]
    ends = np.cumsum([0, *map(len, words)]).astype(np.int32)
    return np.frombuffer(b"".join(words), np.uint8), ends


def parse(values, codes):
    """글자 배열을 시각 배열로."""
    if not len(values):
        return pa.array([], result_type(codes))
    content, ends, valid = unpacked(values)
    times, found = np.empty(len(values), np.int64), np.empty(len(values), np.bool_)
    words = missing_words()

    def work(first, last):
        return _parse_rows(content, ends, valid, codes, *words, times, found, first, last)

    size = int(ends[-1] - ends[0]) + times.nbytes
    bad = [row for row in over_rows(work, len(values), size, ends) if row >= 0]
    if bad:
        raise unreadable(values[bad[0]], codes)
    return pa.array(times, mask=~found).cast(pa.timestamp("us")).cast(result_type(codes))


def unreadable(scalar, codes):
    """읽지 못한 글자 하나를 알리는 오류. 고치는 법까지 적는다."""
    value = scalar.as_buffer().to_pybytes().decode(errors="replace")
    is_short = len(value) <= MOST_SHOWN
    value = value if is_short else f"{value[:MOST_SHOWN]}..."
    is_usual = np.array_equal(codes, compile_format(None))
    reasons, steps = [f"날짜로 읽을 수 없는 값이 있습니다: {value!r}"], ""
    plain = value.strip(" \t")
    too_long = re.search(r"\.\d{6}(\d*[1-9]\d*)(Z|[+-]\d\d:?\d\d)?$", plain)
    if too_long and (is_usual or CODES["f"] in codes):
        extra, zone = len(too_long[1]), too_long[2] or ""
        reasons.append(
            "소수점 아래 초는 여섯 자리까지만 담을 수 있습니다. 자릿수가 모두 같으면 뒤를 지우고 "
            "읽습니다"
        )
        # 앞뒤 빈칸은 읽을 때 지워지지만, 여기서는 지울 자리를 끝에서부터 찾는다.
        steps = ".strip()" if plain != value else ""
        steps += rf'.replace(r"\d{{{extra}}}{re.escape(zone)}$", "{zone}", regex=True)'
    zoned = re.fullmatch(
        r"\d{4}-\d\d?-\d\d?([T ])\d\d?:\d\d?(:\d\d?)?(\.\d+)?(Z|[+-]\d\d:?\d\d)", plain
    )
    if is_usual and zoned:
        separator, seconds, fraction, _ = zoned.groups()
        reasons.append("시간대가 붙어 있으면 형식을 적어야 합니다. UTC로 맞춥니다")
        seconds, fraction = ":%S" if seconds else "", ".%f" if fraction else ""
        steps += f'.to_datetime("%Y-%m-%d{separator}%H:%M{seconds}{fraction}%z")'
    elif steps:
        steps += ".to_datetime()" if is_usual else ".to_datetime(...)"
    if steps:
        return pa.ArrowInvalid(". ".join([*reasons, f"이렇게 적습니다: {steps}"]))
    if is_usual:
        reasons.append(
            f"없는 날짜이거나 모르는 형식입니다. 형식을 적지 않으면 {USUAL} 같은 모양만 읽습니다. "
            '다르면 .to_datetime("%m/%d/%Y %H:%M")처럼 적어 주세요'
        )
    else:
        reasons.append("없는 날짜이거나 적어 준 형식과 다릅니다")
    if is_short:
        reasons.append(
            f"날짜가 없다는 뜻으로 쓴 값이면 gpp.when(열 != {value!r}, 열)로 먼저 비워 주세요"
        )
    return pa.ArrowInvalid(". ".join(reasons))


class Unit:
    """숫자로 적힌 시각을 세는 단위. 1970년 1월 1일 0시(UTC)부터 센 수로 본다."""

    NAMES = {"s": "초", "ms": "밀리초", "us": "마이크로초", "ns": "나노초"}

    def __init__(self, name):
        if not isinstance(name, str) or name not in self.NAMES:
            names = ", ".join(f'"{one}"({what})' for one, what in self.NAMES.items())
            raise ExpressionError(f"unit은 {names} 중 하나여야 합니다: {name!r}")
        self.name = name
        if name == "ns":
            # 마이크로초로 담으면 뒤의 세 자리를 잃는다. int64를 다 써도 1677년부터 2262년까지다.
            self.type, self.scale = pa.timestamp("ns", "UTC"), 1
            self.first, self.end = -(2**63), 2**63
            return
        # 네 자리 연도를 벗어난 수는 단위를 잘못 적은 것이다. 그대로 만들면 Arrow가 32767년이 넘는
        # 해를 엉뚱하게 꺼낸다.
        per_second = {"s": 1, "ms": 1_000, "us": 1_000_000}[name]
        self.type, self.scale = pa.timestamp("us", "UTC"), 1_000_000 // per_second
        self.first, self.end = -62_135_596_800 * per_second, 253_402_300_800 * per_second

    def day(self, number):
        """그 수가 가리키는 날짜. 담을 수 없으면 None."""
        if self.first <= number < self.end:
            microseconds = int(number) // 1000 if self.name == "ns" else int(number * self.scale)
            return (datetime(1970, 1, 1) + timedelta(microseconds=microseconds)).date()
        return None


def from_numbers(values, unit):
    """숫자 열을 시각 열로. 소수는 담을 수 있는 자리까지 반올림한다.

    NaN은 글자로 적힌 NaN처럼 빈 값이다. 규칙은 gpu/dates.py에도 똑같이 있으니 함께 고친다.
    """
    if not pa.types.is_integer(values.type):
        values = values.cast(pa.float64(), safe=False)
    numbers = numbers_of(values)
    valid = values.is_valid().to_numpy(zero_copy_only=False)
    times, found = np.empty(len(values), np.int64), np.empty(len(values), np.bool_)

    def work(first, last):
        part, there = numbers[first:last], valid[first:last]
        if numbers.dtype == np.float64:
            there = there & (part == part)
            good = (part >= unit.first) & (part < unit.end)
            times[first:last] = np.rint(np.where(good, part, 0) * unit.scale)
        else:
            good = (part >= unit.first) & (part <= unit.end - 1)
            times[first:last] = part
            times[first:last] *= unit.scale
        found[first:last] = there
        bad = np.flatnonzero(there & ~good)
        return first + int(bad[0]) if len(bad) else -1

    bad = [row for row in over_rows(work, len(values), times.nbytes) if row >= 0]
    if bad:
        raise outside(values[bad[0]], unit)
    return pa.array(times, mask=~found).cast(unit.type)


def outside(scalar, unit):
    """시각으로 담을 수 없는 수 하나를 알리는 오류."""
    number = scalar.as_py()
    years = "1677년부터 2262년" if unit.name == "ns" else "1년부터 9999년"
    days = {name: Unit(name).day(number) for name in Unit.NAMES}
    others = ", ".join(f'unit="{name}"이면 {day}' for name, day in days.items() if day)
    return pa.ArrowInvalid(
        f"시각으로 바꿀 수 없는 값이 있습니다: {number!r}. {Unit.NAMES[unit.name]}로 세면 {years}"
        f"까지를 벗어납니다. {others or '이 값을 먼저 비워 주세요'}"
    )


@njit(cache=True, nogil=True)
def _parse_rows(content, ends, valid, codes, words, word_ends, times, found, first, last):
    """행마다 1970년부터의 마이크로초와 값이 있는지를 적는다. 읽지 못한 첫 행, 없으면 -1을 준다."""
    for row in range(first, last):
        times[row], found[row] = 0, False
        if not valid[row]:
            continue
        begin, end = ends[row], ends[row + 1]
        while begin < end and content[begin] in (9, 32):
            begin += 1
        while begin < end and content[end - 1] in (9, 32):
            end -= 1
        found[row], times[row] = _parse_one(content, begin, end, codes)
        if not found[row] and not _is_missing(content, begin, end, words, word_ends):
            return row
    return -1


# 글자 하나마다 부르는 일이라 펼쳐 넣는다. 배열을 잘라 넘기면 그때마다 참조 횟수를 센다.
@njit(inline="always")
def _is_missing(content, begin, end, words, word_ends):
    for i in range(len(word_ends) - 1):
        first, last = word_ends[i], word_ends[i + 1]
        if last - first != end - begin:
            continue
        same = True
        for at in range(last - first):
            same &= content[begin + at] == words[first + at]
        if same:
            return True
    return False


@njit(inline="always")
def _digits(content, at, end, most):
    """at부터 최대 most자리인 숫자와 그 자릿수."""
    number = size = 0
    while size < most and at + size < end and 48 <= content[at + size] <= 57:
        number = number * 10 + int(content[at + size]) - 48
        size += 1
    return number, size


@njit(inline="always")
def _parse_one(content, begin, end, codes):
    year = month = day = 1
    hour = minute = second = micro = shift = 0
    afternoon = -1
    at = begin
    for code in codes:
        if code == MAY_END:
            if at == end:
                break
            continue
        if at >= end:
            return False, 0
        if code < 256 or code == T_OR_SPACE:
            letter = content[at]
            if letter != code and not (code == T_OR_SPACE and letter in (32, 84)):
                return False, 0
            at += 1
            continue
        if code == 264:
            # 여섯 자리 뒤에 0이 아닌 숫자가 있으면 버리지 않고 못 읽는다고 한다.
            micro, size = _digits(content, at, end, 6)
            at += size
            for _ in range(size, 6):
                micro *= 10
            while size == 6 and at < end and content[at] == 48:
                at += 1
        elif code == 265:
            if at + 2 > end or content[at + 1] | 32 != 109:
                return False, 0
            size = 2 * (content[at] | 32 in (97, 112))
            afternoon = int(content[at] | 32 == 112)
            at += 2
        elif code == 266:
            size = month = 0
            for i in range(12):
                same = at + 3 <= end
                for k in range(3):
                    same = same and content[at + k] | 32 == MONTHS[3 * i + k]
                if same:
                    month, size = i + 1, 3
            at += 3
        elif code == 267:
            size, sign = 1, int(content[at])
            at += 1
            if sign in (43, 45):
                hours, size = _digits(content, at, end, 2)
                at += size
                at += at < end and content[at] == 58
                minutes, more = _digits(content, at, end, 2)
                at += more
                if size != 2 or more != 2 or hours > 23 or minutes > 59:
                    return False, 0
                shift = (44 - sign) * (hours * 60 + minutes)
            elif sign != 90:
                return False, 0
        else:
            number, size = _digits(content, at, end, 4 if code == 256 else 2)
            at += size
            if code == 256:
                year, size = number, size * (size == 4)
            elif code == 257:
                year = number + (1900 if number >= 69 else 2000)
                size *= size == 2
            elif code == 258:
                month = number
            elif code == 259:
                day = number
            elif code == 260:
                hour = number
            elif code == 261:
                hour = number % 12
                size *= 1 <= number <= 12
            elif code == 262:
                minute = number
            else:
                second = number
        if not size:
            return False, 0
    if at != end or year < 1 or not 1 <= month <= 12 or day < 1:
        return False, 0
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    longest = 28 + leap if month == 2 else 30 + ((month + month // 8) & 1)
    if day > longest or hour > 23 or minute > 59 or second > 59:
        return False, 0
    if afternoon > 0:
        hour += 12
    # 3월을 첫 달로 치면 2월 29일이 한 해의 맨 끝에 와서, 윤년을 따로 다루지 않아도 된다.
    years = year - (month <= 2)
    months = (month + 9) % 12
    days = 365 * years + years // 4 - years // 100 + years // 400
    days += (153 * months + 2) // 5 + day - 1 - 719468
    minutes = (days * 24 + hour) * 60 + minute - shift
    return True, (minutes * 60 + second) * 1_000_000 + micro
