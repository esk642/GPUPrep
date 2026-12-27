"""`col("length") / 1500` 같은 계산식.

계산식은 만들 때 계산하지 않고 모양만 기억한다. 무엇을 계산할지 미리 알 수 있어야
필요한 열만 읽고, 나중에 같은 식을 GPU에서 실행할 수 있다. 임의의 파이썬 함수를
받지 않는 이유도 이것이다.
"""

import copy
import re
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from gpuprep import (
    audio,
    dates,
    elementary,
    images,
    json_text,
    lists,
    scramble,
    spectrum,
    text,
    tokenization,
)
from gpuprep.arrays import holds_many, is_array, item_type
from gpuprep.cells import repeated
from gpuprep.errors import ExpressionError, UnknownColumnError
from gpuprep.identity import digest, shown
from gpuprep.patterns import Pattern

# 오류 메시지에 보여줄 식의 길이. 한 식을 여러 번 겹쳐 쓰면 글로는 끝없이 길어진다.
MOST_SHOWN = 300


class Expr:
    """식 하나. 재료(children)의 값으로 자기 값을 구하는 법만 안다.

    어떤 순서로 계산하고 무엇을 기억해 둘지는 evaluate.py와 gpu/expr.py가 정한다.
    """

    _children = ()

    # 값 하나하나를 따로 보는 계산인지. 그러면 목록이나 배열에서는 안에 든 값마다 계산한다.
    _per_value = False

    # 재료에서 정해지거나, 한 번 구해 적어 둔 것.
    NOT_IN_KEY = "_children", "_key", "_text"
    _key = _text = None

    # NumPy의 배열이나 숫자가 왼쪽에 있어도 NumPy가 아니라 이 식의 연산을 쓰게 한다.
    __array_ufunc__ = None

    def _calculate(self, *values):
        """재료의 값으로 이 식의 값을 CPU에서 구한다. 값은 Arrow의 열이나 상수다."""
        raise NotImplementedError

    def _spreads(self, values):
        """재료의 값이 이럴 때, 칸 안의 값마다 계산해야 하는지."""
        return self._per_value and any(holds_many(value.type) for value in values)

    @property
    def _expression_key(self):
        """같은 계산이면 같은 글자. 프로그램을 다시 켜도 같아서 숨긴 열의 이름으로도 쓴다."""
        waiting = [self]
        while waiting:
            # 재료의 것부터 정한다. 되부르지 않는 것은 길게 이은 식이 파이썬의 한도에 걸리지 않게다.
            expr = waiting[-1]
            unknown = [child for child in expr._children if child._key is None]
            if unknown and expr._key is None:
                waiting += unknown
                continue
            waiting.pop()
            if expr._key is None:
                mine = {k: v for k, v in vars(expr).items() if k not in Expr.NOT_IN_KEY}
                inside = [child._key for child in expr._children]
                expr._key = digest([type(expr).__qualname__, mine, inside])
        return self._key

    def _described(self):
        return self._expression_key

    def __repr__(self):
        """사용자가 적은 모양. 너무 길면 가운데를 줄인다."""
        for part in self._parts():
            if part._text is None:
                text, half = part._show(), MOST_SHOWN // 2
                part._text = text if len(text) <= MOST_SHOWN else f"{text[:half]}...{text[-half:]}"
        return self._text

    def _show(self):
        raise NotImplementedError

    def _with_children(self, children):
        """재료만 바꾼 식."""
        changed = copy.copy(self)
        changed._children = tuple(children)
        changed._key = changed._text = None
        return changed

    def _parts(self):
        """안에 든 식들과 이 식. 재료가 먼저 나오고, 여러 번 쓰인 것도 한 번만 나온다.

        집계와 앞 행을 보는 식의 안쪽은 다른 단계가 계산하므로 들어가지 않는다.
        """
        found, waiting = {}, [(self, False)]
        while waiting:
            expr, is_ready = waiting.pop()
            if expr._expression_key in found:
                continue
            if is_ready or isinstance(expr, Given):
                found[expr._expression_key] = expr
                continue
            waiting.append((expr, True))
            waiting += [(child, False) for child in reversed(expr._children)]
        return list(found.values())

    def _is_constant(self):
        """표를 보지 않아도 값을 알 수 있는지."""
        return not any(isinstance(part, Given) for part in self._parts())

    def _columns(self):
        """이 식을 계산하는 데 필요한 열 이름."""
        return {name for part in self._parts() if isinstance(part, Given) for name in part._needs()}

    def _aggregates(self):
        """식 안에 들어 있는 집계."""
        return [part for part in self._parts() if isinstance(part, Aggregate)]

    def _sees_row_numbers(self):
        """행의 번호를 쓰는지. 집계와 앞 행을 보는 식의 안쪽까지 본다."""
        return any(
            isinstance(part, RowNumber) or any(c._sees_row_numbers() for c in _inside(part))
            for part in self._parts()
        )

    def _is_column(self):
        """계산 없이 표의 열 하나를 그대로 쓰는지."""
        return isinstance(self, Column)

    def _windows(self):
        """식 안에 들어 있는, 앞 행을 봐야 하는 부분. 집계할 값에 든 것까지 센다."""
        found = []
        for part in self._parts():
            if isinstance(part, Window):
                found.append(part)
            elif isinstance(part, Aggregate) and part._children:
                found += part._children[0]._windows()
        return found

    def _added_bytes(self):
        """계산하면서 행마다 새로 생기는 바이트. 그림을 푸는 식처럼 원래보다 훨씬 커질 때만 센다."""
        return sum(part._new_bytes() for part in self._parts())

    def _new_bytes(self, values=None):
        """그중 이 식이 만드는 것. 계산할 값을 주면 행마다의 크기를 배열로 줄 수도 있다."""
        return 0

    def _as_json(self, known):
        """글자로 두었지만 원래는 JSON 객체였던 값이면 그 표시(json_text.py). 아니면 None.

        known은 열마다의 표시다. 글자를 고치거나 키로 꺼낸 값은 글자로 본다.
        """
        marks = {}
        for part in self._parts():
            inside = () if isinstance(part, Given) else part._children
            marks[part._expression_key] = part._mark(
                known, *(marks[child._expression_key] for child in inside)
            )
        return marks[self._expression_key]

    def _mark(self, known, *inside):
        """재료의 표시가 inside일 때 이 식의 표시."""
        return None

    def _is_faster_on_cpu(self):
        """장치를 정하지 않았을 때 CPU로 처리할 만큼 CPU가 빠른 일이 들어 있는지."""
        return any(isinstance(part, FASTER_ON_CPU) for part in self._parts())

    def __add__(self, other):
        return Binary("+", self, other)

    def __radd__(self, other):
        return Binary("+", other, self)

    def __sub__(self, other):
        return Binary("-", self, other)

    def __rsub__(self, other):
        return Binary("-", other, self)

    def __mul__(self, other):
        return Binary("*", self, other)

    def __rmul__(self, other):
        return Binary("*", other, self)

    def __truediv__(self, other):
        return Binary("/", self, other)

    def __rtruediv__(self, other):
        return Binary("/", other, self)

    def __mod__(self, other):
        return Binary("%", self, other)

    def __rmod__(self, other):
        return Binary("%", other, self)

    def __pow__(self, other):
        return Power(self, other)

    def __rpow__(self, other):
        return Power(other, self)

    def __neg__(self):
        # 0에서 빼면 0.0이 -0.0이 되지 않는다.
        return Binary("*", self, -1)

    def __abs__(self):
        return self.abs()

    def __round__(self, digits=0):
        return self.round(digits)

    def __eq__(self, other):
        return Binary("==", self, other)

    def __ne__(self, other):
        return Binary("!=", self, other)

    def __lt__(self, other):
        return Binary("<", self, other)

    def __le__(self, other):
        return Binary("<=", self, other)

    def __gt__(self, other):
        return Binary(">", self, other)

    def __ge__(self, other):
        return Binary(">=", self, other)

    def __and__(self, other):
        return Binary("&", self, other)

    def __rand__(self, other):
        return Binary("&", other, self)

    def __or__(self, other):
        return Binary("|", self, other)

    def __ror__(self, other):
        return Binary("|", other, self)

    def __invert__(self):
        return Not(self)

    # ==를 비교가 아니라 식 만들기로 쓰므로 집합이나 딕셔너리의 키가 될 수 없다.
    __hash__ = None

    def __bool__(self):
        # and, or, not은 파이썬이 참/거짓을 바로 물어봐서 식으로 바꿀 수 없다.
        raise ExpressionError(
            "계산식은 and, or, not이나 1 < x < 5 형태로 쓸 수 없습니다. "
            '&, |, ~를 쓰고 조건마다 괄호를 쳐 주세요. 예: (col("a") > 1) & (col("b") == 2)'
        )

    def __getitem__(self, at):
        """목록의 항목 `[0]`, 앞의 몇 개 `[:3]`, 객체의 키 `["name"]`. 없으면 빈 값이다.

        글자 열은 `[:100]`처럼 자른다. 한글도 한 글자가 1이다.

        순서는 파이썬처럼 0부터 세고 음수는 뒤에서부터다. 글자 열에 키를 쓰면 글로 적힌 JSON 객체로
        보고 꺼낸다. 이때 결과는 언제나 글자라서 숫자는 to_int()나 to_float()로 바꾼다.
        예: 마지막 대화의 내용은 `col("messages")[-1]["content"]`
        """
        return Inside(self, at)

    # __getitem__이 있으면 파이썬은 for로 돌 수 있다고 본다. 식은 끝이 없어 영영 돈다.
    __iter__ = None

    def is_null(self):
        """빈 값인지. 예: `filter(~col("age").is_null())`"""
        return IsNull(self)

    def size(self):
        """바이트 수. 글자 수는 length()다. 예: `col("payload").size()`"""
        return Size(self)

    def contains(self, text, *, regex=False):
        """text가 들어 있는지. 예: `filter(~col("review").contains("광고"))`

        목록 열에서는 그 값과 같은 항목이 있는지 본다. 예: `col("tags").contains("food")`

        regex=True면 파이썬의 re와 같은 정규식으로 찾는다. 예: `.contains("[0-9]{4}", regex=True)`
        여러 낱말 중 하나라도 있는지는 `"|".join(낱말들)`로 한 번에 찾는다.
        """
        return Contains(self, "contains", text, regex)

    def starts_with(self, text):
        """text로 시작하는지."""
        return Contains(self, "starts_with", text)

    def ends_with(self, text):
        """text로 끝나는지."""
        return Contains(self, "ends_with", text)

    def find(self, pattern, *, regex=False):
        """처음 일치하는 글자. 없거나 값이 비었으면 빈 값이다.

        regex=True면 contains()와 같은 정규식을 쓴다.
        예: col("text").find(r"[0-9]+", regex=True)
        """
        return Find(self, pattern, regex)

    def replace(self, old, new, *, regex=False):
        """old를 모두 new로 바꾼다. 지우려면 new를 ""로 적는다.

        regex=True면 old를 파이썬의 re와 같은 정규식으로 찾는다. new는 적힌 그대로 들어간다.
        예: 태그 지우기는 `.replace("<[^>]+>", "", regex=True)`
        """
        return Replace(self, old, new, regex)

    def tokenize(self, tokenizer, *, special_tokens=True):
        """tokenizer.json이나 Hugging Face 모델로 토큰 번호 목록을 만든다."""
        return Tokenize(self, tokenizer, special_tokens)

    def lower(self):
        """소문자로 바꾼다. 대소문자를 가리지 않고 찾거나 묶을 때 먼저 쓴다."""
        return TextChange(self, "lower")

    def upper(self):
        """대문자로 바꾼다."""
        return TextChange(self, "upper")

    def strip(self):
        """앞뒤의 빈칸과 줄바꿈을 지운다."""
        return TextChange(self, "strip")

    def length(self):
        """글자 수. 한글도 한 글자가 1이다. 바이트 수는 size()다. 목록에서는 항목의 수."""
        return Length(self)

    def resize(self, width, height, *, crop=False, skip_broken=False):
        """그림 파일의 바이트를 풀어 가로 width, 세로 height의 배열로 만든다.

        예: `select("path", x=col("image").resize(224, 224))`

        결과는 (세로, 가로, 3) 크기의 0~255 RGB다. 흑백은 세 색에 같은 값을 넣고, 투명도는 버리고,
        휴대폰 사진처럼 돌려 보라고 적힌 그림은 바로 세운다. 움직이는 그림은 첫 장면만 쓴다.
        비율이 다르면 늘이거나 줄여서 맞춘다. crop=True면 비율을 지키고 넘치는 양쪽을 잘라 낸다.
        못 푸는 그림이 있으면 멈춘다. skip_broken=True면 멈추지 않고 빈 값으로 둔다.
        """
        return Resize(self, width, height, crop, skip_broken)

    def resample(self, rate, *, seconds=None, skip_broken=False):
        """소리 파일의 바이트를 풀어 1초에 rate개의 숫자로 만든다.

        예: `select("path", x=col("audio").resample(16000, seconds=5))`

        결과는 float32이고 가장 큰 소리가 -1과 1이다. 스테레오는 평균을 내 하나로 합친다.
        seconds를 적으면 길이가 rate * seconds인 배열이 된다. 긴 소리는 앞부분만 쓰고, 짧은 소리는
        뒤를 0으로 채운다. 적지 않으면 길이가 제각각인 목록이 된다.
        못 푸는 파일이 있으면 멈춘다. skip_broken=True면 멈추지 않고 빈 값으로 둔다.
        """
        return Resample(self, rate, seconds, skip_broken)

    def mel(self, bands=80, *, window=None, step=None, rate=None):
        """길이를 맞춘 소리를 멜 스펙트로그램으로 바꾼다. 음성 모델이 흔히 받는 입력이다.

        예: `select("path", x=col("audio").resample(16000, seconds=5).mel(80))`

        결과는 (구간, bands) 크기의 float32 배열이다. step개마다 둘레의 window개를 한 구간으로 보고,
        사람이 듣는 높이에 맞춰 나눈 bands개의 크기를 상용로그로 적는다. 적지 않으면 window는 25ms,
        step은 10ms만큼이다. resample()에 바로 잇지 않고 저장해 둔 열에 쓸 때는 1초의 표본 수를
        rate로 알려줘야 한다.
        """
        return Mel(self, bands, window, step, rate)

    def split(self, separator):
        """글자를 나눠 목록으로 만든다. 예: `col("tags").split(",")`"""
        return Split(self, separator)

    def pad(self, length, value=0):
        """제각각인 숫자 목록을 길이가 length인 배열로 맞춘다. 학습에 바로 쓸 수 있는 모양이다.

        짧으면 뒤를 value로 채우고, 길면 뒤를 버린다. 채운 자리가 어디인지는 원래의 length()로 안다.
        예: `with_columns(tokens=col("tokens").pad(512), size=col("tokens").length())`
        """
        return Pad(self, length, value)

    def join(self, separator):
        """글자 목록을 이어 글자 하나로 만든다. 빈 값인 항목은 건너뛴다. 예: `.join(", ")`"""
        return JoinText(self, separator)

    def is_nan(self):
        """0/0처럼 답이 없는 계산의 결과(NaN)인지. 빈 값은 is_null()로 찾는다."""
        return self != self

    def fill_null(self, value):
        """빈 값을 value로 채운다. value에는 식도 쓸 수 있다. 예: `x.fill_null(x.mean())`"""
        return When(self.is_null(), value, self)

    def between(self, low, high):
        """low 이상 high 이하인지. 양쪽 끝도 들어간다."""
        return (self >= low) & (self <= high)

    def is_in(self, values):
        """이 값들 중 하나인지. 예: `col("city").is_in(["서울", "부산"])`

        빈 값은 어디에도 들지 않고 결과도 빈 값이다. 견줄 값이 아주 많으면 파일로 만들어 join()한다.
        """
        return IsIn(self, values)

    def hash(self, buckets, seed=0):
        """값을 0부터 buckets-1까지의 번호로 바꾼다. 같은 값은 언제나 같은 번호다.

        종류가 너무 많아 encode()로 번호를 붙이기 어려운 열에 쓴다. 다른 값이 같은 번호를 받을 수도
        있다. 예: `col("user").hash(100_000)`
        """
        return Hash(self, buckets, seed)

    def to_int(self, bits=64):
        """정수로 바꾼다. 소수는 소수점 아래를 버리고, 담을 수 없는 값이 있으면 멈춘다.

        글자에 적힌 정수도 읽는다. 빈칸과 NA는 빈 값이 되고, 못 읽는 값이 있으면 멈춘다.
        bits는 8, 16, 32, 64. 작으면 결과 파일이 작아진다. 예: `col("label").to_int(8)`
        """
        return Cast(self, "int", bits)

    def to_float(self, bits=64):
        """소수로 바꾼다. 글자에 적힌 소수도 읽는다. 빈칸과 NA는 빈 값이 된다.

        학습에는 대개 32비트면 충분하고 파일도 절반이다. 예: `(col("x") / 255).to_float(32)`
        """
        return Cast(self, "float", bits)

    def to_text(self):
        """숫자, 참/거짓, 날짜를 글자로 바꾼다. 소수는 `1.0`처럼 소수점까지 적는다.

        예: `"user-" + col("id").to_text()`

        바이트 열은 UTF-8로 읽고, UTF-8이 아닌 행은 빈 값이 된다. 예: `col("body").to_text()`
        """
        return ToText(self)

    def uint(self, at, size=1, *, order="big"):
        """at번째 바이트부터 size바이트를 부호 없는 정수로 읽는다. 데이터가 짧으면 빈 값이다.

        네트워크 프로토콜은 대부분 큰 자리가 앞에 온다(order="big"). 반대면 "little".
        """
        return Uint(self, at, size, order)

    def previous(self, *keys):
        """keys의 값이 모두 같은 바로 앞 행의 값. 첫 행이면 빈 값이다."""
        return Window("previous", self, keys)

    def latest(self, *keys):
        """keys의 값이 모두 같은 행 중, 이 행까지 나온 가장 최근 값. 빈 값은 건너뛴다."""
        return Window("latest", self, keys)

    def to_datetime(self, format=None, *, unit=None):
        """글자나 숫자로 적힌 날짜를 시각으로 바꾼다. 빈칸과 NA는 빈 값이 되고, 못 읽으면 멈춘다.

        형식을 적지 않으면 2024-01-31, 2024-01-31 09:30, 2024-01-31T09:30:00.123 같은 모양을 읽는다.
        다르면 파이썬의 strptime처럼 적는다. 예: `col("date").to_datetime("%m/%d/%Y")`
        %z로 시간대까지 읽으면 UTC로 맞춘다.

        1706693400처럼 1970년부터 센 수(유닉스 시각)면 무엇을 센 것인지 unit으로 알려준다.
        예: `col("created").to_datetime(unit="s")`
        "s"는 초, "ms"는 밀리초, "us"는 마이크로초, "ns"는 나노초다. 결과는 UTC이고, 소수점 아래는
        마이크로초까지 반올림한다.
        """
        return ToDatetime(self, format, unit)

    def date(self):
        """시각에서 날짜만. 하루 단위로 묶을 때 쓴다."""
        return Date(self)

    def year(self):
        """연도."""
        return DatePart(self, "year")

    def month(self):
        """월. 1부터 12까지다."""
        return DatePart(self, "month")

    def day(self):
        """일. 1부터 31까지다."""
        return DatePart(self, "day")

    def weekday(self):
        """요일(월요일이 0, 일요일이 6). 파이썬, pandas와 같다."""
        return DatePart(self, "weekday")

    def hour(self):
        """시. 0부터 23까지다."""
        return DatePart(self, "hour")

    def minute(self):
        """분."""
        return DatePart(self, "minute")

    def second(self):
        """초. 소수점 아래는 버린다."""
        return DatePart(self, "second")

    def abs(self):
        """절댓값."""
        return Elementary("abs", self)

    def sqrt(self):
        """제곱근. 음수면 NaN이다."""
        return Elementary("sqrt", self)

    def log(self):
        """자연로그. 금액처럼 큰 값이 드문드문 있는 열을 고르게 펼 때 쓴다.

        0이면 -inf, 음수면 NaN이다. 0이 있는 열에는 1을 더해 로그를 씌우는 log1p()를 쓴다.
        """
        return Elementary("log", self)

    def log2(self):
        """밑이 2인 로그. 0이면 -inf, 음수면 NaN이다."""
        return Elementary("log2", self)

    def log10(self):
        """상용로그. 0이면 -inf, 음수면 NaN이다."""
        return Elementary("log10", self)

    def log1p(self):
        """1을 더한 값의 자연로그. 0은 0이 된다. 되돌리기는 `.exp() - 1`"""
        return Elementary("log1p", self)

    def exp(self):
        """e를 이 값만큼 거듭제곱한 것. log()를 되돌린다. 709.78보다 크면 inf가 된다."""
        return Elementary("exp", self)

    def sin(self):
        """사인. 각도는 라디안이라 한 바퀴가 2π다. 시, 요일처럼 돌고 도는 값을 원 위에 놓을 때 쓴다.

        예: 23시와 0시가 가깝게 `angle = col("time").hour() * 2 * math.pi / 24`로 두고
        `angle.sin()`과 `angle.cos()` 두 열을 만든다.
        """
        return Elementary("sin", self)

    def cos(self):
        """코사인. 각도는 라디안이다. sin()과 함께 쓴다."""
        return Elementary("cos", self)

    def floor(self):
        """소수점 아래를 버려 작은 쪽 정수로. 결과의 자료형은 소수 그대로다."""
        return Elementary("floor", self)

    def ceil(self):
        """소수점 아래를 올려 큰 쪽 정수로. 결과의 자료형은 소수 그대로다."""
        return Elementary("ceil", self)

    def round(self, digits=0):
        """소수점 아래 digits자리까지 반올림한다. 예: `col("price").round(2)`

        NumPy, pandas와 같은 방법이다. 한가운데면 짝수 쪽으로 가서 0.5는 0, 1.5와 2.5는 2가 된다.
        """
        return Elementary("round", self, digits)

    def clip(self, low=None, high=None):
        """low보다 작으면 low로, high보다 크면 high로 바꾼다. 튀는 값을 누를 때 쓴다.

        예: `col("age").clip(0, 100)`, 한쪽만은 `.clip(high=100)`. 날짜와 시각에도 쓴다.
        경계에는 식도 쓸 수 있다. 예: `x.clip(high=x.mean() + 3 * x.std())`
        """
        return Clip(self, low, high)

    def sum(self):
        """합계. 빈 값은 빼고 더한다."""
        return Aggregate("sum", self)

    def mean(self):
        """평균. 빈 값은 빼고 구한다."""
        return Aggregate("mean", self)

    def std(self):
        """표본 표준편차(n-1로 나눈 것). pandas와 같다. 값이 두 개보다 적으면 빈 값이다."""
        return Aggregate("std", self)

    def var(self):
        """표본 분산(n-1로 나눈 것). 표준편차의 제곱이다."""
        return Aggregate("var", self)

    def min(self):
        """가장 작은 값."""
        return Aggregate("min", self)

    def max(self):
        """가장 큰 값."""
        return Aggregate("max", self)

    def first(self):
        """첫 행의 값. 그 값이 비었으면 결과도 빈 값이다.

        예: 사람마다 가장 최근의 값은 `sort("at").group_by("user").agg(city=col("city").last())`
        """
        return Aggregate("first", self)

    def last(self):
        """마지막 행의 값. 그 값이 비었으면 결과도 빈 값이다."""
        return Aggregate("last", self)

    def list(self):
        """모든 값을 행의 순서대로 모은 목록. explode()의 반대다. 빈 값도 들어간다.

        예: 말마다 한 행인 표를 대화마다 한 행으로 묶기
        `group_by("chat").agg(messages=gpp.object(role=col("role"), content=col("text")).list())`
        """
        return Aggregate("list", self)

    def n_unique(self):
        """서로 다른 값이 몇 가지인지. 빈 값은 세지 않는다."""
        return Aggregate("n_unique", self)

    def median(self):
        """크기 순서로 가운데 값. 짝수 개면 가운데 두 값의 평균이다. 빈 값은 빼고 구한다."""
        return Aggregate("quantile", self, 0.5)

    def quantile(self, at):
        """크기 순서로 at(0~1) 자리의 값. 예: 상위 1%의 경계는 `.quantile(0.99)`

        딱 맞는 자리가 없으면 앞뒤 값의 사이를 비율대로 나눈다(NumPy와 같다). 빈 값은 빼고, NaN은
        가장 큰 값으로 본다. 그룹 하나의 값은 모두 메모리에 들어가야 한다.
        """
        return Aggregate("quantile", self, at)


# 사용자가 만들지 않은 열의 이름은 이것으로 시작한다. 오류 메시지에도 보이지 않는다.
HIDDEN = "\0"
ROW_NUMBER = f"{HIDDEN}row number"


class Given(Expr):
    """계산하지 않고 표의 열에서 그대로 읽는 식."""

    @property
    def _place(self):
        """그 열의 이름."""
        raise NotImplementedError

    def _needs(self):
        """이 식 때문에 앞 단계에서 받아야 하는 열들."""
        return {self._place}

    def _read(self, batch):
        return batch.column(self._place)


class Column(Given):
    def __init__(self, name):
        self.name = name

    @property
    def _place(self):
        return self.name

    def _show(self):
        return f'col("{self.name}")'

    def _read(self, batch):
        if self.name not in batch.schema.names:
            raise UnknownColumnError.among(self.name, batch.schema.names)
        return batch.column(self.name)

    def _mark(self, known):
        return known.get(self.name)


class Literal(Expr):
    """상수 하나."""

    def __init__(self, value):
        try:
            self.scalar = value if isinstance(value, pa.Scalar) else pa.scalar(value)
        except (pa.ArrowException, TypeError, OverflowError) as error:
            raise ExpressionError(f"계산식에 쓸 수 없는 값입니다: {value!r}") from error

    def _show(self):
        return shown(self.scalar)

    def _calculate(self):
        return self.scalar


class Binary(Expr):
    _per_value = True

    def __init__(self, symbol, left, right):
        self.symbol = symbol
        self._children = (as_operand(left), as_operand(right))

    def _show(self):
        left, right = self._children
        return f"({left!r} {self.symbol} {right!r})"

    def _calculate(self, left, right):
        if self.symbol in _COMPARISONS:
            return _COMPARISONS[self.symbol](*_comparable(left, right))
        if self.symbol in _LOGIC:
            check_logic(self.symbol, left.type, right.type)
            if left.type == pa.bool_():
                return _LOGIC[self.symbol](left, right)
            return _BITS[self.symbol](left.cast(pa.int64()), right.cast(pa.int64()))
        return _arithmetic(self.symbol, left, right)


class Power(Expr):
    """거듭제곱. 정수를 0 이상의 정수 상수만큼 거듭제곱할 때만 정수로 남는다.

    지수가 열이면 음수가 섞여 있을 수 있다. 값에 따라 결과의 자료형이 달라지지 않게 소수로 한다.
    """

    _per_value = True

    def __init__(self, base, exponent):
        self._children = (as_operand(base), as_operand(exponent))
        exponent = self._children[1]
        self.is_whole = (
            isinstance(exponent, Literal)
            and pa.types.is_integer(exponent.scalar.type)
            and exponent.scalar.as_py() >= 0
        )

    def _show(self):
        base, exponent = self._children
        return f"({base!r} ** {exponent!r})"

    def _calculate(self, base, exponent):
        base, exponent = _as_number(base), _as_number(exponent)
        if self.is_whole and base.type == pa.int64():
            return pc.power_checked(base, exponent)
        return elementary.combine("power", _as_float(base), _as_float(exponent))


class Not(Expr):
    _per_value = True

    def __init__(self, operand):
        self._children = (operand,)

    def _show(self):
        return f"~{self._children[0]!r}"

    def _calculate(self, values):
        if values.type != pa.bool_():
            raise TypeError(f"~는 참/거짓을 뒤집습니다. {values.type}에는 쓸 수 없습니다")
        return pc.invert(values)


class IsNull(Expr):
    def __init__(self, operand):
        self._children = (operand,)

    def _show(self):
        return f"{self._children[0]!r}.is_null()"

    def _calculate(self, values):
        return values.is_null()


class Size(Expr):
    _per_value = True

    def __init__(self, operand):
        self._children = (operand,)

    def _show(self):
        return f"{self._children[0]!r}.size()"

    def _calculate(self, values):
        check_bytes(values.type)
        return pc.binary_length(values).cast(pa.int64())


class Uint(Expr):
    _per_value = True

    LARGEST = 7  # 8바이트는 int64에 다 담을 수 없다.
    FARTHEST = 2**31 - 1  # 글자와 바이너리 하나는 2GB를 넘을 수 없다.

    def __init__(self, operand, at, size, order):
        check_whole("읽을 위치", at, 0, self.FARTHEST)
        check_whole("읽을 바이트 수", size, 1, self.LARGEST)
        if order not in ("big", "little"):
            raise ExpressionError(f'order는 "big"이나 "little"이어야 합니다: {order!r}')
        self.at, self.size, self.order = at, size, order
        self._children = (operand,)

    def _show(self):
        order = "" if self.order == "big" else ', order="little"'
        return f"{self._children[0]!r}.uint({self.at}, {self.size}{order})"

    def _calculate(self, values):
        check_bytes(values.type)
        _, ends, content = values.buffers()
        rows = len(values)
        if not rows:
            return pa.array([], pa.int64())
        ends = np.frombuffer(ends, np.int32)[values.offset : values.offset + rows + 1]
        content = np.frombuffer(content or b"", np.uint8)
        valid = values.is_valid().to_numpy(zero_copy_only=False)
        numbers, found = self._read(content, ends, valid, np)
        return pa.array(numbers, mask=~found)

    def _read(self, content, ends, valid, xp):
        """(숫자, 읽었는지). NumPy와 CuPy가 함께 쓴다."""
        start = ends[:-1].astype(np.int64) + self.at
        found = valid & (start + self.size <= ends[1:])
        numbers = xp.zeros(len(start), np.int64)
        rows = xp.flatnonzero(found)
        start = start[rows]
        total = xp.zeros(len(rows), np.int64)
        steps = range(self.size) if self.order == "big" else reversed(range(self.size))
        for step in steps:
            total = (total << 8) | content[start + step]
        numbers[rows] = total
        return numbers, found


class Elementary(Expr):
    """숫자 하나를 숫자 하나로 바꾸는 함수. 계산은 elementary.py가 한다."""

    _per_value = True

    # 1e15를 곱해도 1보다 작은 값의 자리가 남는 데까지.
    MOST_DIGITS = 15

    def __init__(self, name, operand, digits=0):
        check_whole("digits", digits, 0, self.MOST_DIGITS)
        self.name = name
        self.digits = digits
        self.scale = 10.0**digits
        self._children = (operand,)

    def _show(self):
        return f"{self._children[0]!r}.{self.name}({self.digits or ''})"

    def keeps_integers(self):
        """정수를 넣으면 정수가 나오는지."""
        return self.name in ("abs", "floor", "ceil", "round")

    def _calculate(self, values):
        values = _as_number(values)
        if values.type == pa.int64() and self.keeps_integers():
            return pc.abs_checked(values) if self.name == "abs" else values
        return elementary.apply(self.name, _as_float(values), self.scale)


class Clip(Expr):
    _per_value = True

    def __init__(self, operand, low, high):
        if low is None and high is None:
            raise ExpressionError(
                "경계를 하나 이상 적어 주세요. 예: .clip(0, 100), .clip(high=100)"
            )
        bounds = [("<", low), (">", high)]
        self.symbols = [symbol for symbol, bound in bounds if bound is not None]
        self._children = (operand, *(as_expr(bound) for _, bound in bounds if bound is not None))
        try:
            is_reversed = not isinstance(low, Expr) and not isinstance(high, Expr) and low > high
        except (TypeError, ValueError):
            is_reversed = False  # 한쪽만 적었거나 견줄 수 없는 것. 뒤의 것은 계산할 때 알린다.
        if is_reversed:
            raise ExpressionError(f"아래 경계 {low}가 위 경계 {high}보다 큽니다")

    def _show(self):
        names = {"<": "low", ">": "high"}
        bounds = zip(self.symbols, self._children[1:], strict=True)
        words = ", ".join(f"{names[symbol]}={bound!r}" for symbol, bound in bounds)
        return f"{self._children[0]!r}.clip({words})"

    def _calculate(self, *values):
        if not all(is_time(value.type) for value in values):
            values = list(map(_as_number, values))
        kind = common_type([value.type for value in values])
        result, *bounds = (cast_value(value, kind) for value in values)
        for symbol, bound in zip(self.symbols, bounds, strict=True):
            # 경계가 빈 값이면 그쪽은 막지 않는다.
            outside = pc.fill_null(_COMPARISONS[symbol](result, bound), False)
            result = pc.if_else(outside, bound, result)
        return result


class OnValues(Expr):
    """값의 속을 들여다보는 식. 계산은 text.py, lists.py, json_text.py 등이 한다."""

    def _calculate(self, values):
        return self._apply(values, ON_CPU)

    def _apply(self, values, tools):
        """tools에는 같은 이름의 함수가 있는 모듈들이 들어 있다. GPU는 gpu/의 것을 넘긴다."""
        raise NotImplementedError


class Contains(OnValues):
    ENDS = {"contains": ("", ""), "starts_with": (r"\A", ""), "ends_with": ("", r"\Z")}

    def __init__(self, operand, kind, wanted, regex=False):
        self._children = (operand,)
        self._words = f"{kind}({wanted!r}{', regex=True' if regex else ''})"
        self._regex = regex
        self._wanted = Literal(wanted).scalar
        self._pattern = None
        # 목록에서는 숫자도 찾을 수 있다. 어떤 열인지는 계산할 때 안다.
        if isinstance(wanted, str) or regex or kind != "contains":
            check_wanted(wanted)
            before, after = self.ENDS[kind]
            plain = before + re.escape(wanted) + after
            self._pattern = Pattern(wanted) if regex else Pattern(plain, wanted)
        self._kind = kind

    def _show(self):
        return f"{self._children[0]!r}.{self._words}"

    def _spreads(self, values):
        # contains()는 칸 전체에서 찾고, 나머지는 값마다 본다.
        return self._kind != "contains" and holds_many(values[0].type)

    def _apply(self, values, tools):
        if holds_many(values.type):
            wanted = self._wanted
            whole = is_array(values.type)
            inside = pa.from_numpy_dtype(values.type.dtype) if whole else values.type.value_type
            if self._regex and inside == pa.string():
                return tools.lists.has_any(
                    values, lambda items: tools.text.contains(items, self._pattern)
                )
            if self._regex or not (
                inside == wanted.type or _is_plain(inside) and _is_plain(wanted.type)
            ):
                raise TypeError(f"칸에 든 것은 {inside}인데 {wanted.type}을(를) 찾고 있습니다")
            return tools.lists.has_any(values, lambda items: tools.equal(items, wanted))
        check_text(values.type)
        if self._pattern is None:
            raise TypeError(f"글자 열에서는 글자만 찾을 수 있습니다: {self._wanted.as_py()!r}")
        return tools.text.contains(values, self._pattern)


class Find(OnValues):
    _per_value = True

    def __init__(self, operand, pattern, regex):
        if not isinstance(pattern, str):
            raise ExpressionError(f"찾을 것은 글자여야 합니다: {pattern!r}")
        self._children = (operand,)
        self._words = f"find({pattern!r}{', regex=True' if regex else ''})"
        self._pattern = Pattern(pattern) if regex else Pattern(re.escape(pattern), pattern)
        self._pattern.check_findable()

    def _show(self):
        return f"{self._children[0]!r}.{self._words}"

    def _apply(self, values, tools):
        check_text(values.type)
        return tools.text.find(values, self._pattern)


class Replace(OnValues):
    _per_value = True

    def __init__(self, operand, old, new, regex):
        check_wanted(old)
        if not isinstance(new, str):
            raise ExpressionError(f'바꿔 넣을 것은 글자여야 합니다: {new!r}. 지우려면 ""를 쓰세요.')
        self._children = (operand,)
        self._words = f"replace({old!r}, {new!r}{', regex=True' if regex else ''})"
        self._pattern = Pattern(old) if regex else Pattern(re.escape(old), old)
        self._pattern.check_replaceable()
        self._new = new

    def _show(self):
        return f"{self._children[0]!r}.{self._words}"

    def _apply(self, values, tools):
        check_text(values.type)
        return tools.text.replace(values, self._pattern, self._new)


class Tokenize(OnValues):
    _per_value = True

    def __init__(self, operand, tokenizer, special_tokens):
        if not isinstance(special_tokens, bool):
            raise ExpressionError("special_tokens는 True 또는 False여야 합니다.")
        self._children = (operand,)
        self._name = str(tokenizer)
        self._content = tokenization.definition(tokenizer)
        self._special = special_tokens

    def _show(self):
        suffix = "" if self._special else ", special_tokens=False"
        return f"{self._children[0]!r}.tokenize({self._name!r}{suffix})"

    def _apply(self, values, tools):
        check_text(values.type)
        return tools.tokenize(values, self._content, self._special)


class TextChange(OnValues):
    _per_value = True

    def __init__(self, operand, kind):
        self.kind = kind
        self._children = (operand,)

    def _show(self):
        return f"{self._children[0]!r}.{self.kind}()"

    def _apply(self, values, tools):
        check_text(values.type)
        if self.kind == "strip":
            return tools.text.strip(values)
        return tools.text.change_case(values, self.kind)


class Cast(OnValues):
    """숫자의 자료형 바꾸기. 글자에 적힌 숫자도 읽는다."""

    _per_value = True

    BITS = {"int": (8, 16, 32, 64), "float": (32, 64)}

    def __init__(self, operand, name, bits):
        if bits not in self.BITS[name]:
            raise ExpressionError(
                f"to_{name}()의 비트 수는 {', '.join(map(str, self.BITS[name]))} 중 하나입니다: "
                f"{bits!r}"
            )
        self.name, self.bits = name, int(bits)
        self._children = (operand,)

    @property
    def type(self):
        return pa.type_for_alias(f"{self.name}{self.bits}")

    def _show(self):
        return f"{self._children[0]!r}.to_{self.name}({self.bits if self.bits != 64 else ''})"

    def _apply(self, values, tools):
        if values.type == pa.string():
            values = tools.text.to_number(values, pa.type_for_alias(f"{self.name}64"))
        elif is_time(values.type):
            raise TypeError(
                "날짜와 시각은 숫자가 아닙니다. 두 시각을 빼면 초 단위의 숫자가 되고, .year()나 "
                ".hour()로 일부를 꺼낼 수 있습니다"
            )
        elif not is_number(values.type):
            raise TypeError(f"{values.type}은(는) 숫자로 바꿀 수 없습니다")
        return tools.to_type(values, self.type)


def to_type(values, kind):
    """숫자 열을 kind로. 정수에 담을 수 없는 값이 있으면 멈춘다."""
    if values.type == kind:
        return values
    if pa.types.is_floating(kind):
        return values.cast(kind, safe=False)
    if not pa.types.is_integer(values.type) and values.type != pa.bool_():
        values = pc.trunc(_as_float(values))
    if values.type != pa.bool_():
        low, high = limits(kind)
        if pa.types.is_floating(values.type):
            # 소수로는 2^63 - 1을 적을 수 없어서, 위쪽은 그다음 수보다 작은지를 본다.
            fits = pc.and_(pc.greater_equal(values, float(low)), pc.less(values, float(high + 1)))
        else:
            least, most = limits(values.type)
            fits = pc.and_(
                pc.greater_equal(values, pa.scalar(max(low, least), values.type)),
                pc.less_equal(values, pa.scalar(min(high, most), values.type)),
            )
        if not pc.all(fits, min_count=0).as_py():
            bad = values.filter(pc.invert(fits))[0].as_py()
            raise pa.ArrowInvalid(does_not_fit(bad, kind))
    return values.cast(kind, safe=False)


def does_not_fit(value, kind):
    low, high = limits(kind)
    return (
        f"{kind.bit_width}비트 정수에 담을 수 없는 값이 있습니다: {value!r}. "
        f"{low:,}부터 {high:,}까지 담을 수 있습니다. .clip()으로 누르거나 gpp.when()으로 먼저 "
        "비워 주세요"
    )


def limits(kind):
    """정수 자료형에 담을 수 있는 가장 작은 값과 큰 값."""
    if pa.types.is_unsigned_integer(kind):
        return 0, 2**kind.bit_width - 1
    return -(2 ** (kind.bit_width - 1)), 2 ** (kind.bit_width - 1) - 1


class ToText(OnValues):
    _per_value = True

    def __init__(self, operand):
        self._children = (operand,)

    def _show(self):
        return f"{self._children[0]!r}.to_text()"

    def _apply(self, values, tools):
        kind = values.type
        if kind == pa.string():
            return values
        if kind == pa.binary():
            return tools.text.from_bytes(values)
        if not (is_number(kind) or is_time(kind)):
            raise TypeError(f"{kind}은(는) 글자로 바꿀 수 없습니다")
        return tools.text.from_values(values)


class IsIn(Expr):
    _per_value = True

    def __init__(self, operand, values):
        if isinstance(values, str | bytes | Expr | dict) or not hasattr(values, "__iter__"):
            raise ExpressionError(
                f'견줄 값들을 목록으로 적어 주세요. 예: .is_in(["a", "b"]). 적은 것: {values!r}'
            )
        values = list(values)
        if not values or None in values:
            raise ExpressionError(
                "견줄 값을 하나 이상 적어 주세요. 빈 값은 여기에 넣지 말고 .is_null()로 찾습니다."
            )
        try:
            self.wanted = pa.array(values)
        except (pa.ArrowException, TypeError, OverflowError) as error:
            raise ExpressionError(
                "한 종류의 값만 적어 주세요. 숫자와 글자는 함께 견줄 수 없습니다. "
                f"원래 오류: {error}"
            ) from error
        self._children = (operand,)

    def _show(self):
        shown_first = ", ".join(shown(value) for value in self.wanted[:5])
        more = ", ..." if len(self.wanted) > 5 else ""
        return f"{self._children[0]!r}.is_in([{shown_first}{more}])"

    def _calculate(self, values):
        kind, wanted = searchable(values.type, self.wanted)
        if pa.types.is_floating(kind):
            values = pc.add(_as_float(values), 0.0)
        found = pc.is_in(values.cast(kind), value_set=wanted)
        return pc.if_else(values.is_valid(), found, pa.scalar(None, pa.bool_()))


def searchable(kind, wanted):
    """kind 열에서 wanted를 찾을 때 (열을 바꿀 자료형, 같은 자료형으로 바꾼 wanted).

    ==와 답이 같도록, 절대 같을 수 없는 값은 빼고 0.0과 -0.0은 0.0으로 맞춘다.
    """
    check_comparable(kind, wanted.type)
    if is_number(kind):
        whole = [pa.types.is_integer(k) or k == pa.bool_() for k in (kind, wanted.type)]
        values = wanted.to_pylist()
        if all(whole):
            kind = pa.int64() if kind == pa.bool_() else kind
            low, high = limits(kind)
            return kind, pa.array([int(v) for v in values if low <= v <= high], kind)
        return pa.float64(), pa.array([float(v) + 0.0 for v in values if v == v], pa.float64())
    if is_time(kind) and kind != wanted.type:
        _, wanted = _same_unit(pa.nulls(0, kind), wanted)
        kind, _ = _same_unit(pa.nulls(0, kind), wanted[:0])
        return kind.type, wanted
    if kind != wanted.type:
        return pa.binary(), wanted.cast(pa.binary())
    return kind, wanted


class Random(Expr):
    """0 이상 1 미만의 고르게 흩어진 수. 행의 번호나 열의 값에서 정해져서 언제나 같다."""

    def __init__(self, seed, *keys, nth=0):
        """nth는 같은 표에서 몇 번째로 뽑는지. 다르면 서로 상관없는 수가 나온다."""
        check_whole("seed", seed, 0, 2**63 - 1)
        self.seed, self.nth = seed, nth
        self._children = keys or (RowNumber(),)

    def _show(self):
        keys = "".join(f", {key!r}" for key in self._children if not isinstance(key, RowNumber))
        return f"random({self.seed}{keys})"

    def _calculate(self, *values):
        states = scramble.scrambled(values, scramble.start(self.seed, self.nth))
        return pa.array(scramble.fractions(states))


class Hash(Expr):
    _per_value = True

    def __init__(self, operand, buckets, seed):
        check_whole("buckets", buckets, 1, 2**62)
        check_whole("seed", seed, 0, 2**63 - 1)
        self.buckets, self.seed = buckets, seed
        self._children = (operand,)

    def _show(self):
        return f"{self._children[0]!r}.hash({self.buckets}{f', {self.seed}' if self.seed else ''})"

    def _calculate(self, values):
        states = scramble.scrambled([values], scramble.start(self.seed)) % np.uint64(self.buckets)
        missing = values.is_null().to_numpy(zero_copy_only=False)
        return pa.array(states.astype(np.int64), mask=missing)


class OnFiles(OnValues):
    """파일의 바이트가 든 열을 푼다. 어떻게 풀지는 target에 있다."""

    def _new_bytes(self, values=None):
        return self.target.nbytes

    def _apply(self, values, tools):
        kind, what, method = values.type, self.target.WHAT, self.target.METHOD
        if is_array(kind):
            raise TypeError(f"이미 푼 배열입니다. {method}()는 {what} 파일의 바이트에 씁니다")
        if kind != pa.binary():
            hint = '. {"bytes", "path"} 객체라면 ["bytes"]를 먼저 꺼내세요'
            raise TypeError(
                f"{kind}은(는) {what} 파일의 바이트가 아닙니다"
                f"{hint if pa.types.is_struct(kind) else ''}"
            )
        return self._decoded(values, tools)


class Resize(OnFiles):
    LARGEST = 16384

    def __init__(self, operand, width, height, crop, skip_broken):
        check_whole("width", width, 1, self.LARGEST)
        check_whole("height", height, 1, self.LARGEST)
        self._children = (operand,)
        self.target = images.Target(width, height, bool(crop), bool(skip_broken))

    def _show(self):
        target = self.target
        options = "".join(
            f", {name}=True" for name in ("crop", "skip_broken") if getattr(target, name)
        )
        return f"{self._children[0]!r}.resize({target.width}, {target.height}{options})"

    def _decoded(self, values, tools):
        return tools.images.resized(values, self.target)


class Resample(OnFiles):
    def __init__(self, operand, rate, seconds, skip_broken):
        check_whole("rate", rate, audio.LOWEST_RATE, audio.HIGHEST_RATE)
        if seconds is not None:
            number = isinstance(seconds, (int, float)) and not isinstance(seconds, bool)
            if not number or not 1 <= round(min(max(seconds * rate, 0), 2**62)) <= audio.LONGEST:
                raise ExpressionError(
                    f"seconds는 0보다 크고, 한 칸의 값이 {audio.LONGEST:,}개를 넘지 않아야 합니다: "
                    f"{seconds!r}"
                )
        self._children = (operand,)
        self.target = audio.Target(rate, seconds, bool(skip_broken))

    def _show(self):
        target = self.target
        seconds = "" if target.seconds is None else f", seconds={target.seconds!r}"
        skip = ", skip_broken=True" if target.skip_broken else ""
        return f"{self._children[0]!r}.resample({target.rate}{seconds}{skip})"

    def _new_bytes(self, values=None):
        if values is None or values.type != pa.binary():
            return self.target.nbytes
        return audio.result_bytes(values, self.target)

    def _decoded(self, values, tools):
        return tools.audio.resampled(values, self.target)


class Mel(OnValues):
    def __init__(self, operand, bands, window, step, rate):
        known = operand.target.rate if isinstance(operand, Resample) else None
        if known is None and rate is None:
            raise ExpressionError(
                "1초의 표본 수를 알 수 없습니다. mel(80, rate=16000)처럼 적거나 "
                "resample()에 바로 이어 쓰세요"
            )
        if None not in (known, rate) and known != rate:
            raise ExpressionError(f"resample({known})한 소리인데 rate가 {rate!r}입니다")
        rate = known or rate
        check_whole("rate", rate, audio.LOWEST_RATE, audio.HIGHEST_RATE)
        window = round(rate / 40) if window is None else window
        step = round(rate / 100) if step is None else step
        check_whole("window", window, 2, spectrum.LONGEST_WINDOW)
        check_whole("step", step, 1, audio.LONGEST)
        check_whole("bands", bands, 1, window // 2)
        self._children = (operand,)
        self.target = spectrum.Target(bands, rate, window, step)
        if known and operand.target.count is not None:
            self._check_length(operand.target.count)

    def _show(self):
        target = self.target
        sizes = f"window={target.window}, step={target.step}, rate={target.rate}"
        return f"{self._children[0]!r}.mel({target.bands}, {sizes})"

    def _check_length(self, samples):
        least = max(self.target.window // 2 + 1, self.target.step)
        if samples < least:
            raise ExpressionError(
                f"소리가 {samples:,}개뿐이라 짧습니다. "
                f"window와 step이 지금 같으면 {least:,}개는 되어야 합니다"
            )

    def _apply(self, values, tools):
        kind = values.type
        sound = holds_many(kind) and pa.types.is_floating(item_type(kind))
        if not sound or is_array(kind) and len(kind.shape) != 1:
            raise TypeError(f"{kind}은(는) 소리가 아닙니다. resample(16000)의 결과에 쓰세요")
        if is_array(kind):
            self._check_length(kind.shape[0])
        return tools.spectrum.mel(values, self.target)


def check_whole(name, number, least, most):
    whole = isinstance(number, int) and not isinstance(number, bool)
    if not whole or not least <= number <= most:
        raise ExpressionError(
            f"{name}은(는) {least:,}부터 {most:,}까지의 정수여야 합니다: {number!r}"
        )


# 소리는 압축을 어차피 CPU가 풀고, 표본 수를 바꾸는 일은 CPU도 빨라서 GPU로 옮기는 값을 못 한다.
# 저장해 둔 소리로 멜을 만드는 일은 계산만 보면 GPU가 빠르지만, 시간은 대부분 읽기와 저장이 쓴다.
# 토크나이저는 CPU에만 있다.
FASTER_ON_CPU = Resample, Mel, Tokenize


class Length(OnValues):
    def __init__(self, operand):
        self._children = (operand,)

    def _show(self):
        return f"{self._children[0]!r}.length()"

    def _apply(self, values, tools):
        if holds_many(values.type):
            return tools.lists.length(values)
        check_text(values.type)
        return tools.text.length(values)


class Pad(OnValues):
    # 배열 칸 하나가 Parquet에서 읽고 쓰기 어려울 만큼 커지지 않게 한다.
    LONGEST = 2**24

    def __init__(self, operand, length, value):
        check_whole("length", length, 1, self.LONGEST)
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ExpressionError(f"채울 값은 숫자여야 합니다: {value!r}")
        self.length, self.value = length, value
        self._children = (operand,)

    def _show(self):
        return (
            f"{self._children[0]!r}.pad({self.length}{f', {self.value!r}' if self.value else ''})"
        )

    def _new_bytes(self, values=None):
        return 8 * self.length

    def _apply(self, values, tools):
        if not holds_many(values.type):
            raise TypeError(f"{values.type}은(는) 목록이 아닙니다")
        inside = item_type(values.type)
        plain = pa.from_numpy_dtype(inside.dtype) if is_array(inside) else inside
        if not _is_plain(plain):
            raise TypeError(f"숫자의 목록만 배열로 만들 수 있습니다. 칸에 든 것은 {inside}입니다")
        if pa.types.is_integer(plain):
            low, high = limits(plain)
            if self.value != self.value or not low <= self.value <= high or self.value % 1:
                raise TypeError(f"채울 값 {self.value!r}은(는) {plain}에 담을 수 없습니다")
        return tools.lists.padded(values, self.length, self.value)


class Split(OnValues):
    _per_value = True

    def __init__(self, operand, separator):
        check_wanted(separator)
        self.separator = separator
        self._children = (operand,)

    def _show(self):
        return f"{self._children[0]!r}.split({self.separator!r})"

    def _apply(self, values, tools):
        check_text(values.type)
        return tools.lists.split(values, self.separator)


class JoinText(OnValues):
    def __init__(self, operand, separator):
        if not isinstance(separator, str):
            raise ExpressionError(
                f'사이에 넣을 것은 글자여야 합니다: {separator!r}. 예: .join(", ")'
            )
        self.separator = separator
        self._children = (operand,)

    def _show(self):
        return f"{self._children[0]!r}.join({self.separator!r})"

    def _apply(self, values, tools):
        if values.type != pa.list_(pa.string()):
            raise TypeError(f"{values.type}은(는) 글자의 목록이 아닙니다")
        return tools.lists.join(values, self.separator)


class Inside(OnValues):
    """`식[2]`, `식[:3]`, `식["키"]`."""

    FARTHEST = 2**31 - 1

    def __init__(self, operand, at):
        self._children = (operand,)
        self.at = at
        numbers = (at.start, at.stop) if isinstance(at, slice) else (at,)
        if isinstance(at, slice) and at.step not in (None, 1):
            raise ExpressionError(
                "목록은 [시작:끝]으로만 자를 수 있습니다. 몇 칸씩 건너뛸 수 없습니다."
            )
        if isinstance(at, str):
            return
        for number in numbers:
            allowed = isinstance(number, int) and not isinstance(number, bool)
            if not (allowed or number is None and isinstance(at, slice)):
                raise ExpressionError(
                    f'대괄호에는 순서(0, -1), 범위(:3), 키("name")만 쓸 수 있습니다: {number!r}'
                )
            if allowed and abs(number) > self.FARTHEST:
                raise ExpressionError(f"목록에서 그렇게 먼 자리는 볼 수 없습니다: {number}")

    def _show(self):
        at = self.at
        if isinstance(at, slice):
            start, stop = ("" if edge is None else edge for edge in (at.start, at.stop))
            return f"{self._children[0]!r}[{start}:{stop}]"
        return f"{self._children[0]!r}[{at!r}]"

    def _mark(self, known, inside):
        if not isinstance(self.at, str):
            return inside
        # 글자로 둔 객체에서 꺼낸 값은 글자이고, 묶어 만든 객체는 키마다 표시를 따로 안다.
        return inside.get(self.at) if isinstance(inside, dict) else None

    def _spreads(self, values):
        # 키는 목록에 든 객체마다 꺼낸다.
        return isinstance(self.at, str) and holds_many(values[0].type)

    def _apply(self, values, tools):
        kind = values.type
        if isinstance(self.at, str):
            if kind == pa.string():
                return tools.json_text.field(values, self.at)
            if not pa.types.is_struct(kind):
                raise TypeError(f"{kind}에는 키가 없습니다")
            names = [field.name for field in kind]
            if names.count(self.at) != 1:
                raise TypeError(f"{self.at!r}라는 키가 없습니다. 있는 키: {', '.join(names)}")
            return tools.lists.field(values, self.at)
        if kind == pa.string():
            if isinstance(self.at, slice):
                return tools.text.part(values, self.at.start, self.at.stop)
            raise TypeError("글자는 [:1]처럼 범위로만 자를 수 있습니다")
        if not holds_many(kind):
            hint = '. 키는 ["name"]처럼 꺼냅니다' if pa.types.is_struct(kind) else ""
            raise TypeError(f"{kind}은(는) 목록이 아닙니다{hint}")
        if is_array(kind) and not self._reaches(kind.shape[0]):
            raise TypeError(f"{kind}의 첫 축은 {kind.shape[0]:,}개뿐이라 그 자리에 값이 없습니다")
        if isinstance(self.at, slice):
            return tools.lists.part(values, self.at.start, self.at.stop)
        return tools.lists.item(values, self.at)

    def _reaches(self, count):
        """항목이 count개일 때 이 자리에 값이 있는지."""
        inside = range(count)
        return bool(inside[self.at]) if isinstance(self.at, slice) else -count <= self.at < count


class Bundle(Expr):
    """여러 값을 행마다 목록 하나로."""

    def __init__(self, parts):
        self._children = tuple(map(as_expr, parts))
        if not self._children:
            raise ExpressionError(
                '묶을 값을 하나 이상 적어 주세요. 예: gpp.array(col("x"), col("y"))'
            )

    def _show(self):
        return f"array({', '.join(map(repr, self._children))})"

    def _mark(self, known, *inside):
        return json_text.together_as_json(inside)

    def _calculate(self, *values):
        kind = bundle_type([value.type for value in values])
        rows = next(len(value) for value in values if not isinstance(value, pa.Scalar))
        values = [cast_value(value, kind) for value in values]
        return lists.bundle([repeated(v, rows) if isinstance(v, pa.Scalar) else v for v in values])


class Pack(Expr):
    """여러 값을 행마다 객체 하나로."""

    def __init__(self, parts):
        if not parts:
            raise ExpressionError(
                '객체에 넣을 값을 하나 이상 적어 주세요. 예: gpp.object(role="user", '
                'content=col("question"))'
            )
        for name in parts:
            if not isinstance(name, str):
                raise ExpressionError(f"객체의 키는 문자열이어야 합니다: {name!r}")
        self.names = tuple(parts)
        self._children = tuple(map(as_expr, parts.values()))

    def _show(self):
        parts = zip(self.names, self._children, strict=True)
        return f"object({{{', '.join(f'{name!r}: {child!r}' for name, child in parts)}}})"

    def _mark(self, known, *inside):
        return dict(zip(self.names, inside, strict=True)) if any(inside) else None

    def type(self, kinds):
        for name, kind in zip(self.names, kinds, strict=True):
            if is_array(kind):
                raise TypeError(f"크기를 맞춘 배열({name})은 객체에 넣을 수 없습니다")
            if kind == pa.null():
                raise TypeError(f"{name!r}에 None만 있어서 어떤 자료형인지 알 수 없습니다")
        return pa.struct(list(zip(self.names, kinds, strict=True)))

    def _calculate(self, *values):
        kind = self.type([value.type for value in values])
        rows = next(len(value) for value in values if not isinstance(value, pa.Scalar))
        values = [repeated(v, rows) if isinstance(v, pa.Scalar) else v for v in values]
        return lists.pack(values, kind)


class ToDatetime(OnValues):
    _per_value = True

    def __init__(self, operand, format, unit):
        if format is not None and unit is not None:
            raise ExpressionError(
                "to_datetime()에는 글자의 형식(format)과 숫자의 단위(unit) 중 하나만 적어 주세요"
            )
        self.format = format
        self.unit = None if unit is None else dates.Unit(unit)
        self.codes = dates.compile_format(format)
        self._children = (operand,)

    def _show(self):
        form = "" if self.format is None else repr(self.format)
        unit = "" if self.unit is None else f'unit="{self.unit.name}"'
        return f"{self._children[0]!r}.to_datetime({form}{unit})"

    def _apply(self, values, tools):
        kind = values.type
        if is_time(kind):
            raise TypeError("이미 날짜나 시각입니다. .to_datetime()을 빼 주세요")
        is_count = is_number(kind) and kind != pa.bool_()
        if self.unit is not None:
            if not is_count:
                hint = ". .to_int()로 먼저 바꾸거나 unit을 빼 주세요" if kind == pa.string() else ""
                raise TypeError(f"unit은 숫자 열에만 씁니다. {kind}은(는) 숫자가 아닙니다{hint}")
            return tools.dates.from_numbers(values, self.unit)
        if is_count:
            raise TypeError(f"{kind}은(는) 글자가 아닙니다{COUNT_HINT}")
        check_text(kind)
        return tools.dates.parse(values, self.codes)


# 숫자 열을 시각으로 쓰려 할 때의 안내. 20240131도 1970년부터 센 초일 수 있다. 짐작하지 않고 둘 다
# 알려준다.
COUNT_HINT = (
    '. 1970년부터 센 수라면 .to_datetime(unit="s")처럼 단위를 적어 주세요. '
    + ", ".join(f'"{name}"는 {what}' for name, what in dates.Unit.NAMES.items())
    + '. 20240131처럼 적힌 날짜라면 CSV나 JSONL을 read(..., types={"열": str})로 읽어 글자로 두고 '
    '.to_datetime("%Y%m%d")를 써 주세요'
)


class Date(Expr):
    _per_value = True

    def __init__(self, operand):
        self._children = (operand,)

    def _show(self):
        return f"{self._children[0]!r}.date()"

    def _calculate(self, values):
        check_time(values.type)
        return values.cast(pa.date32())


class DatePart(Expr):
    _per_value = True

    KINDS = {
        "year": pc.year,
        "month": pc.month,
        "day": pc.day,
        "weekday": pc.day_of_week,
        "hour": pc.hour,
        "minute": pc.minute,
        "second": pc.second,
    }

    def __init__(self, operand, part):
        self.part = part
        self._children = (operand,)

    def _show(self):
        return f"{self._children[0]!r}.{self.part}()"

    def _calculate(self, values):
        check_time(values.type, self.part in ("hour", "minute", "second"))
        return self.KINDS[self.part](values)


class When(Expr):
    def __init__(self, condition, then, otherwise):
        self._children = (as_expr(condition), as_expr(then))
        if otherwise is not None:
            self._children += (as_expr(otherwise),)

    def _show(self):
        return f"when({', '.join(map(repr, self._children))})"

    def _mark(self, known, _, *inside):
        return json_text.together_as_json(inside)

    def _spreads(self, values):
        # 조건이 칸마다 하나면 칸을 통째로 고른다.
        return holds_many(values[0].type)

    def _calculate(self, condition, *values):
        if not pa.types.is_boolean(condition.type):
            raise TypeError(f"조건이 참/거짓이 아니라 {condition.type}입니다")
        kind = common_type([value.type for value in values])
        values = [cast_value(value, kind) for value in values]
        then, otherwise = values if len(values) == 2 else (*values, pa.scalar(None, kind))
        condition = pc.fill_null(condition, False)
        if not is_array(kind):
            return pc.if_else(condition, then, otherwise)
        # Arrow의 if_else는 배열을 모른다. 배열이 담긴 바이트를 고른다.
        inside = [
            pa.scalar(None, kind.storage_type) if isinstance(value, pa.Scalar) else value.storage
            for value in (then, otherwise)
        ]
        return pa.ExtensionArray.from_storage(kind, pc.if_else(condition, *inside))


class RowNumber(Given):
    """행의 번호. NumberRows 단계가 세어 둔다."""

    _place = ROW_NUMBER

    def _show(self):
        return "row_number()"

    def _read(self, batch):
        if self._place not in batch.schema.names:
            raise ExpressionError(
                "행의 번호는 여기에 쓸 수 없습니다. with_columns(number=gpp.row_number())로 먼저 "
                "열을 만들어 주세요."
            )
        return batch.column(self._place)


class Window(Given):
    """같은 키를 가진 앞 행을 봐야 하는 식. 청크 사이를 기억하는 Remember가 계산해 둔다."""

    def __init__(self, kind, operand, keys):
        self.kind = kind
        self._children = (operand,)
        self.keys = tuple(names_of(keys))
        if not self.keys:
            raise ExpressionError(
                f'같은 흐름인지 가릴 열 이름을 적어 주세요. 예: .{kind}("src_ip", "dst_ip")'
            )
        if operand._windows():
            raise ExpressionError(
                f"앞 행을 보는 식 안에 또 넣을 수 없습니다: {self!r}. "
                "안쪽 식을 with_columns로 먼저 열로 만들어 주세요."
            )
        if operand._aggregates():
            raise ExpressionError(f"집계한 값에는 쓸 수 없습니다: {self!r}")

    @property
    def _place(self):
        return HIDDEN + self._expression_key

    def _show(self):
        return f"{self._children[0]!r}.{self.kind}({', '.join(map(repr, self.keys))})"

    def _mark(self, known):
        return self._children[0]._as_json(known)


class Aggregate(Given):
    """여러 행을 값 하나로 줄이는 식. GroupBy가 계산해 열로 넣어 둔다."""

    def __init__(self, kind, operand=None, at=None):
        """at은 quantile이 볼 자리."""
        self.kind = kind
        self.at = at
        self._children = () if operand is None else (operand,)
        if kind == "quantile" and (
            isinstance(at, bool) or not isinstance(at, int | float) or not 0 <= at <= 1
        ):
            raise ExpressionError(f"quantile()에는 0부터 1까지의 수를 적어 주세요: {at!r}")
        if operand is not None and operand._aggregates():
            raise ExpressionError(f"집계를 다시 집계할 수 없습니다: {self!r}")

    @property
    def _place(self):
        return HIDDEN + self._expression_key

    def _show(self):
        if not self._children:
            return f"{self.kind}()"
        if self.kind == "quantile" and self.at == 0.5:
            return f"{self._children[0]!r}.median()"
        return f"{self._children[0]!r}.{self.kind}({'' if self.at is None else self.at})"

    def _mark(self, known):
        # 있던 값을 그대로 주는 집계는, 글자로 둔 JSON 객체였으면 결과도 그렇다.
        same = self.kind in ("first", "last", "list", "min", "max")
        return self._children[0]._as_json(known) if same else None

    def _needs(self):
        return {name for child in self._children for name in child._columns()}

    def _read(self, batch):
        if self._place not in batch.schema.names:
            raise ExpressionError(
                f"{self!r}은(는) 여기에 쓸 수 없습니다. agg()로 먼저 구해 주세요."
            )
        return batch.column(self._place)


class Total(Given):
    """표 전체를 집계한 값이 들어 있는 열."""

    def __init__(self, aggregate):
        self.aggregate = aggregate

    @property
    def _place(self):
        return self.aggregate._place

    def _show(self):
        return repr(self.aggregate)

    def _mark(self, known):
        return known.get(self._place)


def with_totals(expr):
    """집계를, 미리 구해 둔 값의 열로 바꾼 식."""
    changed = {}
    for part in expr._parts():
        if isinstance(part, Aggregate):
            changed[part._expression_key] = Total(part)
        elif isinstance(part, Given) or all(
            changed[c._expression_key] is c for c in part._children
        ):
            changed[part._expression_key] = part
        else:
            changed[part._expression_key] = part._with_children(
                changed[c._expression_key] for c in part._children
            )
    return changed[expr._expression_key]


_COMPARISONS = {
    "==": pc.equal,
    "!=": pc.not_equal,
    "<": pc.less,
    "<=": pc.less_equal,
    ">": pc.greater,
    ">=": pc.greater_equal,
}

_LOGIC = {"&": pc.and_kleene, "|": pc.or_kleene}

# 정수끼리면 파이썬처럼 비트 연산이다. 예: col("tcp_flags") & 0x02
_BITS = {"&": pc.bit_wise_and, "|": pc.bit_wise_or}

_ARITHMETIC = {"+": pc.add_checked, "-": pc.subtract_checked, "*": pc.multiply_checked}


# 시각의 단위마다 1초가 몇 칸인지.
TICKS = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}


def _comparable(left, right):
    """견줄 수 있게 자료형을 맞춘다. 참/거짓은 0과 1로 본다.

    정수와 소수는 둘 다 float64로 비교한다. Arrow에 맡기면 소수로 정확히 바꿀 수 없는 큰 정수가 있을
    때 멈춘다. 사칙연산도 마찬가지다.
    """
    kinds = left.type, right.type
    check_comparable(*kinds)
    if kinds[0] == kinds[1]:
        return left, right
    if all(map(is_number, kinds)):
        if not all(pa.types.is_integer(kind) or kind == pa.bool_() for kind in kinds):
            return _as_float(left), _as_float(right)
        left, right = (v.cast(pa.int64()) if v.type == pa.bool_() else v for v in (left, right))
        return _with_unsigned(left, right)
    if all(map(is_time, kinds)):
        return _same_unit(left, right)
    return left, right


def _with_unsigned(left, right):
    """부호 없는 64비트 열과 상수. 그대로 두면 Arrow가 2^63을 넘는 값에서 멈춘다."""
    if pa.uint64() not in (left.type, right.type):
        return left, right
    for one, other in ((left, right), (right, left)):
        if isinstance(one, pa.Scalar) and one.type != pa.uint64() and one.is_valid:
            if one.as_py() >= 0:
                changed = one.cast(pa.uint64()), other
            else:
                # 음수보다는 언제나 크다. 넘는 값을 눌러도 답이 같다.
                changed = one, pc.min_element_wise(other, pa.scalar(2**63 - 1, pa.uint64()))
            return changed if one is left else changed[::-1]
    return left, right


def _same_unit(left, right):
    """시각의 단위를 더 잘게 나눈 쪽에 맞춘다. 날짜는 그날 0시의 시각이다."""
    left, right = (v.cast(pa.timestamp("s")) if v.type == pa.date32() else v for v in (left, right))
    check_time_zones(left.type, right.type)
    unit = max(left.type.unit, right.type.unit, key=TICKS.get)
    return tuple(value.cast(pa.timestamp(unit, value.type.tz)) for value in (left, right))


def _arithmetic(symbol, left, right):
    if symbol == "-" and is_time(left.type) and is_time(right.type):
        # 시간의 차이는 학습에 바로 쓸 수 있도록 초 단위 숫자로 준다.
        # 시각끼리 바로 빼면 Arrow가 빈 값 자리에 남은 쓰레기 값까지 계산하다가 넘쳤다고 멈춘다.
        left, right = _same_unit(left, right)
        gap = pc.subtract_checked(left.cast(pa.int64()), right.cast(pa.int64()))
        return pc.divide(_as_float(gap), float(TICKS[left.type.unit]))
    if symbol == "+" and left.type == right.type == pa.string():
        return pc.binary_join_element_wise(left, right, "")

    left, right = _as_number(left), _as_number(right)
    if symbol == "/" or left.type != right.type:
        left, right = _as_float(left), _as_float(right)
    if symbol == "/":
        return pc.divide(left, right)
    if symbol == "%":
        return elementary.combine("remainder", left, right)
    return _ARITHMETIC[symbol](left, right)


def _as_number(value):
    if pa.types.is_floating(value.type) or pa.types.is_decimal(value.type):
        return _as_float(value)
    if pa.types.is_integer(value.type) or pa.types.is_boolean(value.type):
        # 포트처럼 작은 부호 없는 정수끼리 빼면 음수가 큰 양수로 뒤집힌다.
        return value.cast(pa.int64())
    hint = ""
    if value.type == pa.string():
        hint = ". 숫자라면 .to_int()나 .to_float(), 날짜라면 .to_datetime()으로 먼저 바꿔 주세요"
    raise TypeError(f"{value.type}은(는) 숫자가 아닙니다{hint}")


def _as_float(value):
    return value.cast(pa.float64(), safe=False)


def cast_value(value, kind):
    """고르거나 묶을 값을 함께 담을 자료형으로."""
    if value.type == kind:
        return value
    if isinstance(value, pa.Scalar) and (value.type == pa.null() or pa.types.is_nested(kind)):
        return pa.scalar(value.as_py(), kind)
    if value.type == pa.null():
        return pa.nulls(len(value), kind)
    return value.cast(kind, safe=not pa.types.is_floating(kind))


def is_number(kind):
    return (
        pa.types.is_integer(kind)
        or pa.types.is_floating(kind)
        or pa.types.is_boolean(kind)
        or pa.types.is_decimal(kind)
    )


def is_time(kind):
    return kind == pa.date32() or pa.types.is_timestamp(kind)


def check_comparable(left, right):
    text = {pa.string(), pa.binary()}
    if left == right and not pa.types.is_nested(left):
        return
    if any(all(map(check, (left, right))) for check in (is_number, is_time, text.__contains__)):
        return
    hint = ""
    if pa.string() in (left, right):
        if is_number(left) or is_number(right):
            hint = ". 글자로 적힌 숫자면 .to_int()나 .to_float()로 먼저 바꿔 주세요"
        elif is_time(left) or is_time(right):
            hint = (
                ". 상수는 datetime(2024, 1, 31)처럼 적고, 글자 열은 .to_datetime()으로 먼저 바꿔 "
                "주세요"
            )
    raise TypeError(f"{left}와(과) {right}은(는) 견줄 수 없습니다{hint}")


def check_logic(symbol, left, right):
    """&와 |. 정수끼리면 파이썬처럼 비트 연산이다."""
    if left == right == pa.bool_():
        return
    if not (pa.types.is_integer(left) and pa.types.is_integer(right)):
        raise TypeError(
            f"{symbol}는 참/거짓끼리나 정수끼리만 쓸 수 있습니다: {left}와(과) {right}. "
            "조건마다 괄호를 쳤는지 확인해 주세요"
        )


def check_bytes(kind):
    if kind not in (pa.binary(), pa.string()):
        raise TypeError(f"{kind}은(는) 바이트가 아닙니다")


def check_wanted(wanted):
    if not isinstance(wanted, str) or not wanted:
        raise ExpressionError(f"찾을 글자를 하나 이상 적어 주세요: {wanted!r}")


def check_text(kind):
    if kind != pa.string():
        raise TypeError(f"{kind}은(는) 글자가 아닙니다")


def check_time(kind, needs_clock=False):
    """날짜나 시각인지. needs_clock이면 시각이어야 한다."""
    if kind == pa.string():
        raise TypeError("글자입니다. .to_datetime()으로 먼저 바꿔 주세요")
    if kind == pa.date32() and needs_clock:
        raise TypeError("날짜에는 시각이 없습니다")
    if not is_time(kind):
        hint = COUNT_HINT if is_number(kind) and kind != pa.bool_() else ""
        raise TypeError(f"{kind}은(는) 날짜나 시각이 아닙니다{hint}")


def check_time_zones(left, right):
    if (left.tz is None) != (right.tz is None):
        raise TypeError(
            "시간대가 있는 시각과 없는 시각은 비교하거나 뺄 수 없습니다. datetime을 쓴다면 "
            "tzinfo=timezone.utc를 넣거나 빼서 열과 맞춰 주세요"
        )


def common_type(kinds):
    """when()의 두 값처럼 한 열에 담을 값들의 자료형. None은 어디에나 담긴다."""
    kinds = [kind for kind in kinds if kind != pa.null()]
    if not kinds:
        raise TypeError("값이 모두 None이라 어떤 자료형인지 알 수 없습니다")
    if len(set(kinds)) == 1:
        return kinds[0]
    if any(map(is_array, kinds)):
        raise TypeError(f"배열은 크기가 같은 배열하고만 고를 수 있습니다: {_listed(kinds)}")
    if all(map(is_time, kinds)):
        times = [kind for kind in kinds if kind != pa.date32()]
        for kind in times:
            check_time_zones(kind, times[0] if len(times) == len(kinds) else pa.timestamp("s"))
        # 단위가 더 잘게 나뉜 쪽. pa.scalar가 만드는 datetime은 us다.
        return max(times, key=lambda kind: TICKS[kind.unit])
    if all(pa.types.is_integer(kind) or pa.types.is_boolean(kind) for kind in kinds):
        return pa.int64()
    if all(map(is_number, kinds)):
        return pa.float64()
    if all(map(pa.types.is_list, kinds)):
        return pa.list_(common_type([kind.value_type for kind in kinds]))
    if all(map(pa.types.is_struct, kinds)):
        raise TypeError(f"{_mismatch(kinds)} 한 열에 든 객체는 모양이 같아야 합니다")
    raise TypeError(f"{'와 '.join(map(str, kinds))}를 한 열에 담을 수 없습니다")


def bundle_type(kinds):
    """array()로 묶은 값의 자료형."""
    kinds = [kind for kind in kinds if kind != pa.null()] or kinds
    if any(map(is_array, kinds)):
        raise TypeError("크기를 맞춘 배열은 목록에 넣을 수 없습니다")
    if len(set(kinds)) > 1 and any(map(pa.types.is_nested, kinds)):
        raise TypeError(f"{_mismatch(kinds)} 한 목록에 든 것은 모양이 같아야 합니다")
    if len(set(kinds)) > 1 and pa.uint64() in kinds:
        # int64에도 float64에도 다 담을 수 없다.
        raise TypeError("부호 없는 64비트 정수는 다른 자료형과 묶을 수 없습니다")
    return common_type(kinds)


def _listed(kinds):
    return ", ".join(map(str, dict.fromkeys(kinds)))


def _mismatch(kinds):
    """모양이 다른 목록이나 객체의 어디가 다른지."""
    if not all(map(pa.types.is_struct, kinds)):
        return f"{_listed(kinds)}은(는) 서로 다릅니다."
    names = [[field.name for field in kind] for kind in kinds]
    other = next((one for one in names if one != names[0]), None)
    if other:
        return f"객체의 키나 그 순서가 다릅니다: ({', '.join(names[0])}), ({', '.join(other)})."
    for fields in zip(*kinds, strict=True):
        types = [field.type for field in fields]
        if len(set(types)) > 1:
            return f"객체의 {fields[0].name!r}에 든 자료형이 다릅니다: {_listed(types)}."
    return "객체의 모양이 서로 다릅니다."


def _is_plain(kind):
    return pa.types.is_integer(kind) or pa.types.is_floating(kind)


ON_CPU = SimpleNamespace(
    text=text,
    tokenize=tokenization.tokenize,
    to_type=to_type,
    dates=dates,
    lists=lists,
    json_text=json_text,
    images=images,
    audio=audio,
    spectrum=spectrum,
    equal=lambda left, right: pc.equal(*_comparable(left, right)),
)


def as_expr(value):
    if isinstance(value, Expr):
        return value
    if isinstance(value, pa.Array | pa.ChunkedArray) or getattr(value, "ndim", 0):
        raise ExpressionError(
            "배열은 열로 넣을 수 없습니다. 행마다 값이 다르면 기준이 되는 열과 함께 파일로 저장한 "
            "뒤 join()으로 붙여 주세요. 모든 행에 같은 목록을 넣으려면 list()로 바꿔 주세요."
        )
    return Literal(value)


def as_operand(value):
    """계산하거나 견줄 값. 빈 값과 계산하면 언제나 빈 값이라 None은 잘못 쓴 것으로 본다."""
    if value is None:
        raise ExpressionError("None과는 비교할 수 없습니다. 빈 값은 .is_null()로 찾으세요.")
    return as_expr(value)


def names_of(columns, known=None):
    """열 이름들. `col("a")`라고 적거나 목록으로 묶어 적은 것도 받는다. 같은 이름은 하나로 친다.

    known은 표에 있는 열들이다. 주면 그 안에 있는지까지 본다.
    """
    names = []
    for column in columns:
        if isinstance(column, list | tuple | set):
            names += names_of(column)
            continue
        name = column.name if isinstance(column, Column) else column
        if not isinstance(name, str):
            raise ExpressionError(
                f"여기에는 열 이름을 적어야 합니다: {name!r}. 계산한 값을 쓰려면 "
                "with_columns(이름=식)으로 먼저 열을 만들어 주세요."
            )
        names.append(name)
    for name in names if known is not None else ():
        if name not in known:
            raise UnknownColumnError.among(name, known)
    return list(dict.fromkeys(names))


def _inside(part):
    """다른 단계가 미리 계산하는 식의 안쪽."""
    return part._children if isinstance(part, Aggregate | Window) else ()


def outside_aggregates(expr):
    """집계로 감싸지 않은 열. `col("a") - col("b").min()`이면 a."""
    given = [part for part in expr._parts() if isinstance(part, Given)]
    outside = [part for part in given if not isinstance(part, Aggregate)]
    return {part.name if isinstance(part, Column) else repr(part) for part in outside}


def col(name):
    """열을 가리킨다. 예: `col("length") / 1500`"""
    if not isinstance(name, str):
        raise ExpressionError(f"열 이름은 문자열이어야 합니다: {name!r}")
    return Column(name)


def count():
    """그룹에 들어 있는 행의 수."""
    return Aggregate("count")


def row_number():
    """몇 번째 행인지. 0부터 세고, 앞에서 filter() 등을 했으면 남은 행만 센다.

    예: `with_columns(id=gpp.row_number())`, 열에 하나만은 `filter(gpp.row_number() % 10 == 0)`
    """
    return RowNumber()


def random(seed=0, *columns):
    """행마다 0 이상 1 미만의 무작위 수. seed가 같으면 언제나 같다.

    열을 적으면 그 열의 값이 같은 행은 같은 수를 받는다. 예: `gpp.random(0, "user") < 0.1`
    """
    return Random(seed, *map(col, names_of(columns)))


def array(*values):
    """여러 값을 행마다 목록 하나로 묶는다. 예: `with_columns(x=gpp.array(col("a"), col("b")))`

    정수와 소수가 섞이면 모두 소수가 된다. 객체나 목록도 모양이 같으면 묶을 수 있다.
    """
    return Bundle(values)


def object(parts=None, /, **named):
    """여러 값을 행마다 객체 하나로 묶는다. 예: `gpp.object(role="user", content=col("question"))`

    파이썬의 이름으로 쓸 수 없는 키는 dict로 적는다. 예: `gpp.object({"top-k": col("k")})`
    """
    return Pack({**(parts or {}), **named})


def when(condition, then, otherwise=None):
    """조건이 참이면 then, 아니면 otherwise. otherwise가 없으면 빈 값이다."""
    return When(condition, then, otherwise)
