"""help()가 보여주는 사용 예.

help()를 부르는 사람이 궁금한 것은 함수 목록이 아니라 "내 데이터로 이걸 하려면 뭐라고 치는가"다.
그래서 그 표의 열 이름을 넣어, 자료형에 맞고 그대로 실행되는 예만 보여준다. 함수 하나의 자세한
설명은 파이썬의 help(data.join)이 이미 해 준다.
"""

import re
import unicodedata

import pyarrow as pa

from gpuprep.arrays import is_array

START = """\
import gpuprep as gpp
from gpuprep import col

열기            data = gpp.read("orders.csv")       CSV, JSONL, Parquet, 그림, 소리, PCAP, LAS 등
나뉜 파일 열기  data = gpp.read("orders/*.csv")
할 수 있는 일   data.help()                         열어 둔 데이터에 맞는 예
저장하기        data.write("result.parquet")        이때 처음부터 끝까지 처리한다

이어서 쓰는 예:
  (
      gpp.read("orders.csv")
      .filter(col("quantity") > 0)
      .select("city", paid=col("price") * col("quantity"))
      .write("result.parquet")
  )"""


def table_examples(schema):
    """(하려는 일, [(설명, 코드)])의 목록."""
    names = schema.names
    number = _pick(schema, _is_plain_number)
    key = _pick(schema, lambda kind: kind == pa.string()) or _pick(schema, pa.types.is_integer)
    anything = names[0]
    in_order = number or _pick(schema, lambda k: not (pa.types.is_nested(k) or is_array(k)))

    if number:
        condition = f"{_col(number)} > 0"
        total = f"gpp.count(), mean={_col(number)}.mean()"
    else:
        condition = f"~{_col(anything)}.is_null()"
        total = "gpp.count()"
    groups = {
        "고르기": [
            ("조건에 맞는 행만", f"data.filter({condition})"),
            ("필요한 열만", f"data.select({', '.join(map(_quote, names[:2]))})"),
        ],
        "계산하기": [("표 전체를 한 행으로", f"data.agg(rows={total})")],
        "세우고 붙이기": [("순서대로", f"data.sort({_quote(in_order)})")] if in_order else [],
        "저장하기": [("파일로", 'data.write("result.parquet")')],
    }
    if number:
        groups["계산하기"].insert(0, ("새 열", f"data.with_columns(double={_col(number)} * 2)"))
    if key:
        groups["계산하기"].append(
            ("같은 값끼리 묶어서", f"data.group_by({_quote(key)}).agg(rows={total})")
        )
        groups["세우고 붙이기"].append(
            ("다른 표의 열 붙이기", f'data.join(gpp.read("other.csv"), on={_quote(key)})')
        )
    return [(title, examples) for title, examples in groups.items() if examples]


def column_examples(schema, name):
    """이 열의 자료형으로 할 수 있는 일."""
    kind = schema.field(name).type
    x = _col(name)
    if _is_plain_number(kind):
        examples = [
            ("조건으로 고르기", f"data.filter({x} > 0)"),
            ("통계", f"data.agg(mean={x}.mean(), std={x}.std(), highest={x}.max())"),
            ("크기 맞추기", f"data.with_columns(scaled=({x} - {x}.mean()) / {x}.std())"),
            ("큰 값 누르기(로그)", f"data.with_columns(small={x}.log1p())"),
            ("범위 밖은 경계 값으로", f"data.with_columns(inside={x}.clip(0, 100))"),
            ("조건에 따라 바꾸기", f"data.with_columns(positive=gpp.when({x} > 0, {x}, 0))"),
        ]
        if pa.types.is_integer(kind):
            examples.append(("번호로 열에 하나만 고르기", f"data.filter({x} % 10 == 0)"))
        others = pa.schema([field for field in schema if field.name != name])
        key = _pick(others, lambda other: other == pa.string())
        if key:
            before = f"{x} - {x}.previous({_quote(key)})"
            examples.append((f"같은 {key}의 앞 행과 차이", f"data.with_columns(change={before})"))
        examples.append(("큰 것부터", f"data.sort({_quote(name)}, descending=True)"))
    elif kind == pa.string():
        examples = [
            ("같은 값만 고르기", f'data.filter({x} == "...")'),
            ("이 말이 든 행 빼기", f'data.filter(~{x}.contains("..."))'),
            ("처음 맞는 숫자 글자", f'data.with_columns(found={x}.find("[0-9]+", regex=True))'),
            ("소문자로, 앞뒤 빈칸 없이", f"data.with_columns(clean={x}.strip().lower())"),
            (
                "이어진 빈칸을 하나로",
                f'data.with_columns(clean={x}.replace(" +", " ", regex=True))',
            ),
            ("짧은 글 빼기", f"data.filter({x}.length() >= 10)"),
            ("같은 값은 첫 행만", f"data.drop_duplicates({_quote(name)})"),
            ("학습용 번호로", f"data.encode({_quote(name)})"),
            ("값마다 세기", f"data.group_by({_quote(name)}).agg(rows=gpp.count())"),
            ("쉼표로 나눠 목록으로", f'data.with_columns(parts={x}.split(","))'),
            ("날짜라면 시각으로", f"data.with_columns(time={x}.to_datetime())"),
            ("날짜의 시만", f"data.with_columns(hour={x}.to_datetime().hour())"),
            ("모양이 다른 날짜", f'data.with_columns(time={x}.to_datetime("%m/%d/%Y"))'),
        ]
    elif pa.types.is_timestamp(kind) or kind == pa.date32():
        examples = [
            ("요일(월요일이 0)", f"data.with_columns(weekday={x}.weekday())"),
            ("연도와 월", f"data.with_columns(year={x}.year(), month={x}.month())"),
            ("이른 것부터", f"data.sort({_quote(name)})"),
        ]
        if kind != pa.date32():
            examples[1:1] = [
                ("시", f"data.with_columns(hour={x}.hour())"),
                (
                    "23시와 0시가 가깝게",
                    f"data.with_columns(sin=({x}.hour() * 6.283185 / 24).sin(), "
                    f"cos=({x}.hour() * 6.283185 / 24).cos())",
                ),
                ("날짜만", f"data.with_columns(day={x}.date())"),
                ("처음부터 몇 초", f"data.with_columns(seconds={x} - {x}.min())"),
            ]
    elif kind == pa.bool_():
        examples = [
            ("참인 행만", f"data.filter({x})"),
            ("거짓인 행만", f"data.filter(~{x})"),
            ("참과 거짓 세기", f"data.group_by({_quote(name)}).agg(rows=gpp.count())"),
        ]
    elif kind == pa.binary():
        examples = [
            ("길이", f"data.with_columns(size={x}.size())"),
            ("UTF-8 글이라면 글자로", f"data.with_columns(text={x}.to_text())"),
            ("앞 2바이트를 숫자로", f"data.with_columns(first={x}.uint(0, 2))"),
            (
                "그림이라면 224x224 배열로",
                f"data.select(x={x}.resize(224, 224, skip_broken=True))",
            ),
            (
                "소리라면 16kHz로 5초",
                f"data.select(x={x}.resample(16000, seconds=5, skip_broken=True))",
            ),
        ]
    elif is_array(kind) and kind.dtype == "float32" and len(kind.shape) == 1:
        examples = [
            (
                "16kHz 소리라면 멜 스펙트로그램으로",
                f"data.with_columns(mel={x}.mel(80, rate=16000))",
            ),
            ("이 열만 남기기", f"data.select({_quote(name)})"),
        ]
    elif pa.types.is_list(kind):
        examples = [
            ("첫 항목", f"data.with_columns(first={x}[0])"),
            ("앞의 세 개만", f"data.with_columns(few={x}[:3])"),
            ("항목의 수", f"data.with_columns(size={x}.length())"),
            ("항목마다 한 행으로", f"data.explode({_quote(name)})"),
        ]
        if pa.types.is_struct(kind.value_type) and kind.value_type.num_fields:
            key = kind.value_type.field(0).name
            examples.insert(
                1, (f"첫 항목의 {key}", f"data.with_columns(first={x}[0][{_quote(key)}])")
            )
        elif kind.value_type == pa.string():
            examples.insert(1, ("항목이 객체라면 키로", f'data.with_columns(first={x}[0]["..."])'))
            examples.insert(3, ("이 항목이 든 행만", f'data.filter({x}.contains("..."))'))
            examples.insert(3, ("이어서 글자 하나로", f'data.with_columns(text={x}.join(", "))'))
        elif _is_plain_number(kind.value_type):
            examples.insert(2, ("이 항목이 든 행만", f"data.filter({x}.contains(1))"))
            if pa.types.is_integer(kind.value_type):
                examples.append(
                    (
                        "빈 토큰이 없는 목록을 블록으로",
                        f"data.drop_nulls({_quote(name)}).blocks({_quote(name)}, 128)",
                    )
                )
    elif pa.types.is_struct(kind) and kind.num_fields:
        examples = [
            (f"{field.name}만 꺼내기", f"data.with_columns(value={x}[{_quote(field.name)}])")
            for field in list(kind)[:5]
        ]
    else:
        examples = [("이 열만 남기기", f"data.select({_quote(name)})")]
    return [*examples, ("빈 값이 아닌 행만", f"data.filter(~{x}.is_null())")]


def show_table(schema):
    groups = table_examples(schema)
    more = [
        ("어떤 열이 있는지", "data.columns"),
        ("열 하나로 할 수 있는 일", f"data.help({_quote(schema.names[0])})"),
        ("함수 하나를 자세히", "help(data.join)"),
    ]
    groups.append(("더 보기", more))
    room = max(_width(what) for _, examples in groups for what, _ in examples)
    print("\n\n".join(f"{title}\n{_lines(examples, room)}" for title, examples in groups))


# show()에서 칸 하나가 차지할 수 있는 너비.
WIDEST = 32


def show_rows(table):
    """표를 줄을 맞춰 보여준다. 긴 값은 줄인다."""
    columns = []
    for field, values in zip(table.schema, table.columns, strict=True):
        kind = _type_name(field.type)
        cells = [_fitted(_shown(value)) for value in values]
        room = max(map(_width, [_fitted(field.name), kind, *cells]))
        is_number = _is_plain_number(field.type)
        columns.append([_padded(cell, room, is_number) for cell in (field.name, kind, *cells)])
    for line in zip(*columns, strict=True):
        print("  ".join(line).rstrip())
    if not table.num_rows:
        print("(행이 없습니다)")


def _shown(value):
    """칸 하나를 한 줄로. 큰 것은 통째로 글자로 바꾸지 않는다."""
    if not value.is_valid:
        return "(빈 값)"
    kind = value.type
    if is_array(kind):
        return f"[{kind}]"
    if pa.types.is_list(kind):
        inside = value.values
        return f"[{', '.join(map(_shown, inside[:8]))}{', ...' if len(inside) > 8 else ''}]"
    if pa.types.is_struct(kind):
        return f"{{{', '.join(f'{name}: {_shown(value[name])}' for name in value)}}}"
    if kind == pa.binary():
        return f"({len(value.as_py()):,}바이트)"
    if pa.types.is_timestamp(kind):
        return pa.array([value], kind).cast(pa.string())[0].as_py()
    if pa.types.is_floating(kind):
        return f"{value.as_py():.6g}"
    text = str(value.as_py())[: 2 * WIDEST]
    return "".join(letter if letter.isprintable() else " " for letter in text)


def _fitted(text):
    if _width(text) <= WIDEST:
        return text
    kept, room = "", WIDEST - 3
    for letter in text:
        room -= _width(letter)
        if room < 0:
            break
        kept += letter
    return f"{kept}..."


def _padded(text, room, to_right):
    text = _fitted(text)
    blank = " " * (room - _width(text))
    return blank + text if to_right else text + blank


def show_column(schema, name):
    examples = column_examples(schema, name)
    print(f"{name}: {_type_name(schema.field(name).type)}")
    print(_lines(examples, max(_width(what) for what, _ in examples)))
    if schema.field(name).type == pa.string():
        x = _col(name)
        print(
            "\n토큰화 (tokenizer.json과 [text] 설치 필요)  "
            f'data.select(tokens={x}.tokenize("tokenizer.json"))'
        )


def _pick(schema, fits):
    """예에 넣을 열. 번호로 쓰는 열은 더하거나 묶을 일이 드물어 다른 열이 없을 때만 쓴다."""
    found = [field.name for field in schema if fits(field.type)]
    others = [name for name in found if not re.search(r"(^|[_ -])id$|[a-z]Id$|ID$", name)]
    return next(iter(others or found), None)


def _is_plain_number(kind):
    return pa.types.is_integer(kind) or pa.types.is_floating(kind)


def _quote(name):
    plain = name.isprintable() and not {'"', "\\"} & set(name)
    return f'"{name}"' if plain else repr(name)


def _col(name):
    return f"col({_quote(name)})"


def _type_name(kind):
    if pa.types.is_integer(kind):
        return "정수"
    if pa.types.is_floating(kind):
        return "소수"
    if pa.types.is_timestamp(kind):
        return f"시각({kind.tz})" if kind.tz else "시각"
    if pa.types.is_list(kind):
        return f"{_type_name(kind.value_type)} 목록"
    if pa.types.is_struct(kind):
        return f"객체({', '.join(field.name for field in kind)})"
    if is_array(kind):
        return str(kind)
    names = {
        pa.string(): "글자",
        pa.bool_(): "참/거짓",
        pa.date32(): "날짜",
        pa.binary(): "바이트",
    }
    return names.get(kind, str(kind))


def _lines(examples, room):
    return "\n".join(f"  {what}{' ' * (room - _width(what))}  {code}" for what, code in examples)


def _width(text):
    """터미널에서 차지하는 칸. 한글은 두 칸이다."""
    return sum(2 if unicodedata.east_asian_width(letter) in "WF" else 1 for letter in text)
