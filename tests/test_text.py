"""글자 열에서 찾고 바꾸기. 기준은 파이썬의 str과 re다."""

import random
import re
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col, count, text
from gpuprep.patterns import Pattern

TEXTS = [
    "광고) 좋은 <b>상품</b> 010-1234-5678",
    "  Hello\tWORLD \n",
    "",
    None,
    "É é Σ 🙂",
    "\u3000전각 빈칸\u3000",
    "a\n",
    "http://x.kr/a?b=1 그리고 https://y.kr",
]


@pytest.fixture
def texts(tmp_path):
    path = tmp_path / "texts.parquet"
    pq.write_table(pa.table({"t": TEXTS, "n": range(len(TEXTS))}), path)
    return gpp.read(path)


def results(rows, dataset):
    return [row["x"] for row in rows(dataset)]


@pytest.mark.parametrize(
    "make, same",
    [
        (lambda c: c.lower(), str.lower),
        (lambda c: c.upper(), str.upper),
        (lambda c: c.strip(), str.strip),
        (lambda c: c.length(), len),
        (lambda c: c.contains("광고"), lambda t: "광고" in t),
        (lambda c: c.contains("."), lambda t: "." in t),
        (lambda c: c.starts_with("광고"), lambda t: t.startswith("광고")),
        (lambda c: c.ends_with("a"), lambda t: t.endswith("a")),
        (lambda c: c.contains("a$", regex=True), lambda t: bool(re.search("a$", t))),
        (lambda c: c.replace("<b>", "["), lambda t: t.replace("<b>", "[")),
        (lambda c: c.replace("<[^>]+>", "", regex=True), lambda t: re.sub("<[^>]+>", "", t)),
        (
            lambda c: c.replace(r"https?://\S+", "주소", regex=True),
            lambda t: re.sub(r"https?://\S+", "주소", t),
        ),
        # 바꿔 넣을 것은 적힌 그대로다.
        (
            lambda c: c.replace(r"\d{3}-\d{4}-\d{4}", r"\1", regex=True),
            lambda t: re.sub(r"\d{3}-\d{4}-\d{4}", lambda _: r"\1", t),
        ),
        (
            lambda c: c.strip().lower().replace(" ", "").length() > 5,
            lambda t: len(t.strip().lower().replace(" ", "")) > 5,
        ),
    ],
)
def test_same_as_python(texts, rows, make, same):
    expected = [None if value is None else same(value) for value in TEXTS]
    assert results(rows, texts.select(x=make(col("t")))) == expected


def random_pattern(rng, depth=2):
    def one():
        chance = rng.random()
        if chance < 0.45:
            return re.escape(rng.choice("ab1 <>/가🙂.\n"))
        if chance < 0.75:
            return rng.choice(
                [".", "[ab]", "[^a]", "[^<>]", "[가-나]", r"\w", r"\s", r"\d", r"\W", r"[^\s<]"]
            )
        if chance < 0.8:
            return rng.choice(["^", "$", r"\A", r"\Z"])
        return f"({random_pattern(rng, depth - 1)})" if depth else "a"

    def several():
        for _ in range(rng.randrange(1, 4)):
            piece = one()
            often = rng.choice(["", "", "", "+", "*", "?", "{2}", "{1,2}", "+?", "*?", "??"])
            yield piece if piece in ("^", "$", r"\A", r"\Z") else piece + often

    return "|".join("".join(several()) for _ in range(rng.choice([1, 1, 2])))


@pytest.mark.parametrize("seed", range(4))
def test_random_patterns(device, seed):
    rng = random.Random(seed)
    checked = 0
    for _ in range(60):
        source = random_pattern(rng)
        values = [
            None
            if rng.random() < 0.05
            else "".join(rng.choices("ab1 <>/가é🙂\n.", k=rng.randrange(14)))
            for _ in range(80)
        ]
        array, expected = pa.array(values, pa.string()).slice(3), values[3:]
        try:
            pattern = Pattern(source)
        except gpp.ExpressionError as error:
            assert "복잡" in str(error)
            continue
        python = re.compile(source)
        found = on(device, "contains", array, pattern).to_pylist()
        assert found == [v if v is None else bool(python.search(v)) for v in expected], source
        try:
            pattern.check_replaceable()
        except gpp.ExpressionError:
            continue
        changed = on(device, "replace", array, pattern, "가b")
        changed.validate(full=True)
        assert changed.to_pylist() == [
            v if v is None else python.sub("가b", v) for v in expected
        ], source
        checked += 1
    assert checked > 15


# 글자가 저마다 다른 낱말 목록과 긴 문구
LETTERS = random.Random(0)
ENGLISH = ["".join(LETTERS.choices("abcdefghijklmnopqrstuvwxyz", k=7)) for _ in range(1000)]
KOREAN = ["".join(chr(LETTERS.randrange(0xAC00, 0xD7A4)) for _ in range(3)) for _ in range(1000)]
PHRASE = "".join(KOREAN[:700])


@pytest.mark.parametrize(
    "source",
    [
        r"^\d{3}-\d{4}-\d{4}$",
        r"^\w{8,20}$",
        r"^\w{8,20}_\w*$",
        r"^.{100}$",
        r"^.{1,140}$",
        r"^.{0,30}광고",
        r"^https?://[^/]+/.{0,40}\?",
        r"[ab]{12}a[ab]*",
        r"\w{500}",
        pytest.param("|".join(ENGLISH), id="영어 낱말 1,000개"),
        pytest.param("|".join(KOREAN), id="한글 낱말 1,000개"),
        pytest.param(PHRASE, id="2,100글자 문구"),
        r"$\n?",
        r"a$\n",
        r"\n^a",
        r"(^|\n)광고($|\n)",
        r"(){3}광고",
        r"(^){2}광고",
        r"(^)*광고",
    ],
)
def test_useful_patterns_are_not_too_complex(device, source):
    """길이를 정한 칸과 금칙어 목록처럼 흔한 패턴은 거절하지 않고, 답은 re와 같다."""
    values = [None, "", "\n", "\n\n", "a\n", "b\na", ENGLISH[-1], f"가{KOREAN[-1]}나"]
    values += ["010-1234-5678", "010-1234-5678\n", "x010-1234-5678", "abcd_1234"]
    values += ["a" * 21, "가" * 8, "ab" * 7, "a" * 499, "가a1" * 200]
    values += ["b" * 12, "b" * 99, "b" * 100, "b" * 101, "b\n" * 50]
    values += ["가" * 30 + "광고", "가" * 31 + "광고", "광고\n", "x\n광고\n"]
    values += ["https://x.kr/" + "a" * 40 + "?", "https://x.kr/" + "a" * 41 + "?"]
    values += [PHRASE[1:], PHRASE, f"{PHRASE[:-1]}{PHRASE}끝"]
    array, python = pa.array(values), re.compile(source)
    pattern = Pattern(source)
    want = [value if value is None else bool(python.search(value)) for value in values]
    assert on(device, "contains", array, pattern).to_pylist() == want
    try:
        pattern.check_replaceable()
    except gpp.ExpressionError as error:
        # 거꾸로 읽으면 어느 _가 그 _인지 몰라 갈래가 몇만 개다. 바꾸기만 못 한다.
        assert ("복잡" if source == r"^\w{8,20}_\w*$" else "한 글자는 꼭") in str(error)
        return
    want = [value if value is None else python.sub("-", value) for value in values]
    assert on(device, "replace", array, pattern, "-").to_pylist() == want


@pytest.mark.parametrize("source", ["광고", r"\d+", r"\s$", r"^[가-나]", "[ab]+?1"])
def test_long_texts(device, source):
    """행 하나가 길어도, 여러 스레드가 나눠 맡을 만큼 많아도 re와 같다."""
    rng = random.Random(0)
    words = ["광고 ", "ab1", "가나다라", "12345", "x" * 300, "\n", "🙂 ", "hello "]
    values = [
        None if rng.random() < 0.1 else "".join(rng.choices(words, k=rng.choice([0, 3, 900])))
        for _ in range(800)
    ]
    # 긴 글이 앞에 몰려 있어도 고르게 나눠 맡는다.
    array = pa.array(["", *values, "광고1 " * 200_000, *values], pa.string()).slice(1)
    assert array.nbytes > 5 << 20
    values, python, pattern = array.to_pylist(), re.compile(source), Pattern(source)
    want = [value if value is None else bool(python.search(value)) for value in values]
    assert on(device, "contains", array, pattern).to_pylist() == want
    pattern.check_replaceable()
    changed = on(device, "replace", array, pattern, "<가>")
    changed.validate(full=True)
    assert changed.to_pylist() == [
        value if value is None else python.sub("<가>", value) for value in values
    ]


def test_reading_stops_when_nothing_more_can_match():
    """맨 앞이 틀렸거나 이미 찾았으면 글의 나머지를 읽지 않는다."""
    for source in (r"\A광고", r"^#", r"^\d{4}-"):
        pattern = Pattern(source)
        following, _ = pattern.forward
        other = pattern.kinds[ord("x")]
        assert not following[1, :, other].any(), source


def test_broken_utf8_is_left_alone():
    """Parquet의 글자 열은 UTF-8이 맞는지 보지 않고 읽는다. GPU의 커널도 이 답을 낸다."""
    broken = pa.array([b"x\xc3A", b"\xea\xb0", b"\xffA\xb0A", b"A"], pa.binary())
    broken = pa.Array.from_buffers(pa.string(), len(broken), broken.buffers())
    pattern = Pattern("Á")
    pattern.check_replaceable()
    kept = text.replace(broken, pattern, "-").cast(pa.binary())
    assert kept.to_pylist() == [b"x\xc3A", b"\xea\xb0", b"\xffA\xb0A", b"A"]


def test_text_beyond_2gb_is_explained():
    ends = np.array([0, 2**31], np.int64)
    with pytest.raises(pa.ArrowInvalid, match="chunk_size"):
        text.packed(np.empty(0, np.uint8), ends, np.array([True]))


def on(device, name, array, *arguments):
    if device == "cpu":
        return getattr(text, name)(array, *arguments)
    from gpuprep.gpu import text as on_gpu
    from gpuprep.gpu.table import GpuColumn

    return getattr(on_gpu, name)(GpuColumn.from_arrow(array), *arguments).to_arrow()


def test_every_letter(device):
    """대소문자와 빈칸은 유니코드의 모든 글자에서 CPU와 GPU가 같다."""
    letters = pa.array([f"a{chr(i)}b " for i in range(1, 0x110000) if not 0xD800 <= i < 0xE000])
    edges = pa.array([f"{chr(i)}b" for i in range(1, 0x110000) if not 0xD800 <= i < 0xE000])
    assert text.strip(edges).to_pylist() == [value.strip() for value in edges.to_pylist()]
    if device == "gpu":
        for kind in ("lower", "upper"):
            assert on(device, "change_case", letters, kind).equals(text.change_case(letters, kind))
        assert on(device, "strip", edges).equals(text.strip(edges))
        assert on(device, "length", letters).equals(text.length(letters))


def test_many_words_at_once(texts, rows):
    words = [f"낱말{i}" for i in range(400)] + ["좋은", "WORLD"]
    found = results(rows, texts.select(x=col("t").contains("|".join(words), regex=True)))
    assert found == [True, True, False, None, False, False, False, False]


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda c: c.contains(""), "하나 이상"),
        (lambda c: c.contains("(a", regex=True), "regex=True를 빼"),
        (lambda c: c.contains(r"(a)\1", regex=True), "다시 찾기"),
        (lambda c: c.contains("a(?=b)", regex=True), "미리 보기"),
        (lambda c: c.contains(r"\ba", regex=True), r"\\b는 쓸 수 없습니다"),
        (lambda c: c.contains(r"a\Bb", regex=True), r"\\B는 쓸 수 없습니다"),
        (lambda c: c.contains("(?i)a", regex=True), "lower"),
        (lambda c: c.contains("(?i:a)b", regex=True), "lower"),
        (lambda c: c.contains("(?m)^a", regex=True), r"\(\?m\) 설정은.*줄의 처음은"),
        (lambda c: c.contains("(?s)a.b", regex=True), r"\(\?s\) 설정은.*\[\\s\\S\]"),
        (lambda c: c.contains("(?x)a b", regex=True), r"\(\?x\) 설정은.*빈칸과 주석"),
        (lambda c: c.contains("(?a)a", regex=True), r"\(\?a\) 설정은.*\[0-9\]"),
        (lambda c: c.contains("(" * 2000 + "a" + ")" * 2000, regex=True), "괄호를 줄이거나"),
        (lambda c: c.contains(r"\w{9999999}", regex=True), "복잡"),
        (lambda c: c.contains("가나다라" * 10_000), "찾을 글이 너무 깁니다.*40,000글자"),
        (lambda c: c.contains("(a|b)*a(a|b){15}", regex=True), "복잡"),
        (lambda c: c.replace("a*", "", regex=True), "한 글자는 꼭"),
        (lambda c: c.replace("(a*)+b", "", regex=True), "한 글자는 꼭"),
        (lambda c: c.replace("a", None), "글자여야"),
    ],
)
def test_problems_are_explained(make, message):
    with pytest.raises(gpp.ExpressionError, match=message):
        make(col("t"))


@pytest.mark.skipif(sys.version_info < (3, 11), reason="파이썬 3.11부터 있는 문법")
@pytest.mark.parametrize("source, better", [("a++b", r"a\+처럼"), ("(?>a)b", r"\(\?:\.\.\.\)로")])
def test_new_syntax_is_explained(source, better):
    with pytest.raises(gpp.ExpressionError, match=better):
        col("t").contains(source, regex=True)


def test_only_text(texts):
    with pytest.raises(gpp.ExpressionError, match="글자가 아닙니다"):
        texts.select(x=col("n").contains("1"))


@pytest.fixture
def cities(tmp_path):
    def write(name, *cities):
        path = tmp_path / f"{name}.parquet"
        table = pa.table({"city": pa.array(cities, pa.string()), "n": range(len(cities))})
        pq.write_table(table, path, row_group_size=2)
        return gpp.read(path, chunk_size=1)

    return write


def test_drop_duplicates(cities, rows):
    data = cities("a", "서울", "부산", None, "서울", None, "대구", "부산")
    assert [row["n"] for row in rows(data.drop_duplicates("city"))] == [0, 1, 2, 5]
    assert len(rows(data.drop_duplicates())) == 7
    assert [row["n"] for row in rows(data.select(n=col("n") / 7 > 9).drop_duplicates())] == [False]
    with pytest.raises(gpp.UnknownColumnError):
        data.drop_duplicates("없음")


def test_encode(cities, rows, tmp_path, device):
    data = cities("a", "서울", "부산", None, "서울", "대구")
    assert rows(data.encode("city")) == [
        {"city": code, "n": n} for n, code in enumerate([2, 1, None, 2, 0])
    ]
    table = tmp_path / "cities.parquet"
    data.categories("city").write(table, progress=False, device=device)
    assert pq.read_table(table).to_pylist() == [
        {"city": "대구", "city_code": 0},
        {"city": "부산", "city_code": 1},
        {"city": "서울", "city_code": 2},
    ]
    # 다른 데이터에도 같은 번호를 붙인다. 처음 보는 값은 빈 값이다.
    others = cities("b", "부산", "제주").join(gpp.read(table), on="city", how="left")
    assert [row["city_code"] for row in rows(others)] == [1, None]
    with pytest.raises(gpp.ExpressionError, match="하나 이상"):
        data.encode()


def test_encode_then_group(cities, rows):
    data = cities("a", "b", "a", "b").encode("city", "n").group_by("city").agg(rows=count())
    assert rows(data) == [{"city": 1, "rows": 2}, {"city": 0, "rows": 1}]
