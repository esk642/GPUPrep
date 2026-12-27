"""찾을 글자나 정규식을 상태 표로 바꾼다.

libcudf와 Arrow의 정규식은 서로도, 파이썬과도 규칙이 조금씩 다르고, libcudf는 드문 패턴에서
프로그램째 죽었다. 그래서 문법은 파이썬의 re가 읽게 하고, 그것을 "지금 상태에서 이 글자를
만나면 다음 상태"라는 표로 바꾼다. CPU(text.py)와 GPU(gpu/text.py)는 같은 표를 따라가기만 하므로
답이 같다. 되돌아가며 다시 맞춰 보는 일이 없어서, 찾기는 어떤 패턴이든 글자마다 한 번만 본다.

표는 두 개다. 하나는 앞에서부터 읽으며 가장 먼저 시작하는 일치의 끝을 찾고, 다른 하나는 그 끝에서
거꾸로 읽으며 시작을 찾는다. 찾기만 할 때는 앞의 것만 있으면 된다.
"""

import re
from functools import cache

import numpy as np

from gpuprep.errors import ExpressionError

try:
    from re import _constants as names
    from re import _parser as parser
except ImportError:  # 파이썬 3.10
    import sre_constants as names
    import sre_parse as parser

LAST_LETTER = 0x10FFFF
MOST_NODES = 20_000
# 상태의 번호와 글자의 종류는 16비트로 적는다. 표가 작아야 CPU의 캐시에 들어간다.
MOST_STATES = 10_000
MOST_KINDS = 2**16
MOST_CELLS = 32_000_000
# 표를 만들며 거치는 노드와 칸의 수. 이만큼이면 1초쯤 걸린다.
MOST_STEPS = 5_000_000

# 글 안의 자리. 정규식의 ^와 $가 맞는지는 여기에 달렸다.
AT_BEGIN = 3  # 맨 앞이면 더한다.
MIDDLE, BEFORE_LAST_NEWLINE, AT_END = 0, 1, 2

# 쓸 수 없는 문법마다 사용자가 알아볼 이름과 대신 쓸 것.
SIMPLER = "더 단순한 패턴으로 나눠 주세요"
UNSUPPORTED = {
    "GROUPREF": ("\\1처럼 앞에서 찾은 것을 다시 찾기는", SIMPLER),
    "GROUPREF_EXISTS": ("(?(1)...)처럼 앞에서 찾았는지에 따라 다르게 찾기는", SIMPLER),
    "ASSERT": ("(?=...)처럼 앞뒤를 미리 보기는", SIMPLER),
    "ASSERT_NOT": ("(?!...)처럼 앞뒤를 미리 보기는", SIMPLER),
    "AT_BOUNDARY": (
        "\\b는",
        "낱말의 앞은 (^|\\W), 뒤는 (\\W|$)로 적어 주세요. 바꿀 때는 그 앞뒤 글자도 함께 바뀝니다",
    ),
    "AT_NON_BOUNDARY": ("\\B는", SIMPLER),
    # 여기서는 되돌아가며 다시 맞추지 않으므로 빨라지려고 쓸 필요가 없다.
    "POSSESSIVE_REPEAT": ("a++처럼 되돌아가지 않는 반복은", "a+처럼 보통의 반복으로 적어 주세요"),
    "ATOMIC_GROUP": ("(?>...)는", "(?:...)로 적어 주세요"),
}
SETTINGS = (
    (re.IGNORECASE, "(?i)", "대소문자를 무시하려면 먼저 .lower()를 쓰고 소문자로 찾아 주세요"),
    (re.MULTILINE, "(?m)", "줄의 처음은 (^|\\n), 줄의 끝은 (\\n|$)로 적어 주세요"),
    (re.DOTALL, "(?s)", "줄바꿈까지 맞는 .은 [\\s\\S]로 적어 주세요"),
    (re.VERBOSE, "(?x)", "패턴에서 빈칸과 주석을 빼고 적어 주세요"),
    (re.ASCII, "(?a)", "\\d는 [0-9], \\w는 [0-9A-Za-z_]로 적어 주세요"),
)


class Pattern:
    """찾을 것 하나. text와 gpu/text가 함께 쓴다."""

    def __init__(self, source, plain=None):
        """plain은 정규식이 아니라 적힌 그대로 찾을 때 사용자가 적은 글이다."""
        self.source = source
        self._plain = plain
        self._steps = 0
        letters = Letters(self)
        try:
            tree = parser.parse(source)
            self._can_be_empty = tree.getwidth()[0] == 0
            self.check_settings(tree.state.flags)
            self.repeats_nothing = False
            forward = Machine(self, letters, tree, backward=False)
            self._backward = Machine(self, letters, tree, backward=True)
        except RecursionError as error:
            raise self.too_complex() from error
        except (re.error, OverflowError) as error:
            raise ExpressionError(
                f"정규식 {source!r}을(를) 읽을 수 없습니다: {error}. 글자 그대로 찾으려면 "
                "regex=True를 빼 주세요."
            ) from error
        self.is_anchored = forward.is_anchored
        # 글자마다의 종류. 마지막 칸보다 뒤에 있는 글자는 모두 마지막 칸과 같다.
        self.kinds, self._accepted = letters.kinds()
        self.forward = forward.table(self._accepted, self.kinds)
        self.backward = None  # 맞는 범위를 찾을 때만 쓴다. 더 복잡할 때도 있어 필요할 때 만든다.

    def check_findable(self):
        """맞는지만이 아니라 어디부터 어디까지 맞는지도 정할 수 있는 패턴인지."""
        if self.repeats_nothing:
            raise self.unsupported(
                "빈 글자일 수도 있는 묶음의 반복은", "(a*)+는 a+처럼 한 글자는 꼭 있게 적어 주세요"
            )
        if self.backward is None:
            self.backward = self._backward.table(self._accepted, self.kinds)

    def check_replaceable(self):
        """찾기에는 쓸 수 있어도, 어디부터 어디까지 바꿀지는 정할 수 없는 패턴이 있다."""
        if self._can_be_empty:
            raise ExpressionError(
                f"정규식 {self.source!r}은(는) 빈 글자에도 맞아서 바꿀 곳을 정할 수 없습니다. "
                "*를 +로 바꾸는 것처럼 한 글자는 꼭 있게 적어 주세요."
            )
        self.check_findable()

    def spend(self, steps):
        """표를 만드는 일을 이만큼 더 한다. 끝없이 커지는 패턴은 여기서 멈춘다."""
        self._steps += steps
        if self._steps > MOST_STEPS:
            raise self.too_complex()

    def too_complex(self):
        if self._plain is not None:
            return ExpressionError(
                f"찾을 글이 너무 깁니다: {self._plain[:80]!r}... ({len(self._plain):,}글자). "
                "앞부분만 적거나 여러 번으로 나눠 주세요."
            )
        return ExpressionError(
            f"정규식 {self.source[:80]!r}이(가) 너무 복잡합니다. {{100}} 같은 반복 횟수나 겹친 "
            "괄호를 줄이거나 여러 번으로 나눠 주세요."
        )

    def unsupported(self, what, advice=SIMPLER):
        return ExpressionError(f"정규식 {self.source!r}에서 {what} 쓸 수 없습니다. {advice}.")

    def check_settings(self, flags):
        for flag, name, advice in SETTINGS:
            if flags & flag:
                raise self.unsupported(f"{name} 설정은", advice)


class Letters:
    """패턴에 나오는 글자의 집합들. 같은 집합은 여러 번 나와도 한 번만 센다."""

    ALL = None, None

    def __init__(self, pattern):
        self._pattern = pattern
        self._numbers = {}
        self._ranges = []

    def number(self, op, value):
        """이 집합의 번호."""
        key = op, tuple(value) if op is names.IN else value
        if key not in self._numbers:
            self._numbers[key] = len(self._ranges)
            self._ranges.append(_ranges(op, value))
        return self._numbers[key]

    def kinds(self):
        """어느 집합도 구별하지 않는 글자끼리 한 종류로 묶는다.

        (글자마다의 종류, 집합마다 받는 종류들)
        """
        edges = {edge for ranges in self._ranges for one in ranges for edge in one}
        bounds = sorted({0} | edges - {LAST_LETTER + 1})
        where = {bound: i for i, bound in enumerate([*bounds, LAST_LETTER + 1])}
        inside = [[] for _ in bounds]
        for number, ranges in enumerate(self._ranges):
            for begin, end in ranges:
                self._pattern.spend(where[end] - where[begin])
                for i in range(where[begin], where[end]):
                    inside[i].append(number)
        numbers = {}
        kinds = [numbers.setdefault(tuple(sets), len(numbers)) for sets in inside]
        if len(numbers) > MOST_KINDS:
            raise self._pattern.too_complex()
        accepted = [[] for _ in self._ranges]
        for sets, kind in numbers.items():
            for number in sets:
                accepted[number].append(kind)
        # 흔한 글자는 표의 끝을 넘는지 보지 않고 찾는다.
        size = max(bounds[-1] + 1, 128)
        table = np.repeat(np.array(kinds, np.uint16), np.diff(bounds, append=size))
        return table, accepted


class Machine:
    """정규식을 읽는 순서대로 이은 상태들. 한쪽 방향만 맡는다."""

    LETTER, SPLIT, ANCHOR, FOUND = range(4)

    def __init__(self, pattern, letters, tree, backward):
        self._pattern = pattern
        self._letters = letters
        self._backward = backward
        self.is_anchored = False
        self._nodes = [(self.FOUND, None, None)]
        start = self._sequence(tree, 0)
        if not backward:
            # 여기서 시작하는 일치가 없으면 다음 글자에서 시작해 본다. 먼저 시작한 쪽이 이긴다.
            again = self._add(self.SPLIT, None)
            skip = self._add(self.LETTER, letters.number(*Letters.ALL), again)
            self._nodes[again] = (self.SPLIT, None, (start, skip))
            start = again
        self._start = start

    def _add(self, kind, what, following=()):
        if len(self._nodes) >= MOST_NODES:
            raise self._pattern.too_complex()
        self._nodes.append((kind, what, following))
        return len(self._nodes) - 1

    def _sequence(self, items, following):
        """items를 다 지나면 following으로 간다. 뒤의 것부터 만들어야 갈 곳을 안다."""
        for op, value in items if self._backward else reversed(items):
            following = self._item(op, value, following)
        return following

    def _item(self, op, value, following):
        if op in (names.LITERAL, names.NOT_LITERAL, names.ANY, names.IN):
            return self._add(self.LETTER, self._letters.number(op, value), following)
        if op is names.BRANCH:
            branches = tuple(self._sequence(branch, following) for branch in value[1])
            return self._add(self.SPLIT, None, branches)
        if op is names.SUBPATTERN:
            _, added, removed, inside = value
            self._pattern.check_settings(added | removed)
            return self._sequence(inside, following)
        if op in (names.MAX_REPEAT, names.MIN_REPEAT):
            return self._repeat(*value, op is names.MAX_REPEAT, following)
        if op is names.AT and value in (
            names.AT_BEGINNING,
            names.AT_BEGINNING_STRING,
            names.AT_END,
            names.AT_END_STRING,
        ):
            self.is_anchored = True
            return self._add(self.ANCHOR, value, following)
        name = str(value if op is names.AT else op)
        raise self._pattern.unsupported(*UNSUPPORTED.get(name, (f"{name}은(는)",)))

    def _repeat(self, least, most, inside, greedy, following):
        after = following
        narrowest, widest = inside.getwidth()
        if most > 1 and narrowest == 0:
            self._pattern.repeats_nothing = True
        if widest == 0:
            # 글자를 읽지 않는 묶음은 몇 번을 되풀이해도 한 번과 같다.
            least, most = min(least, 1), min(most, 1)
        if most is names.MAXREPEAT:
            following = self._add(self.SPLIT, None)
            again = self._sequence(inside, following)
            ways = (again, after) if greedy else (after, again)
            self._nodes[following] = (self.SPLIT, None, ways)
        else:
            for _ in range(most - least):
                again = self._sequence(inside, following)
                ways = (again, after) if greedy else (after, again)
                following = self._add(self.SPLIT, None, ways)
        for _ in range(least):
            following = self._sequence(inside, following)
        return following

    def table(self, accepted, kinds):
        """(상태마다 자리마다 글자 종류마다 다음 상태, 상태마다 자리마다 찾았는지).

        상태 0은 더 볼 것이 없다는 뜻이고 1에서 시작한다. 상태 하나는 지금 있을 수 있는 노드들이고,
        앞쪽일수록 우선이다. accepted는 글자의 집합마다 받는 종류들이다.
        """
        self._accepted = accepted
        self._newline = int(kinds[ord("\n")])
        self._nowhere = np.zeros(int(kinds.max()) + 1, np.uint16)
        self._states = [(), (self._start,)]
        self._numbers = {state: number for number, state in enumerate(self._states)}
        self._came_from = [[], []]
        self._anew = {}
        places = range(2 * AT_BEGIN if self.is_anchored else 1)
        following, found, alive = [], [], []
        for number, _ in enumerate(self._states):  # 도는 동안 늘어난다.
            if len(self._states) * len(places) * len(self._nowhere) > MOST_CELLS:
                raise self._pattern.too_complex()
            for place in places:
                begins, end = divmod(place, AT_BEGIN)
                # 글자를 하나라도 읽었으면 읽기 시작하는 쪽의 끝일 수 없다. 그런 자리까지 따라가면
                # ^.{100}$ 같은 흔한 패턴의 상태가 끝없이 늘어난다.
                has_read = end != AT_END if self._backward else not begins
                row, done = self._nowhere, False
                if number and (has_read or number == 1):
                    row, done = self._follow(number, place, has_read)
                following.append(row)
                found.append(done)
                if done and has_read:
                    alive.append(number)
        # 무엇을 읽어도 더는 맞을 수 없는 상태로는 가지 않고 멈춘다. 안 그러면 ^로 시작하는 패턴이
        # 첫 글자에서 틀려도 글을 끝까지 읽는다.
        kept = np.zeros(len(self._states), np.uint16)
        while alive:
            number = alive.pop()
            if not kept[number]:
                kept[number] = number
                alive += self._came_from[number]
        shape = len(self._states), len(places)
        return (
            kept[np.array(following)].reshape(*shape, len(self._nowhere)),
            np.array(found, np.uint8).reshape(shape),
        )

    def _follow(self, number, place, has_read):
        """이 상태가 이 자리에서 (글자의 종류마다 갈 상태의 번호, 이미 다 찾았는지)."""
        begins, end = divmod(place, AT_BEGIN)
        state, row = self._states[number], self._nowhere.copy()
        # 앞으로 읽을 때, 다음 글자에서 새로 시작하는 길은 우선순위가 맨 뒤이고 어느 상태에서나
        # 같다. 그래서 자리마다 한 번만 구한다.
        starts_anew = not self._backward and number != 1 and state[-1] == self._start
        letters, done = self._reach(state[:-1] if starts_anew else state, begins, end)
        if starts_anew and not done:
            row, done = self._anew[place]
            row = row.copy()
            self._came_from[1].append(number)
        targets = {}
        if not (begins if self._backward else end == AT_END):  # 더 읽을 글자가 있다.
            only_newline = not self._backward and end == BEFORE_LAST_NEWLINE
            for letter, to in letters:
                for kind in self._accepted[letter]:
                    if not only_newline or kind == self._newline:
                        targets.setdefault(kind, []).append(to)
        for kind, after in targets.items():
            after += self._states[row[kind]]
            self._pattern.spend(len(after))
            # 거꾸로 읽을 때는 가장 멀리 간 것을 찾으므로 우선순위가 없다.
            after = tuple(sorted(set(after)) if self._backward else dict.fromkeys(after))
            if after not in self._numbers:
                if len(self._states) >= MOST_STATES:
                    raise self._pattern.too_complex()
                self._numbers[after] = len(self._states)
                self._states.append(after)
                self._came_from.append([])
            row[kind] = self._numbers[after]
            if has_read:
                self._came_from[row[kind]].append(number)
        if number == 1:
            self._anew[place] = row, done
        return row, done

    def _reach(self, state, begins, end):
        """글자를 더 읽지 않고 갈 수 있는 글자 노드의 (집합, 다음 노드)들과, 이미 다 찾았는지."""
        letters, seen = [], set()
        ahead = list(reversed(state))
        while ahead:
            node = ahead.pop()
            if node in seen:
                continue
            seen.add(node)
            kind, what, following = self._nodes[node]
            if kind == self.LETTER:
                letters.append((what, following))
            elif kind == self.SPLIT:
                ahead += reversed(following)
            elif kind == self.ANCHOR:
                holds = {
                    names.AT_END: end != MIDDLE,
                    names.AT_END_STRING: end == AT_END,
                }.get(what, begins)
                if holds:
                    ahead.append(following)
            elif not self._backward:
                break  # 이보다 뒤의 것은 우선순위에서 졌다.
        self._pattern.spend(len(seen))
        return letters, 0 in seen


def _ranges(op, value):
    """글자의 집합 하나를 겹치지 않는 (첫 글자, 마지막 글자의 다음)들로."""
    if op is None:
        return [(0, LAST_LETTER + 1)]
    if op is names.LITERAL:
        return [(value, value + 1)]
    if op is names.NOT_LITERAL:
        return _all_but([(value, value + 1)])
    if op is names.ANY:
        return _all_but([(10, 11)])
    found, negated = [], False
    for kind, what in value:
        if kind is names.NEGATE:
            negated = True
        elif kind is names.LITERAL:
            found.append((what, what + 1))
        elif kind is names.RANGE:
            found.append((what[0], what[1] + 1))
        else:
            found += _category(what)
    found = _all_but(found)
    return found if negated else _all_but(found)


def _all_but(ranges):
    left, at = [], 0
    for begin, end in sorted(ranges):
        if begin > at:
            left.append((at, begin))
        at = max(at, end)
    return left + ([(at, LAST_LETTER + 1)] if at <= LAST_LETTER else [])


@cache
def _category(name):
    """\\d, \\w, \\s와 그 반대. 파이썬처럼 한글도 \\w다."""
    tests = {
        names.CATEGORY_DIGIT: str.isdecimal,
        names.CATEGORY_SPACE: str.isspace,
        names.CATEGORY_WORD: lambda letter: letter.isalnum() or letter == "_",
    }
    opposite = {
        names.CATEGORY_NOT_DIGIT: names.CATEGORY_DIGIT,
        names.CATEGORY_NOT_SPACE: names.CATEGORY_SPACE,
        names.CATEGORY_NOT_WORD: names.CATEGORY_WORD,
    }
    if name in opposite:
        return _all_but(_category(opposite[name]))
    test = tests[name]
    inside = np.array([test(chr(i)) for i in range(LAST_LETTER + 1)], np.int8)
    edges = np.flatnonzero(np.diff(inside, prepend=0, append=0)).tolist()
    return list(zip(edges[::2], edges[1::2], strict=True))
