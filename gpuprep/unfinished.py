"""끝내지 못한 결과를 남겨 두었다가 이어서 하기.

    결과.parquet.partial        지금까지 저장한 것
    결과.parquet.partial.rows   정렬이나 묶기가 모아 둔 행
    결과.parquet.partial.notes  그것들이 어디까지 온전하고, 입력의 어디부터 다시 읽으면 되는지

가끔 입력에 표식(Mark)을 넣어 단계들을 함께 지나가게 한다. 표식이 저장하는 곳까지 왔으면 그 앞의
행은 모두 저장됐거나, 행을 모아 두는 단계가 갖고 있다. 그런 단계는 표식이 지나갈 때 갖고 있던 것을
파일로 남기고 그 자리를 표식에 적는다(Place). 그래서 표식 하나에 이어 하는 데 필요한 것이 다 있다.

입력이 끝난 뒤에는 정렬처럼 모아 둔 것을 내보내는 단계가 스스로 표식을 낸다. 그 단계보다 앞의
단계들은 다 끝났으므로 표식에 없다.
"""

import json
import os
import threading
import time
from contextlib import suppress
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version

import pyarrow as pa

try:
    import fcntl
except ImportError:
    fcntl = None

from gpuprep.conveyor import undisturbed
from gpuprep.errors import GPUPrepError
from gpuprep.identity import digest
from gpuprep.ram import Scratch, same_columns, write_tables

# 이보다 자주 남기지 않는다. 중단되면 많아야 이만큼을 다시 한다. 남길 때마다 GPU에 모으던 것을
# 끊고 디스크에 다 쓰일 때까지 확인하므로 너무 잦으면 느려진다.
SECONDS_APART = 30

# 남기는 내용의 뜻을 바꾸면 올린다. 예전 것을 잘못 이어 쓰지 않게 한다.
FORMAT = 3

# 남기는 데 든 시간의 이만큼이 지나기 전에는 다시 남기지 않는다. 모아 둔 행이 많고 디스크가 느리면
# 30초마다 남기는 것만으로도 버겁다.
TIMES_SPENT = 10


@dataclass
class Mark:
    """이 앞의 입력은 모두 앞서갔다는 표식."""

    after: object  # 다음에 읽기 시작할 곳. 뜻은 형식마다 다르다.
    end: int  # 진행 화면에 쓰는 파일 위치
    rows_read: int
    # 행을 모아 두는 단계의 이름마다, 이어 할 때 필요한 것. 단계를 지나며 채워진다.
    states: dict = field(default_factory=dict)
    # 이 번호보다 앞의 파일 중에서 states에 없는 것은 더 쓸 일이 없다.
    next_file: int = 0


def apart(step, items):
    """표식 앞까지의 행을 step이 모두 내보낸 뒤에 표식을 내보낸다."""
    if step.handles_marks:
        yield from step.run(items)
        return
    items = iter(items)
    mark = None

    def until_mark():
        nonlocal mark
        while (item := next(items, None)) is not None:
            if isinstance(item, Mark):
                mark = item
                return
            # 다음 단계가 처리하는 동안 여기서도 붙들고 있으면 메모리를 두 배로 쓴다.
            box = [item]
            del item
            yield box.pop()

    while True:
        mark = None
        yield from step.run(until_mark())
        if mark is None:
            return
        yield mark


class Place:
    """행을 모아 두는 단계 하나가 이어 하는 데 필요한 것을 두는 자리.

    state는 전에 남긴 것이고, 없으면 비어 있다. 그대로 JSON에 적을 수 있는 값만 담는다.
    """

    def __init__(self, unfinished=None, name=""):
        """unfinished가 없으면 아무것도 남기지 않는다. join()으로 붙일 표를 읽을 때 그렇다."""
        self._unfinished = unfinished
        self._name = name
        self.state = dict(unfinished.states.get(name, {})) if unfinished else {}

    def inner(self, name):
        """단계 안에 또 있는 자리."""
        return Place(self._unfinished, f"{self._name}.{name}")

    def scratch(self, ram):
        """행을 디스크에 둘 곳. 남길 수 있으면 이름 있는 파일에 둔다."""
        if self._unfinished is None or not self._unfinished.is_wanted:
            return ram.scratch()
        return self._unfinished.shelf(ram)

    def add(self, mark, **state):
        """지나가는 표식에 적어 넘긴다. 남기지 못했으면 그 표식은 버린다."""
        if self._unfinished is None or not self._unfinished.is_wanted:
            return
        mark.states[self._name] = mark.states.get(self._name, {}) | state
        yield mark

    def is_due(self):
        return self._unfinished is not None and self._unfinished.is_due()

    def mark(self, **state):
        """입력을 다 받은 단계가 스스로 내는 표식. is_due()일 때만 부른다."""
        yield from self.add(self._unfinished.mark(), **state)


class Shelf(Scratch):
    """이어 할 때 다시 볼 표를 두는 곳. 한 번 적은 파일은 바꾸지 않는다."""

    def __init__(self, unfinished, folder, check):
        super().__init__(folder, check)
        self._unfinished = unfinished
        self._opened = {}

    @property
    def gave_up(self):
        return not self._unfinished.is_wanted

    def _store(self, tables):
        if self.gave_up:
            return super()._store(tables)
        return [(self.load(place), place) for place in self._write(tables)]

    def keep(self, tables):
        """표마다 파일로 남긴 곳. 남기지 못하면 이어 하기를 그만두고 빈 목록을 준다.

        이어 하기는 덤이라서, 디스크가 모자란다고 하던 일을 멈추지 않는다.
        """
        began = time.monotonic()
        try:
            return [] if self.gave_up else self._write(tables)
        except OSError:
            self._unfinished.give_up()
            return []
        finally:
            self._unfinished.spent += time.monotonic() - began

    def _write(self, tables):
        places = []
        for schema, alike in same_columns(tables):
            number, path = self._unfinished.new_file()
            with open(path, "wb") as file:
                counts = write_tables(file, schema, alike)
            first = 0
            for count in counts:
                places.append({"file": number, "first": first, "count": count})
                first += count
        return places

    def load(self, place):
        """keep()이나 store()가 남긴 표. 읽을 때까지 RAM을 쓰지 않는다."""
        number, first, count = place["file"], place["first"], place["count"]
        if number not in self._opened:
            with open(self._unfinished.file(number), "rb") as file:
                content = self._content(file)
            self._opened[number] = content.read_all().to_batches(), content.schema
        batches, schema = self._opened[number]
        return pa.Table.from_batches(batches[first : first + count], schema)

    def __exit__(self, *_):
        super().__exit__()
        self._opened.clear()


class Unfinished:
    """결과 파일 하나의 끝내지 못한 부분."""

    def __init__(self, path, identity):
        """identity는 입력과 할 일이 같은지 견줄 글자. None이면 이어 하지 않는다."""
        self.partial = path.with_name(path.name + ".partial")
        # 읽을 수 있는 확장자로 끝나면, 이 폴더의 파일을 모두 읽는 일이 이것까지 데이터로 읽는다.
        self._notes = path.with_name(path.name + ".partial.notes")
        self._fresh = path.with_name(path.name + ".partial.notes.new")
        self._rows = path.with_name(path.name + ".partial.rows")
        self._identity = identity
        self._thread = None
        # 임시 파일이 지금 이 실행의 것인지와, 그동안 쥐고 있는 잠금.
        self._is_ours = False
        self._held = None
        # 처리하는 스레드가 그만두는 것과 저장하는 스레드가 남기는 것이 겹치지 않게 한다.
        self._lock = threading.Lock()
        self._marked = time.monotonic()
        self.spent = 0
        self._synced = set()
        # 이미 남긴 것의 내용. 없으면 None. begin()에서 읽는다.
        self.state = None
        self._next_file = 0
        # 단계들이 지금까지 받은 입력: (다음에 읽을 곳, 파일 위치, 읽은 행의 수)
        self.received = None

    @property
    def is_wanted(self):
        return self._identity is not None

    @property
    def states(self):
        return self.state["states"] if self.state else {}

    def is_due(self):
        """표식을 낼 때가 됐는지."""
        if not self.is_wanted or self.received is None:
            return False
        # 간격을 0으로 두고 시험할 때는 언제나 낸다.
        apart = SECONDS_APART * max(1, TIMES_SPENT * self.spent / 30)
        return time.monotonic() - self._marked >= apart

    def mark(self):
        self._marked = time.monotonic()
        self.spent = 0
        return Mark(*self.received)

    def leaving(self, mark):
        """표식이 모든 단계를 지났을 때 부른다. 단계들은 그동안 다른 일을 하지 않는다."""
        mark.next_file = self._next_file

    def shelf(self, ram):
        return ram.scratch(lambda folder, check: Shelf(self, folder, check))

    def new_file(self):
        self._rows.mkdir(exist_ok=True)
        self._next_file += 1
        return self._next_file - 1, self.file(self._next_file - 1)

    def file(self, number):
        return self._rows / f"{number}.arrow"

    def _hold(self):
        """쓰는 동안 다른 프로그램이 같은 결과를 만들지 못하게 임시 파일을 잠근다.

        둘이 함께 쓰면 둘 다 성공한 것처럼 끝나고 섞인 파일이 남는다. 잠금은 프로그램이 갑자기
        꺼져도 운영체제가 풀어 준다. 윈도우에는 이런 잠금이 없어 막지 못한다.
        """
        if fcntl is None:
            self.partial.touch()
            return
        while True:
            held = open(self.partial, "ab")
            try:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.close()
                raise GPUPrepError(
                    f"다른 프로그램이 같은 결과를 저장하고 있습니다: {self.partial}. "
                    "끝날 때까지 기다리거나 다른 이름으로 저장해 주세요."
                ) from None
            except OSError:
                pass  # 잠글 수 없는 네트워크 드라이브도 있다.
            self._held = held
            # 여는 사이에 먼저 하던 쪽이 끝나 진짜 이름을 붙였으면, 잠근 것은 남의 결과다.
            with suppress(FileNotFoundError):
                if os.path.samestat(os.fstat(held.fileno()), os.stat(self.partial)):
                    return
            self._release()

    def _let_go(self):
        """이 뒤로는 같은 이름의 임시 파일이 있어도 다른 프로그램의 것이다."""
        self._is_ours = False
        self._release()

    def _release(self):
        if self._held is not None:
            self._held.close()
            self._held = None

    def finish(self, path):
        """다 쓴 임시 파일에 진짜 이름을 붙인다."""
        self._wait()
        # 디스크에 닿기 전에 이름부터 바꾸면, 전원이 나갔을 때 속이 빈 결과가 완성된 것처럼 남는다.
        with open(self.partial, "r+b") as file:
            os.fsync(file.fileno())
        os.replace(self.partial, path)
        self._forget()
        self._let_go()

    def way(self, choose, most):
        """같은 결과를 만드는 1~most번 방법 중 하나. 전에 하던 것이 남아 있으면 그 방법을 잇는다.

        남은 RAM이나 디스크가 달라져 다른 방법을 고르면, 남긴 것을 쓰지 못하고 처음부터 하게 된다.
        """
        if not self.is_wanted:
            return choose()
        identity = self._identity
        for number in range(1, most + 1):
            self._identity = _with_way(identity, number)
            if self.load():
                return number
        chosen = choose()
        self._identity = _with_way(identity, chosen)
        return chosen

    def load(self):
        """전에 남긴 것 중 이 일을 이어 할 수 있는 것. 없으면 None."""
        if not self.is_wanted:
            return None
        try:
            state = json.loads(self._notes.read_text(encoding="utf-8"))
            if state["identity"] != self._identity:
                return None
            sizes = {self.partial: _end(state)}
            sizes |= {self.file(number): size for number, size in state["files"]}
            whole = all(path.stat().st_size >= size for path, size in sizes.items())
            return state if whole else None
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            return None

    def begin(self):
        """쓸 파일을 준비하고, 이미 저장된 부분들이 끝나는 위치를 돌려준다."""
        self._hold()
        self._is_ours = True
        self.state = self.load()
        if self.state is None:
            os.truncate(self.partial, 0)
            self._forget()
            return []
        self._next_file = self.state["next_file"]
        self.received = tuple(self.state[name] for name in ("after", "end", "rows_read"))
        # 갑자기 꺼졌으면 확인하지 못한 내용이 뒤에 더 붙어 있을 수 있다.
        os.truncate(self.partial, _end(self.state))
        self._remove_files(kept={number for number, _ in self.state["files"]})
        return self.state["ends"]

    def save(self, mark, ends, rows, saved):
        """여기까지 온전하다고 적는다. 디스크를 기다리는 일은 다른 스레드가 한다."""
        self._wait()
        if not self.is_wanted:
            return
        state = {
            "identity": self._identity,
            "ends": list(ends),
            "after": mark.after,
            "end": mark.end,
            "saved": saved,
            "rows": rows,
            "rows_read": mark.rows_read,
            "states": mark.states,
            "next_file": mark.next_file,
        }
        self._thread = threading.Thread(target=self._put, args=(state,), name="gpuprep-notes")
        self._thread.daemon = True
        with undisturbed():
            self._thread.start()

    def _put(self, state):
        numbers = _files_in(state["states"])
        began = time.monotonic()
        with self._lock:
            try:
                if not self.is_wanted:
                    return
                # 내용이 디스크에 닿기 전에 적으면, 전원이 나갔을 때 없는 내용을 있다고 믿게 된다.
                # 모아 둔 행의 파일은 한 번 적으면 바뀌지 않으므로 한 번만 확인한다.
                for path in [self.partial, *map(self.file, numbers - self._synced)]:
                    if path.exists():  # GPU는 첫 행이 나올 때까지 결과 파일을 비워 둔다.
                        with open(path, "r+b") as file:
                            os.fsync(file.fileno())
                self._synced |= numbers
                state["files"] = [(n, self.file(n).stat().st_size) for n in sorted(numbers)]
                with open(self._fresh, "w", encoding="utf-8") as file:
                    json.dump(state, file)
                    file.flush()
                    os.fsync(file.fileno())
                os.replace(self._fresh, self._notes)
                self.state = state
            except OSError:
                # 남기지 못해도 결과를 만드는 데는 지장이 없다. 전에 남긴 것은 그대로다.
                self._fresh.unlink(missing_ok=True)
                return
            self._remove_files(kept=numbers, before=state["next_file"])
        self.spent += time.monotonic() - began

    def _remove_files(self, kept=(), before=None):
        """모아 둔 행의 파일 중 더 쓸 일이 없는 것을 지운다."""
        for path in self._rows.glob("*.arrow"):
            number = int(path.stem) if path.stem.isdigit() else None
            if number is None or number in kept or (before is not None and number >= before):
                continue
            # 윈도우에서는 비춰 읽고 있는 파일을 지울 수 없다. 끝날 때 다시 지운다.
            with suppress(OSError):
                path.unlink()
        with suppress(OSError):
            self._rows.rmdir()  # 남은 것이 있으면 지워지지 않는다.

    def _wait(self):
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def give_up(self):
        """이번에는 더 남기지 않는다. 디스크가 모자라서이므로 남긴 것도 지운다."""
        with self._lock:
            self._identity = self.state = None
            self._notes.unlink(missing_ok=True)
            self._remove_files()

    def size(self):
        """남긴 것의 바이트 수."""
        return _end(self.state) + sum(size for _, size in self.state["files"])

    def keep(self):
        """중단됐을 때 부른다. 온전한 부분만 남기고, 없으면 지운다. 남겼으면 True."""
        if not self._is_ours:
            return self.state is not None
        self._wait()
        if self.state is not None:
            try:
                os.truncate(self.partial, _end(self.state))
            except OSError:
                self.state = None
        if self.state is None:
            self.discard()
            return False
        self._remove_files(kept={number for number, _ in self.state["files"]})
        self._let_go()
        return True

    def clean_up(self):
        """이어 할 수 없는 것만 지운다. 결과의 앞부분이 없으면 나머지는 쓸모가 없다."""
        if not self.partial.exists():
            self._forget()

    def discard(self):
        if self._is_ours:
            self._wait()
            self.partial.unlink(missing_ok=True)
            self._forget()
            self._let_go()

    def _forget(self):
        """결과의 앞부분만 두고 나머지를 지운다."""
        self.state = None
        self._notes.unlink(missing_ok=True)
        self._fresh.unlink(missing_ok=True)
        self._remove_files()


def _with_way(identity, number):
    return identity if number == 1 else f"{identity} {number}"


def _end(state):
    """결과 파일에서 온전한 부분의 끝. 아직 저장한 행이 없으면 0이다."""
    return state["ends"][-1] if state["ends"] else 0


def _files_in(state):
    """남긴 것 어디에든 적힌 파일의 번호들."""
    if isinstance(state, dict):
        if "file" in state:
            return {state["file"]}
        state = state.values()
    elif not isinstance(state, list):
        return set()
    return set().union(*map(_files_in, state))


def identity(dataset, path):
    """읽는 파일과 할 일이 같으면 같은 글자. 하나라도 다르면 달라야 한다. 알 수 없으면 None."""
    try:
        ours = version("gpuprep")
    except PackageNotFoundError:
        ours = ""
    try:
        return digest((FORMAT, ours, path.suffix.lower(), dataset))
    except (TypeError, OSError, RecursionError):
        return None  # 이어 하지 못할 뿐, 할 일은 할 수 있다. 없는 파일은 읽을 때 알린다.


def files_of(reader):
    """읽는 파일이 그대로인지와, 같은 방법으로 읽는지."""
    paths = getattr(reader, "paths", None) or [reader.path]
    files = []
    for path in paths:
        found = os.stat(path)
        files.append((os.path.abspath(path), found.st_size, found.st_mtime_ns))
    kinds = [(field.name, str(field.type)) for field in reader.schema]
    # 글자로 읽은 객체를 되돌려 적을지와, 그 형식만의 설정. 자료형이 같아도 결과가 달라진다.
    more = [getattr(reader, name, None) for name in ("as_json", "settings")]
    return type(reader).__name__, files, kinds, more
