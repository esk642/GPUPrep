"""중단된 일을 이어서 끝낸 결과가 한 번에 끝낸 것과 같은지."""

import gzip
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from contextlib import ExitStack

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from capture import file_header, interface, packet_block, random_traffic, records_of, section
from conftest import has_gpu
from random_work import small_memory
from special_files import random_fastq, random_las, random_segy, random_warc, zipped
from test_images import packed, picture

import gpuprep as gpp
from gpuprep import col, run, steps, unfinished
from gpuprep.engine import CpuEngine
from gpuprep.unfinished import identity

ROWS = 3000


def orders(folder):
    random_numbers = np.random.default_rng(1)
    table = pa.table(
        {
            "id": range(ROWS),
            "city": pa.array(random_numbers.choice(["서울", "부산", "a,b", "", "x"], ROWS)),
            "price": pa.array(random_numbers.random(ROWS), mask=random_numbers.random(ROWS) < 0.1),
            "tags": [["t"] * (i % 4) for i in range(ROWS)],
        }
    )
    pq.write_table(table, folder / "orders.parquet", row_group_size=170)
    return table


def as_csv(folder, table, name="orders.csv"):
    rows = zip(*(table[n].to_pylist() for n in ("id", "city", "price")), strict=True)
    lines = [f'{i},"{city}",{"" if price is None else repr(price)}\n' for i, city, price in rows]
    (folder / name).write_text("id,city,price\n" + "".join(lines))


def as_jsonl(folder, table):
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in table.to_pylist())
    (folder / "orders.jsonl").write_text("".join(lines))


@pytest.fixture
def work(tmp_path):
    """이름마다 할 일을 만들어 준다. 부를 때마다 파일을 새로 연다."""
    table = orders(tmp_path)

    def make(name):
        def read(path, chunk_size=4000, **options):
            return gpp.read(tmp_path / path, chunk_size=chunk_size, **options)

        if name == "parquet":
            return read("orders.parquet").filter(col("price") > 0.3)
        if name == "explode":
            return read("orders.parquet").explode("tags").with_columns(n=col("id") * 2)
        if name == "join":
            return read("orders.parquet").join(gpp.read(cities), on="city", how="left")
        if name == "encode":
            return read("orders.parquet").encode("city")
        if name == "scale":
            price = col("price")
            return read("orders.parquet").with_columns(z=(price - price.mean()) / price.std())
        price = col("price")
        if name == "sort":
            return read("orders.parquet").sort("price", "city", descending="price")
        if name == "group":
            return read("orders.parquet").group_by("city", "id").agg(m=price.mean(), s=price.std())
        if name == "categories":
            return read("orders.parquet").categories("id")
        if name == "large total":
            # 청크마다는 64비트에 들어가지만 모두 더하면 넘친다.
            # 열 하나만 읽어서, 여러 번 끊을 만큼 나뉘려면 청크가 더 작아야 한다.
            data = read("orders.parquet", chunk_size=500)
            return data.agg(m=(col("id") + 2**52).mean(), n=gpp.count())
        if name == "previous":
            return read("orders.parquet").with_columns(
                before=price.previous("city"), last=price.latest("id")
            )
        if name == "unique":
            return read("orders.csv").drop_duplicates("city", "price")
        if name == "big join":
            other = read("orders.parquet").select("id", twice=col("id") * 2)
            return read("orders.csv").join(other, on="id")
        if name == "sort then group":
            return read("orders.csv").sort("price").group_by("city", "price").agg(n=gpp.count())
        if name == "group then sort":
            groups = read("orders.csv").group_by("id").agg(n=gpp.count(), p=price.sum())
            return groups.sort("p").with_columns(up=col("p") - col("p").previous("n"))
        if name == "csv":
            return read("orders.csv").select("city", "id", p=col("price") + 1)
        if name == "jsonl":
            return read("orders.jsonl", chunk_size=9000)
        if name == "several":
            return read("part*.csv", chunk_size=2500)
        if name == "pcap":
            return read("a.pcap", chunk_size=30_000)
        if name == "pcapng":
            return read("b.pcapng", chunk_size=30_000)
        if name == "las":
            return read("c.las").with_columns(up=col("z") * 2)
        if name == "segy":
            return read("d.sgy", headers={"line": 9})
        if name == "fastq":
            return read("e.fastq")
        if name in ("many.fastq.gz", "one.fastq.gz"):
            return read(name)
        if name == "warc.gz":
            return read("f.warc.gz")
        return read("photos/*.jpg", chunk_size=3000).select(
            "path", x=col("image").resize(16, 16, skip_broken=True)
        )

    cities = tmp_path / "cities.parquet"
    pq.write_table(pa.table({"city": ["서울", "x", "x"], "k": [1, 2, 3]}), cities)
    as_csv(tmp_path, table)
    as_jsonl(tmp_path, table)
    for i in range(5):
        as_csv(tmp_path, table.slice(i * 600, 600 if i != 2 else 0), f"part{i}.csv")
    (tmp_path / "a.pcap").write_bytes(file_header() + random_traffic(2000, seed=4)[24:])
    # 구역과 장치가 여럿이다. 이어 읽을 때 앞에서 본 장치들을 알아야 한다.
    packets = [packet for *_, packet in records_of(random_traffic(2000, seed=5))]
    blocks = [section(), interface(), interface(unit=9)]
    for i, packet in enumerate(packets):
        if i == 1000:
            blocks += [section(order=">"), interface(unit=3, order=">")]
        order = ">" if i >= 1000 else "<"
        blocks.append(packet_block(packet, i, device=i % 2 if i < 1000 else 0, order=order))
    (tmp_path / "b.pcapng").write_bytes(b"".join(blocks))
    (tmp_path / "c.las").write_bytes(random_las(1500, 1)[0])
    (tmp_path / "d.sgy").write_bytes(random_segy(300, 1)[0])
    fastq, warc = random_fastq(1000, 1)[0], random_warc(200, 1)[0]
    (tmp_path / "e.fastq").write_bytes(fastq)
    (tmp_path / "many.fastq.gz").write_bytes(zipped(fastq, random.Random(0), 3000))
    (tmp_path / "one.fastq.gz").write_bytes(gzip.compress(fastq))
    (tmp_path / "f.warc.gz").write_bytes(zipped(warc, random.Random(1), 3000))
    (tmp_path / "photos").mkdir()
    for i in range(60):
        content = packed(picture(40, 30, i)) if i % 9 else b"broken"
        (tmp_path / "photos" / f"{i}.jpg").write_bytes(content)
    return make


NAMES = [
    *("parquet", "explode", "join", "encode", "scale", "csv", "jsonl", "several", "pcap"),
    *("pcapng", "images", "las", "segy", "fastq", "many.fastq.gz", "one.fastq.gz", "warc.gz"),
]


# 행을 모아 두는 단계가 있는 일.
HOLDING = [
    *("sort", "group", "previous", "unique", "big join", "sort then group", "group then sort"),
    *("categories", "large total"),
]


@pytest.fixture
def stop(monkeypatch):
    """stop(n)을 부르면 다음 실행은 n번째 확인에서 중단된다. 0이면 끝까지 한다."""
    monkeypatch.setattr(unfinished, "SECONDS_APART", 0)
    usual = run.Interrupts.check
    left = 0

    def check(self):
        nonlocal left
        usual(self)
        left -= 1
        if left == 0:
            raise KeyboardInterrupt

    def set_left(n):
        nonlocal left
        left = n

    monkeypatch.setattr(run.Interrupts, "check", check)
    return set_left


def leftovers(folder):
    return [path.name for path in folder.glob("*.partial*")]


def finish_in_pieces(make, path, stop, devices, seed, checks=(5, 13)):
    """매번 다른 곳에서 끊으며 끝까지 한다. 끊긴 횟수를 돌려준다."""
    choose = random.Random(seed)
    before = 0
    for times in range(400):
        stop(choose.randrange(*checks))
        try:
            make().write(path, progress=False, device=choose.choice(devices))
            stop(0)
            return times
        except KeyboardInterrupt:
            assert not path.exists()
            # 첫 표식보다 먼저 끊겼으면 남긴 것이 없다.
            state = unfinished.Unfinished(path, identity(make(), path)).load() or {"rows": 0}
            assert state["rows"] >= before
            before = state["rows"]
    raise AssertionError("끝나지 않는다")


@pytest.mark.parametrize("kind", [".parquet", ".csv", ".jsonl"])
@pytest.mark.parametrize("name", NAMES)
def test_same_as_doing_it_at_once(work, tmp_path, stop, name, kind, device):
    if kind == ".csv" and name in ("parquet", "explode", "join", "encode", "scale", "jsonl"):
        make = lambda: work(name).select("id", "city")  # noqa: E731
    elif kind != ".parquet" and name in ("pcap", "pcapng", "images", "segy", "warc.gz"):
        pytest.skip("글자로 된 파일에 담을 수 없는 열이 있다")
    else:
        make = lambda: work(name)  # noqa: E731
    whole = tmp_path / f"whole{kind}"
    make().write(whole, progress=False, device="cpu", resume=False)
    # GPU일 때는 CPU와 번갈아 쓴다. 두 쪽이 쓴 부분이 한 파일에 섞인다.
    devices = ["cpu"] if device == "cpu" else ["gpu", "gpu", "cpu"]
    pieces = tmp_path / f"pieces{kind}"
    # 두 열뿐인 일은 GPU에서 몇 번 만에 끝난다. 더 일찍 끊어야 이어 하게 된다.
    checks = (3, 7) if device == "gpu" and kind == ".csv" else (5, 13)
    stopped = finish_in_pieces(make, pieces, stop, devices, len(name), checks)
    assert stopped >= 2
    if kind != ".parquet":
        assert pieces.read_bytes() == whole.read_bytes()
    else:
        assert pq.read_table(pieces).equals(pq.read_table(whole))
        # 이어 붙인 파일을 우리도 두 장치에서 다시 읽을 수 있어야 한다.
        gpp.read(pieces).write(tmp_path / "again.parquet", progress=False, device=device)
        assert pq.read_table(tmp_path / "again.parquet").equals(pq.read_table(whole))
    assert not leftovers(tmp_path)


def test_continuing_does_not_read_again(work, tmp_path, stop, monkeypatch, device):
    path = tmp_path / "out.parquet"
    stop(9)
    with pytest.raises(KeyboardInterrupt):
        work("csv").write(path, progress=False, device=device)
    state = json.loads((tmp_path / "out.parquet.partial.notes").read_text())
    assert (
        state["after"] > 0
        and state["ends"][-1] == (tmp_path / "out.parquet.partial").stat().st_size
    )
    read = []
    decode = gpp.engine.CpuEngine._decode
    monkeypatch.setattr(
        gpp.engine.CpuEngine,
        "_decode",
        lambda self, chunk: read.append(chunk.end) or decode(self, chunk),
    )
    stop(0)
    work("csv").write(path, progress=False, device="cpu")
    assert min(read) > state["after"]


def cut_off(work, path, stop, **options):
    stop(9)
    with pytest.raises(KeyboardInterrupt):
        work("csv").write(path, progress=False, device="cpu", **options)
    stop(0)


def test_anything_different_starts_over(work, tmp_path, stop):
    path = tmp_path / "out.csv"

    def result(dataset):
        dataset.write(path, progress=False, device="cpu", overwrite=True)
        content = path.read_bytes()
        dataset.write(tmp_path / "right.csv", progress=False, overwrite=True, resume=False)
        assert content == (tmp_path / "right.csv").read_bytes()
        assert not leftovers(tmp_path)
        path.unlink()

    # 할 일이 다르다.
    cut_off(work, path, stop)
    result(work("csv").filter(col("id") > 5))
    # 입력이 다르다. 크기는 같다.
    cut_off(work, path, stop)
    source = tmp_path / "orders.csv"
    source.write_text(source.read_text().replace("서울", "대구"))
    result(work("csv"))
    # 남긴 것이 망가졌다.
    for damage in (b"", b"{", b"[]", b'{"identity": 1}'):
        cut_off(work, path, stop)
        (tmp_path / "out.csv.partial.notes").write_bytes(damage)
        result(work("csv"))
    cut_off(work, path, stop)
    os.truncate(tmp_path / "out.csv.partial", 10)
    result(work("csv"))


def test_garbage_after_the_saved_part_is_ignored(work, tmp_path, stop):
    """갑자기 꺼지면 온전하다고 적은 곳 뒤에 쓰다 만 것이 남는다."""
    path = tmp_path / "out.csv"
    cut_off(work, path, stop)
    with open(tmp_path / "out.csv.partial", "ab") as file:
        file.write(b"half a li")
    work("csv").write(path, progress=False, device="cpu")
    work("csv").write(tmp_path / "right.csv", progress=False, device="cpu")
    assert path.read_bytes() == (tmp_path / "right.csv").read_bytes()


def test_nothing_is_kept(work, tmp_path, stop):
    path = tmp_path / "out.parquet"
    for name in ("csv", "sort"):
        stop(1)
        with pytest.raises(KeyboardInterrupt):
            work(name).write(path, progress=False, device="cpu", resume=False)
        assert not leftovers(tmp_path)


def rows_kept(folder):
    return sorted(path.name for path in folder.glob("*.partial.rows/*"))


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("name", HOLDING)
def test_holding_steps(work, tmp_path, stop, name, small, device):
    """행을 모아 두는 단계. 모으는 중에도, 디스크에 나눠 두는 중에도, 내보내는 중에도 끊는다."""
    whole, path = tmp_path / "whole.parquet", tmp_path / "out.parquet"
    work(name).write(whole, progress=False, device="cpu", resume=False)
    devices = ["cpu"] if device == "cpu" else ["gpu", "gpu", "cpu"]
    with ExitStack() as context:
        if small:
            small_memory(context, random.Random(1))
        stopped = finish_in_pieces(lambda: work(name), path, stop, devices, len(name), (3, 7))
    assert stopped >= 2
    assert pq.read_table(path).equals(pq.read_table(whole))
    assert not leftovers(tmp_path)


def test_sorted_rows_are_not_read_again(work, tmp_path, stop, monkeypatch):
    """다 읽고 내보내던 중에 끊겼으면 입력을 다시 처리하지 않는다."""
    path = tmp_path / "out.csv"
    monkeypatch.setattr(steps.Sort, "PART_BYTES", 10_000)
    data = work("sort").select("id", "city")
    rows = 0
    for count in range(1, 400):
        stop(count)
        with pytest.raises(KeyboardInterrupt):
            data.write(path, progress=False, device="cpu")
        found = unfinished.Unfinished(path, identity(data, path)).load()
        if found and (rows := found["rows"]):
            break
    assert rows_kept(tmp_path)
    monkeypatch.setattr(CpuEngine, "decoded", None)
    stop(0)
    data.write(path, progress=False, device="cpu")
    monkeypatch.undo()
    data.write(tmp_path / "right.csv", progress=False, device="cpu")
    assert 0 < rows < ROWS
    assert path.read_bytes() == (tmp_path / "right.csv").read_bytes()


def test_only_needed_files_are_kept(work, tmp_path, stop, monkeypatch):
    """남기는 것이 바뀔 때마다 예전 것을 지운다. 묶기는 남길 때마다 통째로 다시 적는다."""
    most = 0
    usual = unfinished.Unfinished._put

    def put(self, state):
        nonlocal most
        usual(self, state)
        most = max(most, len(rows_kept(tmp_path)))

    monkeypatch.setattr(unfinished.Unfinished, "_put", put)
    stop(0)
    work("group").write(tmp_path / "out.parquet", progress=False, device="cpu")
    # 적는 동안 처리하는 쪽이 몇 개 앞서갈 수 있다.
    assert 1 <= most <= 6
    assert not leftovers(tmp_path)


def test_no_room_to_keep_rows(work, tmp_path, stop, monkeypatch):
    """모아 둔 행을 남기지 못하면 이어 하기만 그만두고 일은 끝까지 한다."""
    usual = unfinished.write_tables
    calls = []

    def fail(file, schema, tables):
        calls.append(1)
        if len(calls) == 5:
            raise OSError(28, "No space left on device")
        return usual(file, schema, tables)

    monkeypatch.setattr(unfinished, "write_tables", fail)
    path = tmp_path / "out.parquet"
    stop(0)
    work("sort").write(path, progress=False, device="cpu")
    assert len(calls) == 5
    assert not leftovers(tmp_path)
    work("sort").write(tmp_path / "right.parquet", progress=False, device="cpu", resume=False)
    assert pq.read_table(path).equals(pq.read_table(tmp_path / "right.parquet"))


def test_a_missing_rows_file_starts_over(work, tmp_path, stop):
    path = tmp_path / "out.csv"
    data = work("sort").select("id", "city")
    stop(5)
    with pytest.raises(KeyboardInterrupt):
        data.write(path, progress=False, device="cpu")
    next(tmp_path.glob("*.partial.rows/*")).unlink()
    stop(0)
    data.write(path, progress=False, device="cpu")
    assert path.read_text().count("\n") == ROWS + 1
    assert not leftovers(tmp_path)


def test_a_join_that_does_not_fit_in_ram(work, tmp_path, stop, monkeypatch):
    """양쪽을 디스크에 나눠 두기 시작하면 이어 할 수 없지만, 결과는 맞아야 한다."""
    monkeypatch.setattr("gpuprep.ram.cost", lambda table: 1 << 60)
    whole, path = tmp_path / "whole.parquet", tmp_path / "out.parquet"
    stop(0)
    work("join").write(path, progress=False, device="cpu")
    monkeypatch.undo()
    work("join").write(whole, progress=False, device="cpu")
    assert pq.read_table(path).equals(pq.read_table(whole))


def test_an_error_keeps_what_is_done(work, tmp_path, stop):
    """디스크가 가득 찬 것처럼 고치고 다시 할 수 있는 오류에서도 남긴다."""
    path = tmp_path / "out.csv"
    write = gpp.formats.find_writer(path).write
    calls = []

    def fail(self, batch):
        calls.append(1)
        if len(calls) == 6:
            raise OSError(28, "No space left on device")
        return write(self, batch)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gpp.formats.find_writer(path), "write", fail)
        with pytest.raises(gpp.GPUPrepError, match="다시 실행하면 이어서"):
            work("csv").write(path, progress=False, device="cpu")
    assert leftovers(tmp_path)
    work("csv").write(path, progress=False, device="cpu")
    work("csv").write(tmp_path / "right.csv", progress=False, device="cpu")
    assert path.read_bytes() == (tmp_path / "right.csv").read_bytes()


def test_messages(work, tmp_path, stop, capsys):
    path = tmp_path / "out.csv"
    stop(9)
    with pytest.raises(KeyboardInterrupt):
        work("csv").write(path, device="cpu")
    shown = capsys.readouterr().err
    percent = re.search(r"out\.csv: stopped, (\d+)% kept in out\.csv\.partial", shown)[1]
    stop(0)
    work("csv").write(path, device="cpu")
    shown = capsys.readouterr().err
    assert f"Resuming from {percent}%" in shown and 0 < int(percent) < 100
    assert "out.csv: 3,000 rows saved" in shown


def test_ctrl_c_while_the_gpu_is_writing(work, tmp_path, monkeypatch):
    """libcudf가 압축 중에 되부르는 순간에 신호가 들어와도 멈추라는 예외가 그대로 나온다."""
    if not has_gpu():
        pytest.skip("쓸 수 있는 NVIDIA GPU가 없음")
    from gpuprep.conveyor import WriteBehind

    write = WriteBehind.write

    def interrupted(self, data):
        signal.raise_signal(signal.SIGINT)
        return write(self, data)

    monkeypatch.setattr(WriteBehind, "write", interrupted)
    with pytest.raises(KeyboardInterrupt):
        work("parquet").write(tmp_path / "out.parquet", progress=False, device="gpu")
    assert not leftovers(tmp_path)


def test_identity(work, tmp_path):
    """같은 코드는 언제나 같고, 하나만 달라도 다르다. 실행할 때마다 달라지는 것이 섞이면 안 된다."""
    path = tmp_path / "x.parquet"
    data = work("parquet")
    text = col("city")
    for name in NAMES:
        assert identity(work(name), path) == identity(work(name), path)
    different = [
        data,
        data.filter(col("id") > 1),
        data.filter(col("id") > 1.0),
        data.filter(col("id") >= 1),
        data.select("id"),
        data.select(id=col("city")),
        data.with_columns(x=text.replace("a", "b")),
        data.with_columns(x=text.replace("a", "c")),
        data.with_columns(x=text.replace("a.", "b", regex=True)),
        data.with_columns(x=text.replace("a.", "b")),
        data.with_columns(x=text.contains("[abc]", regex=True)),
        data.with_columns(x=text.to_datetime()),
        data.with_columns(x=text.to_datetime("%Y")),
        data.with_columns(x=gpp.when(col("id") > 1, "a", "b")),
        data.with_columns(x=gpp.when(col("id") > 1, "a")),
        data.encode("city"),
        data.join(data.select("city", k=col("id")), on="city"),
        data.join(data.select("city", k=col("id")), on="city", how="left"),
        data.join(data.select("city", k=col("price")), on="city"),
        data.explode("tags"),
        data.sort("id"),
        data.sort("id", descending=True),
    ]
    found = [identity(each, path) for each in different]
    assert len(set(found)) == len(found)
    code = (
        "import gpuprep as gpp; from gpuprep import col; from gpuprep.unfinished import *; "
        "from pathlib import Path; "
        f"print(identity(gpp.read({str(tmp_path / 'orders.parquet')!r}, chunk_size=4000)"
        ".filter(col('price') > 0.3).with_columns(x=col('city').contains('[abc]', regex=True)), "
        "Path('x.parquet')))"
    )
    again = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert again.stdout.strip() == found[10]


@pytest.mark.parametrize("sort", [False, True])
def test_killed_without_warning(tmp_path, device, sort):
    """정리할 틈도 없이 꺼져도 이어서 한다."""
    pq.write_table(
        pa.table({"a": range(150_000), "s": [f"글 {i}" for i in range(150_000)]}),
        tmp_path / "in.parquet",
        row_group_size=2000,
    )
    then = '.sort("a", descending=True)' if sort else ""
    code = f"""
import gpuprep as gpp, time
from gpuprep import col, run, steps, unfinished
unfinished.SECONDS_APART = 0.02
usual = run.Interrupts.check
run.Interrupts.check = lambda self: (time.sleep(0.004), usual(self))
gpp.read("in.parquet", chunk_size=20_000).with_columns(b=col("a") * 3){then}.write(
    "out.parquet", device={device!r}, progress=False)
"""
    choose = random.Random(sort)
    output = tmp_path / "out.parquet"

    def notes():
        try:
            return (tmp_path / "out.parquet.partial.notes").read_bytes()
        except FileNotFoundError:
            return b""

    kills = 0
    while not output.exists():
        before = notes()
        process = subprocess.Popen([sys.executable, "-c", code], cwd=tmp_path)
        while process.poll() is None and kills < 3:
            # 적어도 한 번은 더 남긴 뒤에, 아무 때나 끈다.
            if notes() not in (b"", before):
                time.sleep(choose.random() * 0.15)
                process.send_signal(signal.SIGKILL)
                kills += 1
                break
            time.sleep(0.002)
        assert process.wait(60) in (0, -signal.SIGKILL)
    assert kills
    result = pq.read_table(output)
    if sort:
        result = result.take(np.arange(result.num_rows)[::-1])
    assert result["a"].to_pylist() == list(range(150_000))
    assert result["b"].to_pylist() == list(range(0, 450_000, 3))
    assert result["s"][123_456].as_py() == "글 123456"
    # 다 만들고 정리하기 직전에 꺼졌으면 남은 것이 있고, 다시 실행할 때 지운다.
    again = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True)
    assert "이미 있습니다" in again.stderr.decode()
    assert not leftovers(tmp_path)


def test_killed_right_before_cleaning_up(tmp_path, monkeypatch):
    path = tmp_path / "out.parquet"
    pq.write_table(pa.table({"a": range(20_000)}), tmp_path / "in.parquet", row_group_size=500)
    data = gpp.read(tmp_path / "in.parquet", chunk_size=1000).sort("a", descending=True)
    with monkeypatch.context() as patch:
        patch.setattr(unfinished, "SECONDS_APART", 0)
        patch.setattr(unfinished.Unfinished, "_forget", lambda self: None)
        data.write(path, device="cpu", progress=False)
    (tmp_path / "out.parquet.partial.notes.new").write_text("쓰다 만 것")
    (tmp_path / "out.parquet.partial.rows").mkdir(exist_ok=True)
    (tmp_path / "out.parquet.partial.rows" / "7.arrow").write_bytes(b"")
    assert len(leftovers(tmp_path)) == 3
    # 이어 할 수 있는 것은 지우지 않는다.
    partial = tmp_path / "out.parquet.partial"
    partial.write_bytes(b"")
    with pytest.raises(gpp.GPUPrepError, match="이미 있습니다"):
        data.write(path, progress=False)
    assert len(leftovers(tmp_path)) == 4
    partial.unlink()
    with pytest.raises(gpp.GPUPrepError, match="이미 있습니다"):
        data.write(path, progress=False)
    assert not leftovers(tmp_path)
    assert pq.read_table(path)["a"].to_pylist() == list(range(20_000))[::-1]


def test_parts_written_by_both_devices_can_be_joined(tmp_path):
    """장치를 바꿔 이어 하면 두 쪽이 쓴 목차를 합친다. 모든 자료형에서 모양이 같아야 한다."""
    if not has_gpu():
        pytest.skip("쓸 수 있는 NVIDIA GPU가 없음")
    from test_guide import COLUMNS

    from gpuprep.formats.parquet import footer

    pq.write_table(pa.table(COLUMNS).drop_columns(["decimal"]), tmp_path / "in.parquet")
    shapes = []
    for device in ("cpu", "gpu"):
        path = tmp_path / f"{device}.parquet"
        gpp.read(tmp_path / "in.parquet").write(path, device=device, progress=False)
        with open(path, "rb") as file:
            shapes.append(footer.shape(footer.read(file, path.stat().st_size)))
    assert shapes[0] == shapes[1]


def test_sort_can_checkpoint_when_head_stops_inside_first_chunk(tmp_path, monkeypatch):
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"x": range(1000, 0, -1)}), path, row_group_size=1000)
    monkeypatch.setattr(unfinished, "SECONDS_APART", 0)
    saved = []
    save = unfinished.Unfinished.save

    def record(self, mark, *args):
        saved.append((mark.after, dict(mark.states)))
        return save(self, mark, *args)

    monkeypatch.setattr(unfinished.Unfinished, "save", record)
    result = tmp_path / "result.parquet"
    gpp.read(path, chunk_size=1_000_000).head(250).sort("x").write(
        result, device="cpu", progress=False
    )
    assert pq.read_table(result).column("x").to_pylist() == list(range(751, 1001))
    assert saved
    assert any(any("before" in state for state in states.values()) for _, states in saved)
