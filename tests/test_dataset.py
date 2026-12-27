import errno
import math
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from capture import ethernet, file_header, ipv4, random_traffic, record, tcp, udp

import gpuprep as gpp


@pytest.fixture
def traffic(pcap):
    return pcap(random_traffic(2000))


def test_filter_select(pcap, rows):
    web = record(ethernet(ipv4(tcp(b"hello"), 6)))
    dns = record(ethernet(ipv4(udp(b"query"), 17)))
    data = pcap(file_header() + web + dns)

    result = data.filter(gpp.col("protocol") == "TCP").select(
        "src_port", score=gpp.col("length") / 100
    )
    assert result.columns == ["src_port", "score"]
    assert rows(result) == [{"src_port": 1234, "score": 0.59}]


def test_with_columns_keeps_other_columns(pcap, rows):
    data = pcap(file_header() + record(ethernet(ipv4(udp(b"x"), 17))))
    result = data.with_columns(length=gpp.col("length") * 2, big=gpp.col("length") > 1000)

    assert result.columns == [*data.columns, "big"]
    (row,) = rows(result)
    assert (row["length"], row["big"], row["payload"]) == (86, False, b"x")


def test_replaced_columns_stay_in_place(tmp_path, rows):
    """덮어쓸 열은 파일에서 읽지 않는다. 그래도 순서는 그대로여야 한다."""
    path = tmp_path / "in.parquet"
    pq.write_table(pa.table({"a": [1, 2], "b": [3, 4], "c": ["x", "y"]}), path)
    data = gpp.read(path).with_columns(a=gpp.col("b") * 2)
    expected = [{"a": 6, "b": 3, "c": "x"}, {"a": 8, "b": 4, "c": "y"}]
    assert [list(row.items()) for row in rows(data)] == [list(row.items()) for row in expected]
    assert rows(data.sort("a", descending=True)) == expected[::-1]
    joined = rows(gpp.read(path).select("c").join(data, on="c"))
    assert [list(row) for row in joined] == [["c", "a", "b"]] * 2


def test_steps_do_not_change_the_original(traffic, rows):
    traffic.filter(gpp.col("protocol") == "TCP")
    assert len(rows(traffic)) == 2000


def test_conditions(traffic, rows):
    packets = rows(traffic)
    port, protocol = gpp.col("dst_port"), gpp.col("protocol")

    result = rows(traffic.filter((port > 40002) & (protocol == "UDP") | protocol.is_null()))
    assert result == [
        row
        for row in packets
        if row["protocol"] is None
        or (row["protocol"] == "UDP" and row["dst_port"] and row["dst_port"] > 40002)
    ]
    assert rows(traffic.filter(~protocol.is_null())) == [r for r in packets if r["protocol"]]


def test_small_integers_do_not_wrap_around(pcap, rows):
    data = pcap(file_header() + record(ethernet(ipv4(tcp(src=80, dst=50000), 6))))
    assert rows(data.select(d=gpp.col("src_port") - gpp.col("dst_port"))) == [{"d": -49920}]


def test_sums_of_large_integers(tmp_path, rows):
    big = 2**62
    path = tmp_path / "numbers.parquet"
    table = pa.table(
        {
            "k": [1, 1, 1, 2, 3, 2],
            "v": [big, big, -big, 5, None, 1],
            "u": pa.array([2**63, 1, 2, 2**63, None, 2**63 - 1], pa.uint64()),
            "row number": [1] * 6,
        }
    )
    pq.write_table(table, path)
    for chunk_size in (1, 20, None):
        groups = gpp.read(path, chunk_size=chunk_size).group_by("k")
        v, u = gpp.col("v"), gpp.col("u")
        assert rows(groups.agg(s=v.sum(), m=v.mean(), u=u.sum(), n=u.mean())) == [
            {"k": 1, "s": big, "m": big / 3, "u": 2**63 + 3, "n": float(2**63 + 3) / 3},
            {"k": 2, "s": 6, "m": 3.0, "u": 2**64 - 1, "n": float(2**64 - 1) / 2},
            {"k": 3, "s": None, "m": None, "u": None, "n": None},
        ]
        with pytest.raises(gpp.ExpressionError, match=r"너무 커서.*\* 1\.0\)\.sum\(\)"):
            rows(groups.agg(s=(v * 1).max(), t=gpp.when(v > 5, v, big).sum()))


def test_negative(tmp_path, rows):
    path = tmp_path / "numbers.parquet"
    pq.write_table(pa.table({"a": [3, -2, None], "b": [0.0, 1.5, None]}), path)
    result = rows(gpp.read(path).select(a=-gpp.col("a"), b=-gpp.col("b")))
    assert result == [{"a": -3, "b": 0.0}, {"a": 2, "b": -1.5}, {"a": None, "b": None}]
    assert math.copysign(1, result[0]["b"]) == -1


def test_compare_with_datetime(traffic, rows):
    start = datetime(2023, 11, 14, 22, 13, 30, tzinfo=timezone.utc)
    result = rows(traffic.filter(gpp.col("timestamp") >= start).select("timestamp"))
    assert len(result) == 1000


def test_group_by_matches_plain_python(traffic, rows):
    groups = defaultdict(list)
    for row in rows(traffic):
        groups[row["src_ip"], row["protocol"]].append(row)

    result = rows(
        traffic.group_by("src_ip", "protocol").agg(
            packets=gpp.count(),
            total=gpp.col("length").sum(),
            mean=gpp.col("length").mean(),
            smallest=gpp.col("length").min(),
            mean_port=gpp.col("dst_port").mean(),
            duration=gpp.col("timestamp").max() - gpp.col("timestamp").min(),
        )
    )

    assert len(result) == len(groups)
    for row in result:
        members = groups[row["src_ip"], row["protocol"]]
        lengths = [member["length"] for member in members]
        ports = [member["dst_port"] for member in members if member["dst_port"] is not None]
        times = [member["timestamp"] for member in members]
        assert row["packets"] == len(members)
        assert row["total"] == sum(lengths)
        assert row["mean"] == sum(lengths) / len(lengths)
        assert row["smallest"] == min(lengths)
        assert row["mean_port"] == (sum(ports) / len(ports) if ports else None)
        assert row["duration"] == pytest.approx((max(times) - min(times)).total_seconds())


def test_steps_after_group_by(traffic, rows):
    counted = traffic.group_by("src_ip").agg(n=gpp.count())
    busy = counted.filter(gpp.col("n") > 60).select("src_ip")
    assert rows(busy) == [{"src_ip": r["src_ip"]} for r in rows(counted) if r["n"] > 60]


@pytest.mark.parametrize("chunk_size", [1, 17, 1000, 65536])
@pytest.mark.parametrize("merge_at", [1, 1_000_000])
def test_chunk_size_does_not_change_the_result(pcap, rows, monkeypatch, chunk_size, merge_at):
    monkeypatch.setattr("gpuprep.steps.GroupBy.MIN_ROWS_TO_MERGE", merge_at)
    content = random_traffic(300)

    def results(data):
        flows = data.group_by("src_ip", "dst_ip", "protocol").agg(
            packets=gpp.count(),
            mean=gpp.col("length").mean(),
            duration=gpp.col("timestamp").max() - gpp.col("timestamp").min(),
        )
        return rows(data), rows(flows)

    assert results(pcap(content, chunk_size=chunk_size)) == results(pcap(content))


def test_csv(traffic, tmp_path):
    traffic.select("timestamp", "src_ip", "length").write(tmp_path / "out.csv", progress=False)
    lines = (tmp_path / "out.csv").read_text().splitlines()
    assert lines[0] == '"timestamp","src_ip","length"'
    assert len(lines) == 2001


def test_mistakes_are_caught_before_reading(traffic):
    length = gpp.col("length")
    with pytest.raises(gpp.UnknownColumnError, match="'protocol'을"):
        traffic.filter(gpp.col("protocal") == "TCP")
    with pytest.raises(gpp.UnknownColumnError, match="'src_ip'을"):
        traffic.group_by("src_ipp").agg(n=gpp.count())
    with pytest.raises(gpp.ExpressionError, match="protocol=string"):
        traffic.select(x=gpp.col("protocol") / 2)
    with pytest.raises(gpp.ExpressionError, match="참/거짓"):
        traffic.filter(length + 1)
    with pytest.raises(gpp.ExpressionError, match="&, |, ~"):
        traffic.filter(length > 1 and length < 5)
    with pytest.raises(gpp.ExpressionError, match="is_null"):
        traffic.filter(length == None)  # noqa: E711
    with pytest.raises(gpp.ExpressionError, match="시간대"):
        traffic.filter(gpp.col("timestamp") > datetime(2024, 1, 1))
    with pytest.raises(gpp.ExpressionError, match="집계가 없습니다"):
        traffic.group_by("src_ip").agg(x=length)
    with pytest.raises(gpp.ExpressionError, match="다시 집계"):
        length.mean().max()


def test_output_problems(traffic, tmp_path):
    existing = tmp_path / "old.parquet"
    existing.write_text("소중한 결과")
    with pytest.raises(gpp.GPUPrepError, match="overwrite=True"):
        traffic.write(existing)
    assert existing.read_text() == "소중한 결과"

    with pytest.raises(gpp.FileFormatError, match=".parquet, .csv"):
        traffic.write(tmp_path / "out.xlsx")
    with pytest.raises(gpp.FileFormatError, match="payload"):
        traffic.write(tmp_path / "out.csv")
    with pytest.raises(gpp.GPUPrepError, match="폴더"):
        traffic.write(tmp_path / "nowhere" / "out.parquet")


def test_progress_reaches_the_end(traffic, tmp_path, capsys):
    traffic.write(tmp_path / "out.parquet")
    assert capsys.readouterr().err.startswith("out.parquet: 2,000 rows saved (")

    tcp = traffic.filter(gpp.col("protocol") == "TCP")
    tcp.write(tmp_path / "tcp.parquet")
    saved = pq.read_metadata(tmp_path / "tcp.parquet").num_rows
    assert f"{saved:,} rows saved, {2000 - saved:,} filtered out" in capsys.readouterr().err

    # 묶인 행은 버린 것이 아니므로 제외됐다고 하지 않는다.
    tcp.group_by("src_ip").agg(n=gpp.count()).write(tmp_path / "groups.parquet")
    assert "filtered out" not in capsys.readouterr().err


FULL_DISK = """
import os, resource, signal, sys
import gpuprep as gpp
source, target, device = sys.argv[1:]
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (1_000_000, resource.RLIM_INFINITY))
gpp.read(source).write(target, device=device, progress=False)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="파일 크기 제한을 흉내 낼 수 없음")
@pytest.mark.parametrize("name", ["out.parquet", "out.csv", "out.jsonl"])
def test_no_space_is_explained(tmp_path, device, name):
    source = tmp_path / "in.parquet"
    pq.write_table(pa.table({"x": np.random.default_rng(0).random(200_000)}), source)
    folder = tmp_path / "results"
    folder.mkdir()
    done = subprocess.run(
        [sys.executable, "-c", FULL_DISK, source, folder / name, device],
        capture_output=True,
        text=True,
    )
    last = done.stderr.strip().splitlines()[-1]
    assert last.startswith("gpuprep.errors.GPUPrepError") and "1MB를 넘자" in last
    assert not list(folder.iterdir())


@pytest.mark.parametrize("name", ["out.parquet", "out.csv", "out.jsonl"])
def test_full_disk_is_explained(traffic, tmp_path, monkeypatch, name):
    def full(*_):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("gpuprep.run.os.replace", full)
    with pytest.raises(gpp.GPUPrepError, match="디스크가 가득"):
        traffic.select("length").write(tmp_path / name, progress=False)
    assert not list(tmp_path.glob("out*"))
