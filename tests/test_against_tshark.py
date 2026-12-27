"""Wireshark의 tshark와 모든 패킷, 모든 열을 비교한다.

실제 캡처 파일로도 확인하려면: CAPTURE=내파일.pcap pytest tests/test_against_tshark.py

견주지 않는 것이 둘 있다. 뒷부분이 잘린 패킷은 헤더도 일부만 남을 수 있는데, tshark는 읽힌 데까지
보여주고 우리는 헤더가 온전할 때만 TCP 열을 채운다. IPv6 확장 헤더가 있으면 tshark의 프로토콜 번호는
확장 헤더의 것이고 우리는 그 안쪽의 것이다.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from capture import random_traffic
from packet_rules import NAMES

import gpuprep as gpp

pytestmark = pytest.mark.skipif(not shutil.which("tshark"), reason="tshark가 없음")

FIELDS = {
    "timestamp": ["frame.time_epoch"],
    "length": ["frame.len"],
    "captured_length": ["frame.cap_len"],
    "src_ip": ["ip.src", "ipv6.src"],
    "dst_ip": ["ip.dst", "ipv6.dst"],
    "src_port": ["tcp.srcport", "udp.srcport"],
    "dst_port": ["tcp.dstport", "udp.dstport"],
    "payload": ["tcp.payload", "udp.payload"],
    "protocol": ["ip.proto", "ipv6.nxt"],
    "tcp_flags": ["tcp.flags"],
    "tcp_seq": ["tcp.seq_raw"],
    "tcp_ack": ["tcp.ack_raw"],
    "tcp_window": ["tcp.window_size_value"],
    "tcp_checksum": ["tcp.checksum"],
    "tcp_options": ["tcp.options"],
}
EXTENSION_HEADERS = {0, 43, 44, 51, 60, 135, 139, 140}


def read_with_tshark(path):
    fields = [field for names in FIELDS.values() for field in names]
    # 조각을 이어 붙이지 않아야 패킷 하나하나를 그대로 비교할 수 있다. occurrence=f는
    # 패킷 안에 패킷이 있을 때(ICMP 오류, 터널) 바깥 것만 고른다.
    command = ["tshark", "-n", "-r", str(path), "-T", "fields", "-E", "occurrence=f"]
    command += ["-o", "ip.defragment:FALSE", "-o", "ipv6.defragment:FALSE"]
    command += [part for field in fields for part in ("-e", field)]
    output = subprocess.run(command, capture_output=True, text=True, check=True).stdout

    for line in output.splitlines():
        values = iter(line.split("\t"))
        row = {
            column: next((value for value in [next(values) for _ in names] if value), "")
            for column, names in FIELDS.items()
        }
        if row["protocol"]:
            number = int(row["protocol"])
            row["protocol"] = NAMES.get(number, f"IP-{number}")
            if number in EXTENSION_HEADERS and ":" in row["src_ip"]:
                row["protocol"] = None
        for name in ("tcp_flags", "tcp_checksum"):  # 0x0018처럼 적혀 있다.
            if row[name]:
                row[name] = str(int(row[name], 16) & (0x1FF if name == "tcp_flags" else 0xFFFF))
        yield row


def read_with_gpuprep(path, output):
    gpp.read(path, chunk_size=100_000).write(output, progress=False)
    table = pq.read_table(output)
    times = table["timestamp"].cast("int64").to_pylist()
    for time, row in zip(times, table.drop(["timestamp"]).to_pylist(), strict=True):
        # tshark의 payload 필드는 TCP와 UDP에만 있다.
        if row["src_port"] is None:
            row["payload"] = None
        # tshark는 비어 있는 것도 없는 것도 빈칸으로 낸다.
        texts = {name: "" if row[name] is None else str(row[name]) for name in row}
        for name in ("payload", "tcp_options"):
            texts[name] = (row[name] or b"").hex()
        yield {
            "timestamp": "" if time is None else f"{time // 10**9}.{time % 10**9:09}",
            **texts,
        }


def test_same_as_tshark(tmp_path):
    if "CAPTURE" in os.environ:
        path = Path(os.environ["CAPTURE"])
    else:
        path = tmp_path / "random.pcap"
        path.write_bytes(random_traffic(20_000, seed=3))

    expected = read_with_tshark(path)
    actual = read_with_gpuprep(path, tmp_path / "out.parquet")
    for number, (theirs, ours) in enumerate(zip(expected, actual, strict=True), start=1):
        if theirs["protocol"] is None:
            theirs["protocol"] = ours["protocol"]
        if int(ours["captured_length"]) < int(ours["length"]):
            theirs |= {name: "" for name in ours if name.startswith("tcp_") and not ours[name]}
        assert ours == theirs, f"{number}번째 패킷"
