"""앞 행을 보는 식과 바이트를 읽는 식. device가 붙은 테스트는 CPU와 GPU에서 한 번씩 돈다."""

import pytest
from capture import ethernet, file_header, ipv4, random_traffic, record, tcp, udp

import gpuprep as gpp
from gpuprep import col, when

FLOW = ("src_ip", "dst_ip", "protocol")


def expected_history(packets, value):
    """행을 하나씩 돌며 구한 정답: (바로 앞 값, 자신까지의 최근 값)."""
    before, recent, answer = {}, {}, []
    for packet in packets:
        key = tuple(packet[name] for name in FLOW)
        now = value(packet)
        previous = before.get(key)
        before[key] = now
        if now is not None:
            recent[key] = now
        answer.append((previous, recent.get(key)))
    return answer


@pytest.mark.parametrize("chunk_size", [300, 5000, 64 << 20])
def test_previous_and_latest_across_chunks(pcap, rows, chunk_size):
    data = pcap(random_traffic(800, seed=3), chunk_size=chunk_size)
    packets = rows(data)
    port = when(col("src_port") > 40002, col("dst_port"))
    result = rows(
        data.with_columns(
            before=port.previous(*FLOW),
            recent=port.latest(*FLOW),
            text=col("src_ip").previous("protocol"),
        )
    )
    answer = expected_history(
        packets, lambda p: p["dst_port"] if (p["src_port"] or 0) > 40002 else None
    )
    assert [(row["before"], row["recent"]) for row in result] == answer
    assert any(before is not None for before, _ in answer)
    # 중간 계산에 쓴 열은 결과에 나오지 않는다.
    assert list(result[0]) == [*packets[0], "before", "recent", "text"]


def test_time_since_previous_packet(pcap, rows):
    packets = [
        record(ethernet(ipv4(udp(), 17, src=src)), fraction=fraction)
        for src, fraction in [("1.1.1.1", 0), ("2.2.2.2", 5), ("1.1.1.1", 250_000)]
    ]
    data = pcap(file_header() + b"".join(packets), chunk_size=80)
    gap = col("timestamp") - col("timestamp").previous("src_ip")
    assert [row["gap"] for row in rows(data.select(gap=gap))] == [None, None, 0.25]
    assert len(rows(data.filter(gap > 0.1))) == 1
    grouped = data.group_by("src_ip").agg(longest=gap.max(), gaps=gap.sum())
    assert rows(grouped) == [
        {"src_ip": "1.1.1.1", "longest": 0.25, "gaps": 0.25},
        {"src_ip": "2.2.2.2", "longest": None, "gaps": None},
    ]


def test_reading_numbers_from_bytes(pcap, rows):
    payloads = [b"\x01\x02\x03\xff\xff\xff\xff\xff\xff\xff", b"\x01\x02", b""]
    packets = [record(ethernet(ipv4(udp(payload), 17))) for payload in payloads]
    packets.append(record(ethernet(bytes(40), 0x0806)))
    payload = col("payload")
    data = pcap(file_header() + b"".join(packets)).select(
        size=payload.size(),
        big=payload.uint(0, 2),
        little=payload.uint(0, 2, order="little"),
        far=payload.uint(3, 7),
    )
    assert [tuple(row.values()) for row in rows(data)] == [
        (10, 0x0102, 0x0201, 2**56 - 1),
        (2, 0x0102, 0x0201, None),
        (0, None, None, None),
        (None, None, None, None),
    ]


def test_bits_and_when(pcap, rows):
    packets = [ipv4(tcp(flags=flags), 6) for flags in (0x02, 0x12, 0x10)] + [ipv4(udp(), 17)]
    data = pcap(file_header() + b"".join(record(ethernet(packet)) for packet in packets))
    syn = (col("tcp_flags") & 0x02) != 0
    result = data.select(
        syn=syn,
        port=when(syn, col("dst_port")),
        # UDP는 조건이 빈 값이라 참이 아니다.
        kind=when(syn, "start", when(col("protocol") == "TCP", "other", "none")),
        mixed=when(syn, col("dst_port"), 0.5),
        both=col("tcp_flags") | 1,
    )
    assert [tuple(row.values()) for row in rows(result)] == [
        (True, 80, "start", 80.0, 0x03),
        (True, 80, "start", 80.0, 0x13),
        (False, None, "other", 0.5, 0x11),
        (None, None, "none", 0.5, None),
    ]


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda: col("length").previous(), "열 이름"),
        (lambda: col("a").previous("k").latest("k"), "with_columns"),
        (lambda: col("a").sum().previous("k"), "집계한 값"),
        (lambda: col("payload").uint(-1), "0부터"),
        (lambda: col("payload").uint(0, 8), "1부터 7까지"),
        (lambda: col("payload").uint(0, 2, order="middle"), "little"),
    ],
)
def test_wrong_expressions_are_explained(make, message):
    with pytest.raises(gpp.ExpressionError, match=message):
        make()


def test_wrong_columns_fail_before_reading(pcap):
    data = pcap(random_traffic(3))
    with pytest.raises(gpp.UnknownColumnError):
        data.with_columns(x=col("length").previous("nowhere"))
    with pytest.raises(gpp.ExpressionError, match="바이트가 아닙니다"):
        data.select(x=col("length").size())
    with pytest.raises(gpp.ExpressionError, match="한 열에"):
        data.select(x=when(col("length") > 1, col("src_ip"), 1))
