"""README가 소개하는 examples/가 지금도 돌아가고, 답이 파이썬으로 단순하게 구한 것과 같은지."""

import csv
import random
import sys
from math import fsum
from pathlib import Path

import pytest
from capture import ethernet, file_header, ipv4, record, tcp, udp

import gpuprep as gpp

sys.path.append(str(Path(__file__).parent.parent / "examples"))
import orders
import packet_features

SYN, ACK = 0x02, 0x10


def connections(rng, packets=1500):
    """연결 시작, 다시 보낸 SYN, 같은 주소의 새 연결, 시작을 못 본 연결이 섞인 트래픽."""
    hosts, ports = ["10.0.0.1", "10.0.0.2", "9.0.0.1"], [80, 1234, 5000]
    starts = [rng.getrandbits(32) for _ in range(6)]  # 적어서 같은 SYN이 다시 나온다.
    seen = []
    for number in range(packets):
        (src, dst), sport, dport = rng.sample(hosts, 2), rng.choice(ports), rng.choice(ports)
        row = {"src": (src, sport), "dst": (dst, dport), "microseconds": number * 7}
        if rng.random() < 0.3:
            row |= {"protocol": "UDP", "packet": ipv4(udp(b"x", sport, dport), 17, src, dst)}
        else:
            flags = rng.choice([SYN, SYN | ACK, ACK, ACK, ACK, 0])
            seq = (rng.choice(starts) + rng.choice([0, 0, 1, 500]) * (not flags & SYN)) % 2**32
            ack = (rng.choice(starts) + 1) % 2**32
            segment = tcp(b"data", sport, dport, seq=seq, ack=ack, flags=flags)
            row |= {"protocol": "TCP", "flags": flags, "seq": seq, "ack": ack}
            row["packet"] = ipv4(segment, 6, src, dst)
        seen.append(row)
    return seen


def expected_features(seen):
    first, last_syn, last_time = {}, {}, {}
    for row in seen:
        mine, other = row["src"], row["dst"]
        flow = row["protocol"], *sorted([mine, other])
        answer = dict.fromkeys(["tcp_seq", "tcp_ack", "udp_time_delta"])
        if row["protocol"] == "UDP":
            if flow in last_time:
                seconds = (row["microseconds"] - last_time[flow]) / 1_000_000
                answer["udp_time_delta"] = pytest.approx(seconds)
            last_time[flow] = row["microseconds"]
            yield answer
            continue
        if row["flags"] & SYN:
            if row["flags"] & ACK:
                first[flow, other] = (row["ack"] - 1) % 2**32
            elif last_syn.get((flow, mine)) != row["seq"]:
                first.pop((flow, other), None)  # 새 연결이라 상대의 예전 순번은 쓸 수 없다.
            first[flow, mine] = last_syn[flow, mine] = row["seq"]
        if (flow, mine) in first:
            answer["tcp_seq"] = (row["seq"] - first[flow, mine]) % 2**32
        if row["flags"] & ACK and (flow, other) in first:
            answer["tcp_ack"] = (row["ack"] - first[flow, other]) % 2**32
        yield answer


@pytest.mark.parametrize("chunk_size", [3000, None])
def test_packet_features(tmp_path, rows, chunk_size):
    seen = connections(random.Random(0))
    path = tmp_path / "network.pcap"
    packets = [record(ethernet(row["packet"]), fraction=row["microseconds"]) for row in seen]
    path.write_bytes(file_header() + b"".join(packets))
    found = rows(packet_features.packet_features(path, chunk_size=chunk_size))
    answers = list(expected_features(seen))
    assert [{name: row[name] for name in answers[0]} for row in found] == answers
    assert sum(answer["tcp_seq"] is None for answer in answers) < len(answers) / 2
    row = next(row for row in found if row["protocol"] == "TCP")
    assert (row["tcp_payload"], row["tcp_len"], row["udp_length"]) == (b"data", 4, None)


@pytest.mark.parametrize("chunk_size", [500, None])
def test_orders(tmp_path, rows, chunk_size):
    rng = random.Random(0)
    table = [
        {
            "customer": f"c{rng.randrange(30)}",
            "city": rng.choice(["서울", "부산", "대구"]),
            "price": rng.randrange(1000, 90_000) + 0.5,
            "discount": rng.choice([0.0, 0.1, 0.25]),
            "quantity": rng.randrange(0, 5),
            "member": rng.random() < 0.5,
        }
        for _ in range(300)
    ]
    path = tmp_path / "orders.csv"
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, table[0])
        writer.writeheader()
        writer.writerows({**row, "member": str(row["member"]).lower()} for row in table)
    data = gpp.read(path, chunk_size=chunk_size)

    want, last = [], {}
    for row in table:
        if row["quantity"]:
            paid = row["price"] * row["quantity"] * (1 - row["discount"])
            answer = {name: row[name] for name in ("customer", "city")}
            answer |= {"paid": paid, "previous_paid": last.get(row["customer"])}
            answer |= {"is_big": paid > 100_000, "grade": "member" if row["member"] else "guest"}
            last[row["customer"]] = paid
            want.append(answer)
    assert rows(orders.features(data)) == want

    cities = {}
    for row in table:
        cities.setdefault(row["city"], []).append(row)
    assert rows(orders.by_city(data)) == [
        {
            "city": city,
            "orders": len(own),
            "sales": fsum(row["price"] * row["quantity"] for row in own),
            "average_discount": pytest.approx(fsum(row["discount"] for row in own) / len(own)),
        }
        for city, own in cities.items()
    ]
    averages = {city: fsum(row["price"] for row in own) / len(own) for city, own in cities.items()}
    found = rows(orders.most_expensive(data))
    assert found == [
        {**row, "city_average": pytest.approx(averages[row["city"]])}
        for row in sorted(table, key=lambda row: -row["price"])
    ]
