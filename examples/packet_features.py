"""패킷마다 침입 탐지용 특징을 뽑아 저장한다.

    uv run python examples/packet_features.py network.pcap features.parquet

헤더 값뿐 아니라 연결이 시작된 뒤의 상대 순번처럼 앞 패킷을 봐야 하는 값도 구한다.
"""

import sys

import gpuprep as gpp
from gpuprep import col, when

FIN, SYN, RST, ACK = 0x01, 0x02, 0x04, 0x10
FLOW = ("protocol", "ip_a", "port_a", "ip_b", "port_b")


def packet_features(path, **options):
    data = gpp.read(path, **options)

    # 오가는 두 방향을 한 연결로 묶는다. 주소와 포트가 작은 쪽을 a라고 부른다.
    from_a = (col("src_ip") < col("dst_ip")) | (
        (col("src_ip") == col("dst_ip")) & (col("src_port") <= col("dst_port"))
    )
    data = data.with_columns(from_a=from_a).with_columns(
        ip_a=when(col("from_a"), col("src_ip"), col("dst_ip")),
        ip_b=when(col("from_a"), col("dst_ip"), col("src_ip")),
        port_a=when(col("from_a"), col("src_port"), col("dst_port")),
        port_b=when(col("from_a"), col("dst_port"), col("src_port")),
        fin=(col("tcp_flags") & FIN) != 0,
        syn=(col("tcp_flags") & SYN) != 0,
        rst=(col("tcp_flags") & RST) != 0,
        ack=(col("tcp_flags") & ACK) != 0,
    )
    data = with_initial_sequences(data)

    tcp, udp = col("protocol") == "TCP", col("protocol") == "UDP"
    icmp, icmp_type = col("protocol") == "ICMP", col("payload").uint(0)
    icmp_type = when(icmp, icmp_type)
    whole = col("captured_length") >= col("length")
    own = when(col("from_a"), col("first_seq_a"), col("first_seq_b"))
    peer = when(col("from_a"), col("first_seq_b"), col("first_seq_a"))

    return data.select(
        "timestamp",
        "src_ip",
        "dst_ip",
        "protocol",
        tcp_srcport=when(tcp, col("src_port")),
        tcp_dstport=when(tcp, col("dst_port")),
        tcp_flags=col("tcp_flags"),
        tcp_fin=col("fin"),
        tcp_syn=col("syn"),
        tcp_rst=col("rst"),
        tcp_has_ack=col("ack"),
        tcp_synack=col("syn") & col("ack"),
        tcp_checksum=col("tcp_checksum"),
        tcp_options=col("tcp_options"),
        tcp_payload=when(tcp, col("payload")),
        tcp_len=when(tcp & whole, col("payload").size()),
        tcp_ack_raw=when(col("ack"), col("tcp_ack")),
        # 순번은 2^32에서 0으로 돌아오므로 뺀 뒤 아래 32비트만 남긴다.
        tcp_seq=(col("tcp_seq") - own) & 0xFFFFFFFF,
        tcp_ack=when(col("ack"), (col("tcp_ack") - peer) & 0xFFFFFFFF),
        udp_srcport=when(udp, col("src_port")),
        udp_dstport=when(udp, col("dst_port")),
        udp_length=when(udp & whole, col("payload").size() + 8),
        udp_time_delta=when(udp, col("timestamp") - col("timestamp").previous(*FLOW)),
        icmp_type=icmp_type,
        icmp_code=when(icmp, col("payload").uint(1)),
        icmp_checksum=when(icmp, col("payload").uint(2, 2)),
        icmp_seq_le=when(
            (icmp_type == 0) | (icmp_type == 8), col("payload").uint(6, 2, order="little")
        ),
        icmp_transmit_timestamp=when(
            (icmp_type == 13) | (icmp_type == 14), col("payload").uint(16, 4)
        ),
    )


def with_initial_sequences(data):
    """연결이 시작될 때(SYN) 양쪽이 고른 첫 순번. 시작을 못 봤으면 빈 값이다."""
    data = data.with_columns(
        syn_seq=when(col("syn"), col("tcp_seq")).latest(*FLOW, "from_a"),
        from_b=~col("from_a"),
        syn_ack=col("syn") & col("ack"),
    )
    # 같은 SYN을 다시 보낸 것이 아니라면 새 연결이다. 상대의 예전 순번은 버린다(-1).
    known = col("syn_seq").previous(*FLOW, "from_a")
    data = data.with_columns(
        new=col("syn") & ~col("ack") & (known.is_null() | (known != col("tcp_seq")))
    )

    def first_seq(mine, other):
        event = when(
            col("syn") & mine,
            col("tcp_seq"),
            when(
                col("syn_ack") & other,
                (col("tcp_ack") - 1) & 0xFFFFFFFF,
                when(col("new") & other, -1),
            ),
        )
        return event.latest(*FLOW)

    data = data.with_columns(
        first_seq_a=first_seq(col("from_a"), col("from_b")),
        first_seq_b=first_seq(col("from_b"), col("from_a")),
    )
    return data.with_columns(
        first_seq_a=when(col("first_seq_a") >= 0, col("first_seq_a")),
        first_seq_b=when(col("first_seq_b") >= 0, col("first_seq_b")),
    )


if __name__ == "__main__":
    packet_features(sys.argv[1]).write(sys.argv[2], overwrite=True)
