import gpuprep as gpp
from gpuprep import col

(
    gpp.read("captures/*.pcap")
    .filter(col("protocol") == "TCP")
    .select("timestamp", "src_ip", "dst_ip", "src_port", "dst_port", size=col("length"))
    .write("tcp.parquet", overwrite=True)
)
