# GPUPrep

**English** | [한국어](https://github.com/esk642/GPUPrep/blob/main/README.ko.md)

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://github.com/esk642/GPUPrep/blob/main/LICENSE)

GPUPrep is a Python library for preprocessing large raw data on the GPU.

```python
import gpuprep as gpp
from gpuprep import col

(
    gpp.read("orders/*.csv")
    .filter(col("quantity") > 0)
    .select("city", paid=col("price") * col("quantity") * (1 - col("discount")))
    .write("train.parquet")
)
```

The progress display shows reading, processing and saving running at the same time. On long jobs, the read size and number of workers are tuned to your machine while the first part is processed.

![GPUPrep picking TCP packets out of 40 GB of captures](https://raw.githubusercontent.com/esk642/GPUPrep/main/docs/images/run.gif)

Real-time recording on an RTX 5060 Ti: 40 GB of packet captures (a 2 GB file read 20 times, already cached in memory).

## Supported formats

| Data | Extensions |
|---|---|
| Tables | `.parquet`, `.csv`, `.tsv`, `.jsonl`, `.ndjson`, `.json` (one object per line) |
| Images | `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.gif` |
| Audio | `.wav`, `.flac`, `.mp3`, `.ogg`, `.opus` |
| Network packets | `.pcap`, `.pcapng` |
| Lidar | `.las`, `.laz` |
| Seismic data | `.sgy`, `.segy` |
| DNA reads | `.fastq`, `.fq`, `.fastq.gz`, `.fq.gz` |
| Web archives | `.warc`, `.warc.gz` |

Results are saved as `.parquet`, `.csv` or `.jsonl`.

## Features

- Streams files in chunks. Sorting, grouping and joining spill to disk when memory runs out.
- Parses, computes and compresses to Parquet on the GPU, and downloads only the finished result.
- Reads every format above the same way. Split files can be read at once, e.g. `"logs/*.csv"`.
- Results are identical, row order included, whatever the chunk size, device or memory limit.
- If a run is interrupted, running the same code again resumes it.
- Without a GPU, the same code runs on the CPU.

## Installation

```
pip install gpuprep
pip install "gpuprep[gpu]"    # to use an NVIDIA GPU (about 3 GB)
pip install "gpuprep[text]"   # to tokenize text
pip install "gpuprep[lidar]"  # to read compressed lidar (LAZ)
```

GPUPrep requires Python 3.10 or later. The GPU needs Linux or WSL2, Python 3.12 or later and a driver that supports
CUDA 13. If the GPU is not usable, GPUPrep tells you why and uses the CPU. `[text]` requires Python 3.11 or later.

## Examples

Statistics per group:

```python
(
    gpp.read("orders.parquet")
    .group_by("city")
    .agg(orders=gpp.count(), sales=col("price").sum(), highest=col("price").max())
    .write("by_city.csv")
)
```

Clean text for training: strip tags, then drop ads, very short texts and duplicates.

```python
text = col("review").replace("<[^>]+>", " ", regex=True).strip().lower()
(
    gpp.read("reviews/*.jsonl")
    .select(review=text)
    .filter(~col("review").contains("sponsored|promo", regex=True) & (col("review").length() >= 10))
    .drop_duplicates("review")
    .write("clean.jsonl")
)
```

Turn a folder of photos into resized arrays, labelled by folder name:

```python
(
    gpp.read("photos/**/*.jpg")
    .select(label=col("path").split("/")[-2], image=col("image").resize(224, 224, crop=True))
    .encode("label")
    .write("train.parquet")
)
```

Mel spectrograms from 5 seconds of 16 kHz audio:

```python
mel = col("audio").resample(16000, seconds=5).mel(80)
gpp.read("speech/**/*.wav").select("path", mel=mel).write("mel.parquet")
```

Tokenize text and cut it into blocks of 2,048 tokens:

```python
(
    gpp.read("corpus/*.jsonl")
    .select(tokens=col("text").tokenize("tokenizer.json"))
    .blocks("tokens", 2048)
    .write("blocks.parquet")
)
```

## Documentation

`data.help()` shows runnable examples that use the column names of your own table. The
[API reference](https://github.com/esk642/GPUPrep/blob/main/docs/api.md) lists every command, and the [user guide](https://github.com/esk642/GPUPrep/blob/main/docs/guide.md) covers each format, dates, lists and objects, sorting and joining, resuming and memory
limits. Full examples: [order records](https://github.com/esk642/GPUPrep/blob/main/examples/orders.py), [network packets](https://github.com/esk642/GPUPrep/blob/main/examples/packet_features.py).

The user guide, the built-in help and the error messages are currently in Korean.

## Supported

| | |
|---|---|
| Devices | CPU, a single NVIDIA GPU |
| Not included | image augmentation, rolling windows, partitioned output, HTTP/DNS decoding, AMD GPUs |

Tested on the following. Please open an issue if something fails elsewhere.

| Environment | Status |
|---|---|
| Linux (WSL2), Python 3.10 to 3.13 | automated tests pass (3.10 and 3.13 on CPU only) |
| RTX 5060 Ti 16 GB | automated tests pass; results also match with VRAM capped at 1 GB |
| Smaller GPUs, Linux outside WSL2, Windows, macOS | not tested |

## Performance

Median wall-clock time from process start to exit, measured in December 2026 on an RTX 5060 Ti, a 12-thread CPU and
WSL2, with the input files cached. The CSV and Parquet inputs are randomly generated order tables. The rest are real data.

| Task | CPU | GPU |
|---|---|---|
| CSV 1.1 GB, 16M rows: filter and compute 3 columns | 2.16 s | 2.08 s |
| CSV 1.1 GB: sort by three columns | 5.62 s | 2.64 s |
| Parquet 0.4 GB, 16M rows: join with an 8M-row table | 5.61 s | 2.08 s |
| PCAP 2 GB, 3.53M packets: extract 28 columns | 3.40 s | 2.68 s |
| FASTQ 2.0 GB (.gz), 24.5M reads: filter by quality | 13.12 s | 10.56 s |
| WARC 1.1 GB (.gz), 105K records: extract page text | 8.59 s | 8.83 s |

Starting the GPU takes about 0.5 s, so small jobs are faster on the CPU. Unless you set `device`, GPUPrep picks one
based on how much data it has processed.

## Contributing

```
uv sync --extra gpu
uv run pytest
uv run ruff check . && uv run ruff format .
```

Without a GPU, `PRETEND_GPU=1 uv run pytest` exercises the GPU code by running the kernels on the CPU. See
[CONTRIBUTING.md](https://github.com/esk642/GPUPrep/blob/main/CONTRIBUTING.md) for the longer checks and a tour of the code (in Korean).

## Acknowledgements

- **[progresskit](https://github.com/esk642/ProgressKit)**: the progress display, included as `gpuprep/_progresskit`
- **FreeBSD msun**: formulas and coefficients for log, exp, power and trigonometric functions (`gpuprep/elementary.py`)
- **torchaudio**: the `kaiser_best` setting used when changing the sample rate (`gpuprep/audio.py`)
- **libjpeg-turbo, Pillow**: the JPEG inverse DCT is ported from libjpeg-turbo, and the image-resizing arithmetic follows Pillow (`gpuprep/gpu/images.py`, `gpuprep/images.py`). Notices are in [NOTICE](https://github.com/esk642/GPUPrep/blob/main/NOTICE).
- **Whisper**: the mel spectrogram formula. Unlike Whisper, GPUPrep does not normalize the loudness ([user guide](https://github.com/esk642/GPUPrep/blob/main/docs/guide.md))
- **Wireshark**: limits used when parsing PCAP files (`gpuprep/formats/pcap/reader.py`)
- **tshark, DuckDB, librosa, laspy, segyio, FastWARC, dnaio**: used only in tests that compare results. They are not part of the package.

## License

[Apache-2.0](https://github.com/esk642/GPUPrep/blob/main/LICENSE). Third-party code and dependency licenses are listed in [NOTICE](https://github.com/esk642/GPUPrep/blob/main/NOTICE). The CUDA runtime and
nvCOMP, installed with the optional GPU extra, are covered by NVIDIA's licenses.
