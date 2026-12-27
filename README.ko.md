# GPUPrep

[English](README.md) | **한국어**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

GPUPrep은 대용량 raw 데이터를 GPU에서 전처리할 수 있게 해주는 파이썬 라이브러리입니다.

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

진행 화면은 읽기, 처리, 저장이 동시에 진행되는 모습입니다. 오래 걸리는 일은 앞부분을 처리하면서 읽는 양과 작업자 수를 컴퓨터에 맞춥니다.

```
Read:     65%|█████████████       | 1.30G/2.00G [3s, 1s left, 433MB/s]
Process:  62%|████████████        | 1.24G/2.00G [3s, 1s left, 413MB/s]
Save:     58%|███████████         | 1.16G/2.00G [3s, 2s left, 387MB/s]
```

## 지원 확장자

| 데이터 | 확장자 |
|---|---|
| 표 | `.parquet`, `.csv`, `.tsv`, `.jsonl`, `.ndjson`, `.json`(한 줄에 객체 하나) |
| 그림 | `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.gif` |
| 소리 | `.wav`, `.flac`, `.mp3`, `.ogg`, `.opus` |
| 네트워크 패킷 | `.pcap`, `.pcapng` |
| 라이다 | `.las`, `.laz` |
| 지진파 | `.sgy`, `.segy` |
| 유전체 서열 | `.fastq`, `.fq`, `.fastq.gz`, `.fq.gz` |
| 웹 기록 | `.warc`, `.warc.gz` |

결과는 `.parquet`, `.csv`, `.jsonl`로 저장합니다.

## 특징

- 파일을 청크로 나눠 흘려보냅니다. 정렬, 묶기, 합치기는 메모리가 모자라면 디스크를 씁니다.
- 파일 해석부터 계산, Parquet 압축까지 GPU에서 처리하고, 완성된 결과만 내려받습니다.
- 위의 형식을 모두 같은 방법으로 읽습니다. 나뉜 파일은 `"logs/*.csv"`처럼 한 번에 읽습니다.
- 청크 크기, 장치, 메모리 상한을 바꿔도 결과는 순서까지 같습니다.
- 중단되면 같은 코드를 다시 실행해 이어서 합니다.
- GPU가 없으면 같은 코드가 CPU에서 돕니다.

## 설치

```
pip install gpuprep
pip install "gpuprep[gpu]"    # NVIDIA GPU를 쓸 때 (약 3GB)
pip install "gpuprep[text]"   # 글을 토큰으로 바꿀 때
pip install "gpuprep[lidar]"  # 압축된 라이다(LAZ)를 읽을 때
```

파이썬 3.10 이상이 필요합니다. GPU는 Linux나 WSL2, 파이썬 3.12 이상, CUDA 13을 지원하는 드라이버에서 씁니다.
조건이 맞지 않으면 이유를 알려 주고 CPU로 처리합니다. `[text]`는 파이썬 3.11 이상입니다.

## 예

그룹마다 통계를 냅니다.

```python
(
    gpp.read("orders.parquet")
    .group_by("city")
    .agg(orders=gpp.count(), sales=col("price").sum(), highest=col("price").max())
    .write("by_city.csv")
)
```

학습용 글을 다듬습니다. 태그를 지우고, 광고와 짧은 글과 되풀이된 글을 뺍니다.

```python
text = col("review").replace("<[^>]+>", " ", regex=True).strip().lower()
(
    gpp.read("reviews/*.jsonl")
    .select(review=text)
    .filter(~col("review").contains("광고|협찬", regex=True) & (col("review").length() >= 10))
    .drop_duplicates("review")
    .write("clean.jsonl")
)
```

사진 폴더를 크기를 맞춘 배열로 바꿉니다. 라벨은 폴더 이름입니다.

```python
(
    gpp.read("photos/**/*.jpg")
    .select(label=col("path").split("/")[-2], image=col("image").resize(224, 224, crop=True))
    .encode("label")
    .write("train.parquet")
)
```

음성을 16kHz, 5초로 맞춰 멜 스펙트로그램을 만듭니다.

```python
mel = col("audio").resample(16000, seconds=5).mel(80)
gpp.read("speech/**/*.wav").select("path", mel=mel).write("mel.parquet")
```

글을 토큰으로 바꿔 2,048개씩 이어 자릅니다.

```python
(
    gpp.read("corpus/*.jsonl")
    .select(tokens=col("text").tokenize("tokenizer.json"))
    .blocks("tokens", 2048)
    .write("blocks.parquet")
)
```

## 문서

`data.help()`는 그 표의 열 이름을 넣은 예를 보여 줍니다. 모든 명령은 [API 참조](docs/api.ko.md)에 있습니다. 형식별 규칙, 날짜, 목록과 객체, 정렬과 합치기, 이어 하기,
메모리 상한은 [사용 안내](docs/guide.md)에 있습니다. 전체 예제: [주문 기록](examples/orders.py),
[네트워크 패킷](examples/packet_features.py).

사용 안내, `help()`, 오류 메시지는 지금 한국어입니다.

## 지원 범위

| | |
|---|---|
| 장치 | CPU, NVIDIA GPU 한 장 |
| 넣지 않은 것 | 그림 늘리기(증강), 이동 창 계산, 여러 파일로 나눠 저장, HTTP·DNS 해석, AMD GPU |

확인한 환경은 아래와 같습니다. 다른 환경에서 문제가 있으면 이슈로 알려 주세요.

| 환경 | 확인 |
|---|---|
| Linux (WSL2), 파이썬 3.10~3.13 | 자동 테스트 통과 (3.10과 3.13은 CPU만) |
| RTX 5060 Ti 16GB | 자동 테스트 통과. VRAM을 1GB로 제한해도 결과가 같음 |
| 작은 GPU 실물, WSL2가 아닌 Linux, Windows, macOS | 확인하지 않음 |

## 속도

2026년 12월에 RTX 5060 Ti, 12스레드 CPU, WSL2에서 잰 중간값입니다. 파일은 캐시된 상태이고, 프로그램을 켜서 끝날 때까지의 시간입니다. CSV와 Parquet은 무작위로 만든 주문 표이고, 나머지는 실제 데이터입니다.

| 작업 | CPU | GPU |
|---|---|---|
| CSV 1.1GB, 1,600만 행: 거르고 3열 계산 | 2.16초 | 2.08초 |
| CSV 1.1GB: 세 열로 정렬 | 5.62초 | 2.64초 |
| Parquet 0.4GB, 1,600만 행: 800만 행짜리 표 붙이기 | 5.61초 | 2.08초 |
| PCAP 2GB, 353만 패킷: 28열 뽑기 | 3.40초 | 2.68초 |
| FASTQ 2.0GB(.gz), 서열 2,450만 개: 품질로 거르기 | 13.12초 | 10.56초 |
| WARC 1.1GB(.gz), 기록 10만 개: 웹페이지를 글로 | 8.59초 | 8.83초 |

GPU를 켜는 데 0.5초쯤 들어서 작은 작업은 CPU가 빠릅니다. `device`를 정하지 않으면 처리한 양을 보고 알아서 고릅니다.

## 기여

```
uv sync --extra gpu
uv run pytest
uv run ruff check . && uv run ruff format .
```

GPU가 없어도 `PRETEND_GPU=1 uv run pytest`로 GPU 코드를 확인할 수 있습니다. 커널을 CPU에서 돌리는 가짜 GPU입니다.
오래 걸리는 검사와 코드를 읽는 순서는 [CONTRIBUTING.md](CONTRIBUTING.md)에 있습니다.

## 참고한 것

- **[progresskit](https://github.com/esk642/ProgressKit)**: 진행 화면. `gpuprep/_progresskit`에 넣어 씁니다
- **FreeBSD msun**: 로그, 지수, 거듭제곱, 삼각함수의 식과 계수 (`gpuprep/elementary.py`)
- **torchaudio**: 표본 수를 바꿀 때 쓰는 `kaiser_best` 설정 (`gpuprep/audio.py`)
- **libjpeg-turbo, Pillow**: JPEG 역변환 계산은 libjpeg-turbo에서 옮겼고, 그림 줄이기 계산은 Pillow를 따릅니다 (`gpuprep/gpu/images.py`, `gpuprep/images.py`). 고지는 [NOTICE](NOTICE)에 있습니다.
- **Whisper**: 멜 스펙트로그램의 식. 크기 맞추기는 하지 않습니다 ([사용 안내](docs/guide.md))
- **Wireshark**: PCAP 해석의 한도 값 (`gpuprep/formats/pcap/reader.py`)
- **tshark, DuckDB, librosa, laspy, segyio, FastWARC, dnaio**: 결과를 견주는 검사에만 씁니다. 패키지에는 들어가지 않습니다.

## 라이선스

[Apache-2.0](LICENSE)입니다. 가져온 코드와 의존성의 라이선스는 [NOTICE](NOTICE)에 있습니다. GPU용 선택 설치에 들어가는 CUDA 런타임과 nvCOMP는 NVIDIA의 라이선스를 따릅니다.
