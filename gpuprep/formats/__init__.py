"""읽고 쓸 수 있는 파일 형식. 폴더 하나가 형식 하나다.

새 형식은 폴더를 만들고 아래 표에 넣으면 된다. 나머지 코드는 어떤 형식인지 모른다. 한 줄이 한 행인
형식은 line_reading.py와 line_writing.py를, 파일 하나가 한 행인 형식은 whole_files.py를, 행의 길이가
모두 같은 형식은 fixed_records.py를, 저마다 다른 기록을 차례로 찾는 형식은 records.py를 함께 쓴다.

읽는 쪽(Reader)에 필요한 것
    Reader(path, 설정들)
    name, size, schema          schema는 데이터를 다 읽지 않고도 알 수 있어야 한다.
    path나 paths                읽는 파일. 이어 할 때 그대로인지 확인한다.
    open(columns, device, reading)      아래의 Source를 준다. reading(reading.py)은 한 번에 읽을
                                양이고, 읽는 동안 바뀔 수 있어 청크마다 다시 본다.
    guessed, blank              자료형을 짐작한 열과, 값이 없어 자료형을 모르는 열의 이름.

    OPTIONS                     read()에서 받는 설정의 이름. 없으면 적지 않는다.
    settings                    파일과 자료형이 같아도 결과를 바꾸는 설정. 이어 할 때 전과 같은
                                일인지 견준다. 있는 형식에만 있다.
    rows                        파일을 다 읽지 않고도 행의 수를 알 수 있는 형식에만 있다.
    as_json                     적힌 그대로의 JSON을 글자로 읽은 열의 이름과 표시(json_text.py).
                                그런 열이 있을 수 있는 형식에만 있다.
    keys_can_be_missing         행마다 열이 빠질 수 있는 형식에만 있고 True다. 이런 파일에 없는 열은
                                빈 값으로 채운다.
    read_as(schema)             schema에 맞춰 읽는 Reader. 여러 파일을 이을 때(files.py) 쓴다. 다른
                                파일도 보고 정한 자료형이라, 정말 그런지 확인하며 읽어야 한다.
                                자료형을 짐작하는 형식에만 있고, 다른 형식은 files.py가 바꾼다.

    READS_MANY                  파일 하나가 행 하나뿐인 형식에만 있고 True다. 경로 하나 대신 모든
                                경로의 목록을 한 번에 받는다.

Source에 필요한 것
    chunks(on_read, after)      파일을 순서대로 나눈 청크. 청크에는 끝나는 파일 위치인 end와
                                몇 조각까지 나눌 수 있는지인 pieces가 있어야 한다. 중단된 일을
                                이어 할 때는 앞서 준 청크의 after(없으면 end)를 넘기고, 거기부터
                                읽는다. after는 JSON으로 적을 수 있어야 한다.
    decode(chunk, first, last)  그 조각들의 행. 조각을 어떻게 나눠도 이으면 전체와 같아야 한다.
                                CPU면 RecordBatch, GPU면 GpuTable이고, 열은 schema의 순서다.
    close()
    used_cpu                    GPU로 읽다가 CPU에 넘길 수 있는 형식에만 있다. 넘겼으면 True.

쓰는 쪽(Writer)에 필요한 것
    check(schema)               이 형식에 담을 수 없는 열이 있으면 오류를 낸다. 만들기 전에, 읽기도
                                시작하기 전에 부른다.
    Writer(path, schema, ends)  ends는 이어 쓸 때만 있고, 전에 save_point()가 준 것이다. 그때 path는
                                거기서 끝나 있다.
    write(batch)                RecordBatch의 행을 차례로 쓴다. 받은 것을 모두 파일로 넘겼으면 True,
                                모으는 중이면 False.
    save_point()                받은 행을 모두 파일로 넘기고, 그때까지 쓴 부분들이 끝나는 위치를
                                준다. 여기서 꺼져도 이어 쓸 수 있어야 한다.
    close()                     끝까지 썼을 때 부른다. 온전한 파일이 되어야 한다.
    abort()                     중간에 멈출 때 부른다. 파일은 부른 쪽이 지우거나 남긴다.
    KEEPS_OBJECTS               글자로 읽은 객체를 객체로 되돌려 적을 수 있는 형식에만 있고 True다.
                                schema의 열에 표시(json_text.py의 mark_of)가 있다.

GPU의 Writer는 GpuTable을 받고, Writer(path, schema, memory, ends)로 만든다. check() 말고
can_store(schema)가 더 있어야 하고, 거짓이면 CPU의 Writer가 대신 쓴다.
"""

from collections import Counter
from importlib import import_module
from pathlib import Path

from gpuprep.errors import FileFormatError

# 확장자 → 모듈과 클래스. 쓰지 않는 형식까지 불러오지 않도록 이름으로 적는다.
READERS = {
    ".parquet": ("parquet.reader", "ParquetReader"),
    ".csv": ("csv.reader", "CsvReader"),
    ".tsv": ("csv.reader", "CsvReader"),
    ".jsonl": ("jsonl.reader", "JsonlReader"),
    ".ndjson": ("jsonl.reader", "JsonlReader"),
    ".json": ("jsonl.reader", "JsonlReader"),
    ".pcap": ("pcap.reader", "PcapReader"),
    ".pcapng": ("pcap.reader", "PcapReader"),
    ".las": ("las.reader", "LasReader"),
    ".laz": ("las.reader", "LasReader"),
    ".sgy": ("segy.reader", "SegyReader"),
    ".segy": ("segy.reader", "SegyReader"),
    ".fastq": ("fastq.reader", "FastqReader"),
    ".fq": ("fastq.reader", "FastqReader"),
    ".fastq.gz": ("fastq.reader", "FastqReader"),
    ".fq.gz": ("fastq.reader", "FastqReader"),
    ".warc": ("warc.reader", "WarcReader"),
    ".warc.gz": ("warc.reader", "WarcReader"),
    ".jpg": ("images.reader", "ImageReader"),
    ".jpeg": ("images.reader", "ImageReader"),
    ".png": ("images.reader", "ImageReader"),
    ".webp": ("images.reader", "ImageReader"),
    ".bmp": ("images.reader", "ImageReader"),
    ".gif": ("images.reader", "ImageReader"),
    ".wav": ("audio.reader", "AudioReader"),
    ".flac": ("audio.reader", "AudioReader"),
    ".mp3": ("audio.reader", "AudioReader"),
    ".ogg": ("audio.reader", "AudioReader"),
    ".opus": ("audio.reader", "AudioReader"),
}
WRITERS = {
    ".parquet": ("parquet.writer", "ParquetWriter"),
    ".csv": ("csv.writer", "CsvWriter"),
    ".jsonl": ("jsonl.writer", "JsonlWriter"),
    ".ndjson": ("jsonl.writer", "JsonlWriter"),
}
GPU_WRITERS = {
    ".parquet": ("parquet.gpu_writer", "GpuParquetWriter"),
}

# 확장자가 다르거나 없어도 앞부분을 보면 알 수 있는 형식.
SIGNATURES = {
    b"PAR1": ".parquet",
    b"\xd4\xc3\xb2\xa1": ".pcap",
    b"\xa1\xb2\xc3\xd4": ".pcap",
    b"\x4d\x3c\xb2\xa1": ".pcap",
    b"\xa1\xb2\x3c\x4d": ".pcap",
    b"\x0a\x0d\x0d\x0a": ".pcap",
    b"LASF": ".las",
    b"WARC": ".warc",
}


def kind_of(path):
    """형식을 정하는 확장자. 압축한 파일은 `.fastq.gz`처럼 그 앞의 것까지 본다."""
    kind = path.suffix.lower()
    return Path(path.stem).suffix.lower() + kind if kind == ".gz" else kind


def find_reader(path):
    kind = kind_of(path)
    if kind not in READERS:
        with open(path, "rb") as file:
            kind = SIGNATURES.get(file.read(4))
    if kind is None:
        raise FileFormatError(f"읽을 수 없는 형식입니다: {path.name!r}. 지원: {', '.join(READERS)}")
    return _load(READERS[kind])


def find_writer(path, device="cpu"):
    """이 확장자로 저장하는 도구. device에서 저장할 수 없는 형식이면 None."""
    kind = path.suffix.lower()
    if kind not in WRITERS:
        raise FileFormatError(
            f"저장할 수 없는 형식입니다: {path.name!r}. 지원: {', '.join(WRITERS)}"
        )
    table = GPU_WRITERS if device == "gpu" else WRITERS
    return _load(table[kind]) if kind in table else None


def check_names(file, names, advice):
    """열 이름으로 열을 찾을 수 있는지. 자료형을 보기 전에 부른다."""
    repeated = [name for name, count in Counter(names).items() if count > 1]
    if repeated:
        listed = ", ".join(map(repr, repeated))
        raise FileFormatError(f"{file}에 같은 이름의 열이 여러 개 있습니다: {listed}. {advice}")
    if not names:
        raise FileFormatError(f"{file}에 열이 하나도 없습니다. {advice}")


def _load(place):
    module, name = place
    return getattr(import_module(f"gpuprep.formats.{module}"), name)
