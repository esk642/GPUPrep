"""공개된 실제 데이터로, 별개 프로그램이 구한 답과 견준다. 표는 DuckDB, 소리는 librosa,
라이다는 laspy, 지진파는 segyio, 유전체는 dnaio, 웹 기록은 FastWARC와 견준다.

    uv run --extra gpu --group compare python tests/real_data.py               있는 데이터 모두
    uv run --extra gpu --group compare python tests/real_data.py taxi bikes    이 둘만

data/public/에(..으로 시작하면 data/에) 아래 파일을 받아 둔다. 없는 것은 건너뛰고 받을 곳을
알려준다. 작업마다 CPU와 GPU, 작은 청크에 메모리 상한을 건 경우를 모두 돌려 서로 순서까지
같은지도 본다.
"""

import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from conftest import has_gpu

import gpuprep as gpp
from gpuprep import col, count

DATA = Path(__file__).parent.parent / "data" / "public"
TAXI = "https://d37ci6vzurychx.cloudfront.net"
SMALL = {"chunk_size": 7_000_000}
# 소수는 별개 프로그램과 더하는 순서가 달라 끝자리가 다르다.
CLOSE = 1e-9


class Different(Exception):
    pass


def saved(make, folder):
    """make(읽기 설정)을 여러 방법으로 저장해 모두 같은지 보고, 그 결과를 돌려준다."""
    ways = [("cpu", {}, {}), ("cpu", SMALL, {"ram": "1.2GB"})]
    if has_gpu():
        ways += [("gpu", {}, {}), ("gpu", SMALL, {"ram": "1.2GB", "vram": "1GB"})]
    first = None
    for device, reading, limits in ways:
        path = folder / "result.parquet"
        make(reading).write(path, device=device, progress=False, overwrite=True, **limits)
        # 다음에 덮어쓸 파일을 비춰 보지 않게 메모리로 읽는다.
        table = pq.read_table(path, memory_map=False)
        first = table if first is None else first
        if not table.equals(first):
            raise Different(f"{device} {reading} {limits}의 결과가 처음 것과 다릅니다")
    return first


def compare(table, keys, query):
    """앞의 keys개 열이 같은 행끼리, 나머지 열이 DuckDB의 답과 같은지."""
    import duckdb

    ours = {row[:keys]: row[keys:] for row in zip(*table.to_pydict().values(), strict=True)}
    rows = duckdb.sql(query).fetchall()
    theirs = {row[:keys]: row[keys:] for row in rows}
    if len(theirs) != len(rows) or len(ours) != table.num_rows:
        raise Different("키가 겹치는 행이 있어 견줄 수 없습니다")
    if ours.keys() != theirs.keys():
        raise Different(f"한쪽에만 있는 키: {list(ours.keys() ^ theirs.keys())[:3]}")
    for key, values in ours.items():
        for mine, other in zip(values, theirs[key], strict=True):
            if isinstance(mine, float) and other is not None:
                same = abs(mine - other) <= CLOSE * max(abs(mine), abs(other))
            else:
                same = mine == other
            if not same:
                raise Different(f"{key}: {mine!r}, DuckDB는 {other!r}")
    return f"{len(ours):,}행이 DuckDB와 같음"


def taxi(folder):
    """표 붙이기, 전체 통계, 묶기."""
    trips, zones = DATA / "yellow.parquet", DATA / "zones.csv"

    def make(reading):
        far = col("trip_distance") > col("trip_distance").mean()
        data = gpp.read(trips, **reading).with_columns(LocationID=col("PULocationID"), far=far)
        data = data.join(gpp.read(zones), on="LocationID", how="left")
        tip, total = col("tip_amount").mean(), col("total_amount").std()
        return data.group_by("Borough", "far").agg(n=count(), tip=tip, total=total)

    query = f"""
        with middle as (select avg(trip_distance) m from '{trips}')
        select Borough, trip_distance > m, count(*), avg(tip_amount), stddev_samp(total_amount)
        from '{trips}' t, middle
        left join read_csv('{zones}', nullstr='') z on z.LocationID = t.PULocationID
        group by all"""
    return compare(saved(make, folder), 2, query)


def rides(folder):
    """시각에서 날짜와 시 꺼내기, 시각끼리 빼기."""
    path = DATA / "fhvhv.parquet"
    start, end = col("pickup_datetime"), col("dropoff_datetime")

    def make(reading):
        data = gpp.read(path, **reading)
        data = data.with_columns(day=start.date(), hour=start.hour(), took=end - start)
        return data.group_by("day", "hour").agg(n=count(), took=col("took").mean())

    query = f"""
        select pickup_datetime::date, hour(pickup_datetime), count(*),
            avg((epoch_us(dropoff_datetime) - epoch_us(pickup_datetime)) / 1e6)
        from '{path}' group by all"""
    return compare(saved(make, folder), 2, query)


def bikes(folder):
    """나뉜 CSV, 글자로 적힌 시각."""
    path = DATA / "citibike" / "*.csv"
    start, end = col("started_at").to_datetime(), col("ended_at").to_datetime()
    types = {"start_station_id": str, "end_station_id": str}

    def make(reading):
        data = gpp.read(path, types=types, **reading)
        data = data.with_columns(weekday=start.weekday(), hour=start.hour(), took=end - start)
        took, spread = col("took").mean(), col("took").std()
        return data.group_by("weekday", "hour").agg(n=count(), took=took, spread=spread)

    query = f"""
        select isodow(started_at) - 1, hour(started_at), count(*), avg(took), stddev_samp(took)
        from (
            select *, (epoch_us(ended_at) - epoch_us(started_at)) / 1e6 took
            from read_csv('{path}', types={{'started_at': 'TIMESTAMP', 'ended_at': 'TIMESTAMP',
                'start_station_id': 'VARCHAR', 'end_station_id': 'VARCHAR'}})
        ) group by all"""
    return compare(saved(make, folder), 2, query)


def food(folder):
    """큰 TSV, 시간대가 붙은 시각, JSONL의 목록 펼치기. 파일은 앞부분만 있어도 된다."""
    import duckdb

    path = DATA / "food.tsv"
    created = col("created_datetime").to_datetime("%Y-%m-%dT%H:%M:%S%z")
    # 같은 시각이 유닉스 시각으로도 적혀 있어서 그것과 견준다.
    times = saved(lambda reading: gpp.read(path, **reading).select("created_t", t=created), folder)
    known = pc.multiply(times["created_t"], 1_000_000)
    if times["t"].null_count or not pc.all(pc.equal(times["t"].cast(pa.int64()), known)).as_py():
        raise Different("created_datetime과 created_t가 다릅니다")

    lines = folder / "food.jsonl"
    duckdb.sql(f"""
        copy (
            select code, case when categories_tags = '' then []
                else str_split(categories_tags, ',') end as tags
            from read_csv('{path}', delim='\t', header=true, quote='', escape='',
                all_varchar=true, nullstr='\x01', max_line_size=20000000)
        ) to '{lines}' (format json)""")

    def make(reading):
        return gpp.read(lines, **reading).explode("tags").group_by("tags").agg(n=count())

    # explode()는 빈 목록도 빈 값 한 행으로 남긴다.
    query = f"""
        select unnest(case when len(tags) = 0 then [null] else tags end) as tag, count(*)
        from read_json('{lines}', format='newline_delimited',
            columns={{'code': 'VARCHAR', 'tags': 'VARCHAR[]'}})
        group by tag"""
    tags = compare(saved(make, folder), 1, query)
    return f"시각 {times.num_rows:,}개가 유닉스 시각과 같음, 분류 {tags}"


def speech(folder):
    """FLAC 풀기와 멜 스펙트로그램."""
    import librosa
    import soundfile

    seconds, files = 5, DATA / "librispeech" / "**" / "*.flac"
    sound = col("audio").resample(16000, seconds=seconds)
    table = saved(
        lambda reading: gpp.read(files, **reading).select("path", x=sound, mel=sound.mel(80)),
        folder,
    )
    worst = 0
    chosen = range(0, table.num_rows, max(table.num_rows // 50, 1))
    for row in chosen:
        samples, rate = soundfile.read(table["path"][row].as_py(), dtype="float32")
        samples = np.pad(samples[: seconds * rate], (0, max(seconds * rate - len(samples), 0)))
        ours = table["x"][row].as_py()
        if rate != 16000 or not np.array_equal(ours, samples):
            raise Different(f"{table['path'][row]}: 푼 소리가 libsndfile과 다릅니다")
        power = librosa.feature.melspectrogram(
            y=samples, sr=rate, n_fft=400, hop_length=160, n_mels=80, pad_mode="reflect"
        )
        # 이 패키지는 Whisper처럼 마지막 구간을 버린다.
        expected = np.log10(np.maximum(power, 1e-10))[:, :-1].T
        worst = max(worst, float(np.abs(table["mel"][row].as_py() - expected).max()))
    if worst > 1e-3:
        raise Different(f"멜이 librosa와 {worst:.1e}까지 다릅니다")
    return f"소리 {len(chosen)}개가 libsndfile과 같고, 멜은 librosa와 {worst:.1e} 안에서 같음"


def columns_differ(table, expected):
    """이름마다의 NumPy 배열과 모두 같은지."""
    for name, other in expected.items():
        if not np.array_equal(table[name].to_numpy(), other):
            raise Different(f"{name} 열이 다릅니다")


def lidar(folder):
    """압축된 라이다의 모든 열."""
    import laspy

    path = DATA.parent / "lidar.laz"
    table = saved(lambda reading: gpp.read(path, **reading), folder)
    points = laspy.read(path)
    other = {"scan_direction": "scan_direction_flag", "scan_angle": "scan_angle_rank"}
    names = {name: other.get(name, name) for name in table.column_names}
    columns_differ(table, {n: np.asarray(getattr(points, m)) for n, m in names.items()})
    return f"점 {table.num_rows:,}개의 {len(names)}개 열이 laspy와 같음"


def seismic(folder):
    """IBM 소수로 적힌 파형과 트레이스 헤더."""
    import segyio

    path = DATA.parent / "seismic.sgy"
    places = {"inline": 9, "crossline": 21}
    table = saved(lambda reading: gpp.read(path, headers=places, **reading), folder)
    with segyio.open(path, ignore_geometry=True) as file:
        headers = places | {"trace_in_line": 1, "sample_interval_us": 117, "delay_ms": 109}
        columns_differ(table, {name: file.attributes(at)[:] for name, at in headers.items()})
        at = 0
        for chunk in table["samples"].chunks:
            if not np.array_equal(chunk.to_numpy(), file.trace.raw[at : at + len(chunk)]):
                raise Different("파형이 다릅니다")
            at += len(chunk)
    return f"트레이스 {at:,}개가 segyio와 같음"


def genome(folder):
    """gzip으로 압축된 서열. 앞의 200만 개만 본다."""
    import dnaio

    path, rows = DATA.parent / "dna.fastq.gz", 2_000_000
    table = saved(lambda reading: gpp.read(path, **reading).head(rows), folder)
    with dnaio.open(path) as file:
        reads = iter(file)
        for batch in table.to_batches():
            columns = batch.to_pydict()
            for name, more, sequence, quality in zip(
                *(columns[n] for n in ("name", "description", "sequence", "quality")), strict=True
            ):
                other = next(reads)
                whole = name if more is None else f"{name} {more}"
                if (whole, sequence, quality) != (other.name, other.sequence, other.qualities):
                    raise Different(f"{name}: dnaio와 다릅니다")
    return f"서열 {table.num_rows:,}개가 dnaio와 같음"


def web(folder):
    """gzip으로 압축된 웹 기록의 헤더와, 본문의 길이."""
    from fastwarc.warc import ArchiveIterator

    path = DATA.parent / "web.warc.gz"
    table = saved(
        lambda reading: gpp.read(path, **reading).select(
            *("type", "url", "record_id", "http_status", "http_content_type"),
            size=col("http_headers").size().fill_null(0) + col("body").size(),
        ),
        folder,
    )
    rows = zip(*table.to_pydict().values(), strict=True)
    with open(path, "rb") as file:
        for row, record in zip(rows, ArchiveIterator(file, parse_http=False), strict=True):
            get, status = record.headers.get, None
            if row[0] == "response":
                status = int(record.reader.read(12)[9:])
            size = record.content_length
            expected = get("WARC-Type"), get("WARC-Target-URI"), get("WARC-Record-ID"), status
            if row[:4] != expected or row[5] != size:
                raise Different(f"{row[2]}: FastWARC와 다릅니다")
    return f"기록 {table.num_rows:,}개가 FastWARC와 같음"


CHECKS = {
    taxi: {
        "yellow.parquet": f"{TAXI}/trip-data/yellow_tripdata_2024-01.parquet",
        "zones.csv": f"{TAXI}/misc/taxi_zone_lookup.csv",
    },
    rides: {"fhvhv.parquet": f"{TAXI}/trip-data/fhvhv_tripdata_2024-01.parquet"},
    bikes: {"citibike/*.csv": "https://s3.amazonaws.com/tripdata/202401-citibike-tripdata.zip"},
    food: {
        "food.tsv": "https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz"
    },
    lidar: {"../lidar.laz": "https://github.com/PDAL/data/raw/main/autzen/autzen.laz"},
    seismic: {
        "../seismic.sgy": "https://s3.amazonaws.com/open.source.geoscience/open_data/stratton/"
        "segy/processed/Stratton3D_32bit.sgy"
    },
    genome: {
        "../dna.fastq.gz": "https://ftp.sra.ebi.ac.uk/vol1/fastq/SRR062/SRR062634/"
        "SRR062634_1.fastq.gz"
    },
    web: {"../web.warc.gz": "https://commoncrawl.org/get-started의 warc.gz 파일 하나"},
    speech: {"librispeech/**/*.flac": "https://www.openslr.org/resources/31/dev-clean-2.tar.gz"},
}


def main(names):
    known = {check.__name__ for check in CHECKS}
    if unknown := set(names) - known:
        sys.exit(f"없는 이름: {', '.join(sorted(unknown))}. 쓸 수 있는 이름: {', '.join(known)}")
    failed = 0
    if not has_gpu():
        print("GPU가 없어 CPU만 견줍니다")
    for check, files in CHECKS.items():
        name = check.__name__
        if names and name not in names:
            continue
        missing = [f"{file} ← {url}" for file, url in files.items() if not any(DATA.glob(file))]
        if missing:
            print(f"건너뜀 {name}: {DATA}에 {', '.join(missing)}", flush=True)
            # 이름을 적어 부탁한 것을 못 했으면 성공이 아니다.
            failed += name in names
            continue
        began = time.monotonic()
        with tempfile.TemporaryDirectory() as folder:
            try:
                message = f"같음 {name}: {check(Path(folder))}"
            except Different as error:
                failed += 1
                message = f"다름 {name}: {error}"
            except ImportError as error:
                failed += 1
                message = (
                    f"못 함 {name}: {error.name}이 없습니다. uv run --group compare로 실행하세요"
                )
        print(f"{message} ({time.monotonic() - began:.0f}초)", flush=True)
    return failed


if __name__ == "__main__":
    sys.exit(bool(main(sys.argv[1:])))
