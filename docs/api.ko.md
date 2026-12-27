# API 참조

[English](api.md) | **한국어**

```python
import gpuprep as gpp
from gpuprep import col
```

- [파일 열기](#파일-열기)
- [표](#표): [보기](#보기), [행과 열](#행과-열), [묶기](#묶기), [순서와 고르기](#순서와-고르기),
  [합치기](#합치기), [저장](#저장)
- [식](#식): [만들기](#식-만들기), [연산자](#연산자), [빈 값과 자료형](#빈-값과-자료형), [수학](#수학),
  [글자](#글자), [날짜](#날짜), [목록과 배열](#목록과-배열), [그림과 소리](#그림과-소리),
  [바이트와 앞 행](#바이트와-앞-행), [집계](#집계)
- [오류](#오류)

표는 할 일의 목록입니다. `write()`, `to_arrow()`, `batches()`, `show()`를 부를 때 처리합니다. 모든 메서드는 새 표나 식을
돌려주고 원래 것은 바꾸지 않습니다. 형식별 규칙과 더 긴 예는 [사용 안내](guide.md)에 있습니다.

## 파일 열기

#### `read(path, *, chunk_size=None, **options)`

파일을 열어 [표](#표)를 돌려줍니다. 형식은 확장자로 정합니다.

```python
data = gpp.read("orders/*.csv", types={"zip": str})
```

| 인자 | 뜻 |
|---|---|
| `path` | 파일, 파일의 목록, `"logs/*.csv"` 같은 모양, 폴더입니다. 여러 파일은 하나의 표로 읽고, 열 이름이 모두 같아야 합니다. |
| `chunk_size` | 한 번에 읽을 바이트 수입니다. `"16MB"`처럼 적어도 됩니다. 속도와 메모리만 달라지고 결과는 같습니다. 적지 않으면 처리하면서 알맞은 크기를 찾고, 적으면 그대로 따릅니다. |
| `separator` | CSV와 TSV에만 씁니다. 칸을 나누는 글자입니다. |
| `types` | CSV, TSV, JSONL에만 씁니다. 열 이름마다 `int`, `float`, `str`, `bool`을 적은 dict입니다. JSONL은 `list[str]` 같은 목록도 됩니다. |
| `headers` | SEG-Y에만 씁니다. 열 이름마다 트레이스 헤더의 자리(1부터 세는 바이트 번호)를 적은 dict입니다. 예: `{"inline": 9}`. 2바이트 정수면 `(29, 2)`로 적습니다. |

| 형식 | 확장자 | 열 |
|---|---|---|
| Parquet, CSV, JSONL | `.parquet`, `.csv`, `.tsv`, `.jsonl`, `.ndjson`, `.json`(한 줄에 JSON 객체 하나) | 파일에 있는 열 |
| 그림 | `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.gif` | `path`, `width`, `height`, `image`. 파일 하나가 한 행입니다. |
| 소리 | `.wav`, `.flac`, `.mp3`, `.ogg`, `.opus` | `path`, `sample_rate`, `channels`, `seconds`, `audio`. 파일 하나가 한 행입니다. |
| 패킷 | `.pcap`, `.pcapng` | 패킷 하나가 한 행입니다. |
| 라이다 | `.las`, `.laz` | `x`, `y`, `z`, `intensity`, `classification` 등 파일의 점 모양에 있는 값. 점 하나가 한 행입니다. LAZ는 `gpuprep[lidar]`가 필요합니다. |
| 지진파 | `.sgy`, `.segy` | 트레이스 헤더와 `samples`(배열). 트레이스 하나가 한 행이고, 표본의 수가 모두 같아야 합니다. |
| 유전체 | `.fastq`, `.fq`, `.fastq.gz`, `.fq.gz` | `name`, `description`, `sequence`, `quality`, `mean_quality`. 서열 하나가 한 행입니다. |
| 웹 기록 | `.warc`, `.warc.gz` | `type`, `url`, `date`, `record_id`, `content_type`, `ip_address`, `payload_type`, `headers`, `http_status`, `http_content_type`, `http_headers`, `body`. 기록 하나가 한 행입니다. |

#### `help()`

파일을 여는 법과 전체 흐름을 보여줍니다.

## 표

`read()`가 돌려준 것의 메서드입니다.

### 보기

#### `Dataset.columns`

열 이름의 목록입니다.

#### `Dataset.show(rows=5)`

처음 몇 행을 화면에 보여줍니다.

#### `Dataset.head(rows=5)`

앞의 몇 행만 남깁니다. 다 찾으면 더 읽지 않습니다.

#### `Dataset.help(column=None)`

이 표의 열 이름을 넣은, 바로 실행할 수 있는 예를 보여줍니다. 열을 적으면 그 열에 맞는 예를 보여줍니다.

### 행과 열

#### `Dataset.filter(condition)`

조건이 참인 행만 남깁니다. 결과가 빈 값인 행도 빠집니다.

```python
data.filter((col("price") > 0) & ~col("name").is_null())
```

#### `Dataset.select(*names, **exprs)`

이 열들만 남깁니다. `이름=식`으로 새 열을 만듭니다. 식에서 따옴표만 쓴 글자는 열 이름이 아니라 글자 값이므로,
`x="a"`가 아니라 `x=col("a")`로 적습니다.

```python
data.select("name", total=col("price") * col("count"))
```

#### `Dataset.with_columns(**exprs)`

나머지 열은 두고 열을 더하거나 바꿉니다. 식 안의 집계는 표 전체의 값이고, 그만큼 입력을 한 번 더 읽습니다.

```python
data.with_columns(x=(col("x") - col("x").mean()) / col("x").std())
```

#### `Dataset.drop(*names)`

열을 뺍니다.

#### `Dataset.rename(names)`

열 이름을 바꿉니다. `rename({"옛 이름": "새 이름"})`처럼 씁니다.

#### `Dataset.drop_nulls(*columns)`

이 열 중 하나라도 빈 값인 행을 뺍니다. 적지 않으면 모든 열을 봅니다.

#### `Dataset.drop_duplicates(*columns)`

이 열들의 값이 모두 같은 행 중 첫 행만 남깁니다. 적지 않으면 모든 열을 봅니다. 빈 값끼리는 같은 값입니다.

#### `Dataset.explode(column)`

목록의 항목마다 한 행으로 펼치고, 나머지 열은 되풀이합니다. 비었거나 빈 값인 목록도 빈 값으로 한 행이 남습니다.

#### `Dataset.blocks(column, length, *, between=None)`

`column`의 정수 목록을 행을 넘어 이어서 `length`개씩의 배열로 자릅니다. 결과에는 이 열만 남습니다. `between`은 글의 끝을
나타내는 토큰처럼 행 사이에 넣을 정수입니다. 마지막에 남는 값은 버립니다. 빈 값인 목록은
먼저 `drop_nulls()`로 빼세요. 목록 안에 빈 값인 항목이 있어도 오류입니다.

```python
data.select(ids=col("text").tokenize("tokenizer.json")).blocks("ids", 1024, between=0)
```

### 묶기

#### `Dataset.group_by(*keys)`

이 열들의 값이 같은 행끼리 묶습니다. 이어서 `agg()`를 부르면 그룹마다 한 행이 됩니다.

```python
data.group_by("city").agg(orders=gpp.count(), sales=col("price").sum())
```

#### `Dataset.agg(**exprs)`

표 전체를 한 행으로 줄입니다. [집계](#집계)를 보세요.

### 순서와 고르기

#### `Dataset.sort(*keys, descending=False)`

이 열들로 정렬합니다. `descending`은 `True`이거나, 큰 것부터 세울 열의 목록입니다. 값이 같은 행은 원래 순서를 지키고,
빈 값은 언제나 맨 뒤에 옵니다.

#### `Dataset.shuffle(seed=0)`

모든 행을 섞습니다. `seed`가 같으면 순서도 같습니다.

#### `Dataset.sample(fraction, seed=0)`

행을 이 비율쯤 무작위로 고릅니다. 순서는 그대로입니다.

#### `Dataset.split(*fractions, seed=0, by=None)`

행을 겹치지 않는 표들로 무작위로 나눕니다. 나머지가 마지막 표입니다.

```python
train, valid, test = data.split(0.8, 0.1)
```

`by="user"`면 `user`가 같은 행은 언제나 같은 표에 들어갑니다.

### 합치기

#### `Dataset.join(other, on, how='inner')`

`on`의 값이 같은 `other`의 행을 찾아 그 열들을 붙입니다. `on`은 열 이름이나 이름의 목록입니다. `how="inner"`는 짝이 없는
행을 빼고, `"left"`는 빈 값으로 남깁니다. 짝이 여럿이면 행도 여럿이 됩니다. `other`가 작은 쪽일 때 더 빠릅니다.

#### `Dataset.concat(*others)`

다른 표의 행을 뒤에 붙입니다. 열 이름은 같아야 하고 순서는 달라도 됩니다.

#### `Dataset.encode(*columns)`

글자를 번호로 바꿉니다. 번호는 값의 순서대로 0부터입니다. 빈 값은 그대로 둡니다.

#### `Dataset.categories(column)`

열의 값마다 한 행을 만들고, `encode()`의 번호를 `열이름_code`에 둡니다. 저장해 두면 다른 데이터에도 `join()`으로 같은 번호를
붙일 수 있습니다.

### 저장

#### `Dataset.write(path, *, progress=True, overwrite=False, device='auto', ram=None, vram=None, resume=True)`

전체를 처리해 `.parquet`, `.csv`, `.jsonl`(`.ndjson`)로 저장합니다.

| 인자 | 뜻 |
|---|---|
| `progress` | 진행 화면을 보여줍니다. 막대 아래에는 읽기, 처리, 저장의 지금 처리량이 나오고, 속도를 맞추는 동안에는 `Optimizing...`이 붙습니다. |
| `overwrite` | 이미 있는 파일을 덮어씁니다. 아니면 파일이 있을 때 오류입니다. |
| `device` | `"cpu"`, `"gpu"`, `"auto"`입니다. 결과는 같습니다. `"auto"`는 GPU가 있으면 쓰되, 작은 파일이나 소리처럼 CPU가 더 빠른 일은 CPU로 합니다. |
| `ram`, `vram` | `"4GB"`처럼 적는 메모리 목표입니다. 기본은 비어 있는 RAM의 절반과 비어 있는 VRAM까지입니다. RAM에 다 못 두는 행은 `path` 옆의 임시 파일에 둡니다. |
| `resume` | 중간에 끊기면 한 데까지 `<path>.partial`에 남기고, 같은 코드를 다시 실행하면 이어서 합니다. |

![write()의 진행 화면](images/run.gif)

#### `Dataset.to_arrow(*, progress=True, device='auto', ram=None, vram=None)`

파일 대신 `pyarrow.Table`로 돌려줍니다. 결과가 메모리에 다 들어가야 합니다.

#### `Dataset.batches(size, *, drop_last=False, shuffle=None, epochs=1)`

`size`행씩 NumPy 배열의 dict로 꺼냅니다. CPU로 합니다. `drop_last=True`면 `size`보다 적은 마지막 것은 버립니다.

```python
for batch in gpp.read("train.parquet").batches(256):
    images = batch["image"]
```

`shuffle`에 seed를 주면 섞어서 줍니다. `epochs`는 데이터를 처음부터 끝까지 몇 번 볼지이고, 볼 때마다 새로 섞습니다. 다음
순서는 지금 것을 꺼내 가는 동안 미리 준비합니다.

```python
for batch in gpp.read("train.parquet").batches(256, shuffle=0, epochs=10):
    images = batch["image"]
```

## 식

### 식 만들기

#### `col(name)`

이 이름의 열입니다.

#### `when(condition, then, otherwise=None)`

조건이 참이면 `then`, 아니면 `otherwise`입니다. `otherwise`가 없으면 빈 값입니다.

#### `array(*values)`

여러 값을 행마다 목록 하나로 묶습니다. 정수와 소수가 섞이면 모두 소수가 됩니다.

#### `object(parts=None, /, **named)`

여러 값을 행마다 객체 하나로 묶습니다. 파이썬의 이름으로 쓸 수 없는 키는 dict로 적습니다.

```python
gpp.array(
    gpp.object(role="user", content=col("question")),
    gpp.object(role="assistant", content=col("answer")),
)
```

#### `row_number()`

몇 번째 행인지입니다. 0부터 세고, `filter()` 뒤에서는 남은 행만 셉니다.

#### `random(seed=0, *columns)`

0 이상 1 미만의 무작위 수입니다. `seed`가 같으면 언제나 같습니다. `columns`를 적으면 그 값이 같은 행은 같은 수를 받습니다.

### 연산자

| 연산자 | 뜻 |
|---|---|
| `+` `-` `*` `/` | 사칙연산입니다. `+`는 글자도 잇습니다. `/`의 결과는 언제나 소수입니다. 정수가 넘치면 오류입니다. |
| `%` | 나머지입니다. 파이썬처럼 나누는 수의 부호를 따릅니다. 정수의 `x % 0`은 빈 값입니다. |
| `**` | 거듭제곱입니다. 지수가 0 이상의 정수 상수일 때만 정수가 정수로 남습니다. |
| `==` `!=` `<` `<=` `>` `>=` | 비교 |
| `&` `\|` `~` | 그리고, 또는, 아님. 비교마다 괄호를 칩니다. |
| `x[0]` `x[-1]` `x[:3]` | 목록이나 글자의 한 항목이나 일부 |
| `x["키"]` | 객체의 값. 글자로 둔 JSON에서 꺼내면 결과는 언제나 글자입니다. |

한쪽이 빈 값이면 사칙연산과 비교의 결과도 빈 값입니다.

### 빈 값과 자료형

#### `Expr.is_null()`

빈 값인지입니다.

#### `Expr.is_nan()`

0/0처럼 답이 없는 계산의 결과(NaN)인지입니다. NaN은 빈 값이 아닙니다.

#### `Expr.fill_null(value)`

빈 값을 값이나 식으로 채웁니다.

#### `Expr.between(low, high)`

`low` 이상 `high` 이하인지입니다.

#### `Expr.is_in(values)`

이 값들 중 하나인지입니다.

#### `Expr.hash(buckets, seed=0)`

0부터 `buckets - 1`까지의 번호로 바꿉니다. 같은 값은 언제나 같은 번호이고, 다른 값이 같은 번호를 받을 수도 있습니다.

#### `Expr.to_int(bits=64)`

8, 16, 32, 64비트 정수로 바꿉니다. 소수점 아래는 버립니다. 글자에 적힌 수도 읽습니다. 빈칸과 `NA`는 빈 값이 되고, 못 읽는
값은 오류입니다.

#### `Expr.to_float(bits=64)`

소수로 바꿉니다. 학습에는 대개 `to_float(32)`면 충분합니다. 글자는 `to_int()`처럼 읽습니다.

#### `Expr.to_text()`

숫자, 참/거짓, 날짜를 글자로 바꿉니다. 바이트는 UTF-8로 읽고, UTF-8이 아닌 행은 빈 값이 됩니다.

### 수학

| 메서드 | 뜻 |
|---|---|
| `Expr.abs()` | 절댓값 |
| `Expr.sqrt()` | 제곱근. 음수면 NaN입니다. |
| `Expr.log()`, `Expr.log2()`, `Expr.log10()` | 로그. 0이면 `-inf`, 음수면 NaN입니다. |
| `Expr.log1p()` | 1 + x의 로그 |
| `Expr.exp()` | e의 x제곱 |
| `Expr.sin()`, `Expr.cos()` | 사인, 코사인. 각도는 라디안입니다. |
| `Expr.floor()`, `Expr.ceil()` | 내림, 올림. 소수는 소수로 남습니다. |

#### `Expr.round(digits=0)`

소수점 아래 이 자리까지 반올림합니다. 한가운데면 NumPy처럼 짝수 쪽으로 갑니다.

#### `Expr.clip(low=None, high=None)`

값을 범위 안으로 맞춥니다. 경계에는 식도 쓸 수 있습니다.

### 글자

`regex=True`면 파이썬의 `re`와 같은 정규식을 씁니다. 앞뒤 보기와 되돌아 참조는 쓸 수 없습니다.

#### `Expr.contains(text, *, regex=False)`

이 글자가 들어 있는지입니다. 목록 열에서는 같은 항목이 있는지 봅니다.

#### `Expr.starts_with(text)`

이 글자로 시작하는지입니다.

#### `Expr.ends_with(text)`

이 글자로 끝나는지입니다.

#### `Expr.find(pattern, *, regex=False)`

처음 맞는 글자입니다. 없으면 빈 값입니다.

#### `Expr.replace(old, new, *, regex=False)`

맞는 것을 모두 `new`로 바꿉니다. `new`는 적힌 그대로 들어갑니다.

#### `Expr.split(separator)`

글자를 나눠 목록으로 만듭니다.

#### `Expr.lower()`

소문자로 바꿉니다.

#### `Expr.upper()`

대문자로 바꿉니다.

#### `Expr.strip()`

앞뒤의 빈칸과 줄바꿈을 지웁니다.

#### `Expr.length()`

글자 수입니다. 목록 열에서는 항목 수입니다.

#### `Expr.tokenize(tokenizer, *, special_tokens=True)`

토큰 번호의 목록입니다. `tokenizer`는 `tokenizer.json`의 경로나 Hugging Face 모델 이름입니다. 자르거나 채우지 않으므로
`[:n]`이나 `pad()`를 씁니다. CPU로 하고, 추가 설치 `text`가 필요합니다.

### 날짜

#### `Expr.to_datetime(format=None, *, unit=None)`

글자나 숫자를 시각으로 바꿉니다. `format`이 없으면 `2024-01-31`, `2024-01-31T09:30:00.123` 같은 모양을 읽습니다. `format`은
파이썬의 `strptime`처럼 적습니다. 1970년부터 센 수면 `unit`에 `"s"`, `"ms"`, `"us"`, `"ns"` 중 하나를 적습니다. 빈칸과 `NA`는
빈 값이 되고, 못 읽는 값은 오류입니다.

```python
col("date").to_datetime("%m/%d/%Y")
```

| 메서드 | 뜻 |
|---|---|
| `Expr.date()` | 시각에서 날짜만 |
| `Expr.year()`, `Expr.month()`, `Expr.day()` | 연도, 월(1~12), 일(1~31) |
| `Expr.weekday()` | 요일. 월요일이 0입니다. |
| `Expr.hour()`, `Expr.minute()`, `Expr.second()` | 시(0~23), 분, 초 |

### 목록과 배열

항목, 일부, 키를 꺼내는 법은 [연산자](#연산자)에, `contains()`와 `length()`는 [글자](#글자)에 있습니다.

#### `Expr.join(separator)`

글자 목록을 이어 글자 하나로 만듭니다. 빈 값인 항목은 건너뜁니다.

#### `Expr.pad(length, value=0)`

숫자 목록을 모두 같은 길이의 배열로 맞춥니다. 짧으면 뒤를 `value`로 채우고, 길면 자릅니다.

### 그림과 소리

풀 수 없는 파일은 오류입니다. `skip_broken=True`면 빈 값으로 둡니다.

#### `Expr.resize(width, height, *, crop=False, skip_broken=False)`

그림을 풀어 `(세로, 가로, 3)` 모양의 0~255 RGB 배열로 만듭니다. 비율이 다르면 늘이거나 줄여 맞춥니다. `crop=True`면 비율을
지키고 넘치는 양쪽을 자릅니다.

```python
gpp.read("photos/**/*.jpg").select("path", x=col("image").resize(224, 224))
```

#### `Expr.resample(rate, *, seconds=None, skip_broken=False)`

소리를 풀어 1초에 `rate`개의 float32로 만들고, 채널을 하나로 합칩니다. `seconds`를 적으면 길이가 모두 같은 배열이 됩니다. 긴
소리는 자르고 짧은 소리는 0으로 채웁니다. 적지 않으면 목록입니다.

#### `Expr.mel(bands=80, *, window=None, step=None, rate=None)`

길이를 맞춘 소리를 로그 멜 스펙트로그램으로 바꿉니다. `(구간, bands)` 모양의 float32 배열입니다. `window`와 `step`은 표본의
수이고 기본은 25ms와 10ms입니다. `rate`는 `resample()`에 바로 잇지 않고 저장해 둔 열에 쓸 때만 필요합니다.

```python
col("audio").resample(16000, seconds=5).mel(80)
```

### 바이트와 앞 행

#### `Expr.size()`

바이트 수입니다.

#### `Expr.uint(at, size=1, *, order='big')`

`at` 자리부터 `size`바이트를 부호 없는 정수로 읽습니다. 데이터가 짧으면 빈 값입니다. `order`는 `"big"`이나 `"little"`입니다.

#### `Expr.previous(*keys)`

`keys`가 같은 바로 앞 행의 값입니다. 첫 행이면 빈 값입니다.

#### `Expr.latest(*keys)`

`keys`가 같은 행 중 이 행까지 나온, 빈 값이 아닌 가장 최근 값입니다.

### 집계

`agg()` 안에서는 그룹마다 한 값이고, `with_columns()`, `select()`, `filter()`에서는 표 전체의 값입니다. 따로 적지 않았으면 빈 값은
빼고 계산합니다.

| 메서드 | 뜻 |
|---|---|
| `count()` | 행의 수. `gpp.count()`로 씁니다. |
| `Expr.sum()`, `Expr.mean()` | 합계, 평균 |
| `Expr.min()`, `Expr.max()` | 가장 작은 값, 가장 큰 값 |
| `Expr.std()`, `Expr.var()` | 표본 표준편차와 분산(n − 1로 나눔). 값이 두 개보다 적으면 빈 값입니다. |
| `Expr.median()` | 가운데 값. 짝수 개면 가운데 두 값의 평균입니다. |
| `Expr.quantile(at)` | 0~1 중 이 자리의 값. NumPy처럼 사이를 나눕니다. |
| `Expr.n_unique()` | 서로 다른 값의 수 |
| `Expr.first()`, `Expr.last()` | 첫 행이나 마지막 행의 값. 빈 값이면 빈 값입니다. |
| `Expr.list()` | 모든 값을 행 순서대로 모은 목록. 빈 값도 들어갑니다. |

## 오류

모든 오류는 `GPUPrepError`를 물려받습니다. 무엇이 잘못됐고 어떻게 고치는지 알려줍니다.

| 오류 | 언제 |
|---|---|
| `ExpressionError` | 식을 잘못 썼거나 자료형이 맞지 않음 |
| `UnknownColumnError` | 없는 열을 가리킴 |
| `OptionError` | 설정을 잘못 적음. `ValueError`이기도 합니다. |
| `FileFormatError` | 지원하지 않는 형식이거나 파일이 손상됨 |
| `MissingFileError` | 읽을 파일이 없음. `FileNotFoundError`이기도 합니다. |
| `GpuError` | GPU를 쓸 수 없거나 GPU 메모리가 모자람 |
| `TruncatedFileWarning` | 경고입니다. 파일이 레코드 중간에서 끝났고, 온전한 레코드까지는 모두 읽었습니다. |
