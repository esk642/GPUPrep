# 사용 안내

README의 빠른 시작 다음에 읽는 문서입니다. 함수 하나의 설명은 파이썬에서 `help(data.join)`처럼 봅니다.

## 기본

여러 행을 묶어 계산합니다.

```python
(
    gpp.read("orders.parquet")
    .group_by("city")
    .agg(orders=gpp.count(), sales=col("price").sum(), highest=col("price").max())
    .write("by_city.csv")
)
```

학습 전에 값의 크기를 맞추는 일도 한 줄입니다. 평균과 표준편차는 표 전체에서 구합니다. 그래서 파일을 한 번 더
읽습니다.

```python
price = col("price")
data.with_columns(price=(price - price.mean()) / price.std()).write("scaled.parquet")
```

| 하고 싶은 일 | 쓰는 것 |
|---|---|
| 내 데이터로 할 수 있는 일 보기 | `data.help()`, 열 하나는 `data.help("열")` |
| 나뉜 파일을 한 번에 읽기 | `read("폴더")`, `read("폴더/*.csv")`, `read([파일, 파일])` |
| 어떤 열이 있는지 보기 | `data.columns` |
| 행 고르기 | `filter(조건)` |
| 필요한 열만 남기기 | `select("열", 새이름=식)` |
| 열 추가하거나 바꾸기 | `with_columns(이름=식)` |
| 조건에 따라 값 고르기 | `when(조건, 값, 아니면)` (셋째를 빼면 빈 값) |
| 로그와 지수 | `.log()`, `.log2()`, `.log10()`, 0이 있는 열은 `.log1p()`, 되돌리기는 `.exp()` |
| 절댓값, 제곱근 | `.abs()`, `.sqrt()` |
| 거듭제곱 | `x ** 2`, `x ** 0.5` |
| 나눈 나머지 | `col("id") % 10` |
| 사인, 코사인 | `.sin()`, `.cos()` (각도는 라디안) |
| 반올림, 내림, 올림 | `.round(2)`, `.floor()`, `.ceil()` |
| 범위 밖의 값을 경계로 누르기 | `.clip(0, 100)`, 한쪽만은 `.clip(high=100)` |
| 글자에서 찾기 | `.contains("광고")`, `.starts_with("http")`, `.ends_with(".kr")` |
| 글자 다듬기 | `.lower()`, `.upper()`, `.strip()`, `.replace("찾을 것", "바꿀 것")` |
| 글자 수 | `.length()` (바이트 수는 `.size()`) |
| 같은 행이 여럿이면 첫 행만 남기기 | `drop_duplicates("열", ...)`, 적지 않으면 모든 열이 같은 행 |
| 글자를 학습용 번호로 바꾸기 | `encode("열", ...)`, 값과 번호의 표는 `categories("열")` |
| 목록에서 꺼내기, 자르기, 세기 | `col("tags")[0]`, `[-1]`, `[:3]`, `.length()`, `.contains("food")` |
| 객체의 키 꺼내기 | `col("meta")["name"]`, 대화의 마지막 말은 `col("messages")[-1]["content"]` |
| 목록의 항목마다 한 행으로 | `explode("tags")` |
| 글자를 목록으로, 목록을 글자로 | `.split(",")`, `.join(", ")` |
| 여러 열을 배열 하나로 묶기 | `gpp.array(col("x"), col("y"))` |
| 여러 열을 객체 하나로 묶기 | `gpp.object(role="user", content=col("question"))` |
| 글자로 적힌 숫자 읽기 | `.to_int()`, `.to_float()` |
| 글자로 적힌 날짜 읽기 | `col("열").to_datetime()`, 모양이 다르면 `.to_datetime("%m/%d/%Y")` |
| 시각에서 꺼내기 | `.date()`, `.year()`, `.month()`, `.day()`, `.weekday()`, `.hour()`, `.minute()`, `.second()` |
| 두 시각의 차이 | `끝 - 시작` (초 단위 숫자) |
| 그림을 풀어 크기 맞추기 | `col("image").resize(224, 224)`, 비율을 지키려면 `crop=True` |
| 소리를 풀어 표본 수와 길이 맞추기 | `col("audio").resample(16000, seconds=5)` |
| 소리를 멜 스펙트로그램으로 | `col("audio").resample(16000, seconds=5).mel(80)` |
| 바이트에서 숫자 읽기 | `col("payload").uint(위치, 크기)`, 길이는 `.size()` |
| 같은 고객, 같은 연결의 앞 행 보기 | `식.previous("열", ...)`, 가장 최근 값은 `식.latest("열", ...)` |
| 묶어서 계산하기 | `group_by(...).agg(이름=식)` |
| 표 전체의 값 구하기 | `agg(평균=col("열").mean())`. 식 안에 바로 쓸 수도 있습니다 |
| 정렬하기 | `sort("열", ...)`, 큰 것부터는 `descending=True` |
| 다른 표의 열 붙이기 | `join(다른표, on="기준 열")` |
| 저장하기 | `write("이름.parquet")`, `.jsonl`, `.csv` |

- 조건은 `&`, `|`, `~`로 잇고 각각 괄호를 칩니다: `(col("a") > 1) & (col("b") == 2)`
- 정수끼리의 `&`, `|`는 비트 연산입니다: `(col("flags") & 0x02) != 0`
- 정수와 소수를 섞어 계산하거나 견주면 정수를 소수로 바꿉니다. 9,007조(2^53)보다 큰 정수는 이때 끝자리가 반올림됩니다.
- 0의 로그는 `-inf`이고, 음수의 로그와 제곱근은 `NaN`입니다. 멈추지 않으니 학습에 쓰기 전에 `filter`나 `clip`으로
  정리합니다. 로그, 지수, 거듭제곱, 사인의 값은 NumPy와 마지막 자리 하나가 다를 수 있습니다.
- 시각처럼 돌고 도는 값은 원 위의 위치로 바꾸면 23시와 0시가 가까워집니다. `angle = col("time").hour() * 2 * math.pi / 24`로
  두고 `angle.sin()`과 `angle.cos()` 두 열을 만듭니다.
- `%`는 파이썬처럼 나누는 수의 부호를 따릅니다: `-1 % 10`은 9. 정수를 0으로 나눈 나머지는 빈 값이고, 소수면 `NaN`입니다.
- 정수의 거듭제곱은 지수가 `x ** 2`처럼 0 이상의 정수 상수일 때 정수로 남고, 64비트를 넘으면 멈춥니다. 지수가 음수, 소수,
  열이면 결과는 소수입니다. 큰 수를 거듭제곱할 때는 `(x * 1.0) ** 3`처럼 소수로 바꿉니다.
- `round()`는 NumPy, pandas처럼 한가운데면 짝수 쪽으로 갑니다. 0.5는 0, 1.5와 2.5는 2입니다.
- `clip()`의 경계에는 식도 쓸 수 있습니다: `x.clip(high=x.mean() + 3 * x.std())`
- 집계는 `gpp.count()`, `.sum()`, `.mean()`, `.std()`, `.var()`, `.min()`, `.max()`, `.first()`, `.last()`, `.list()`,
  `.n_unique()`, `.median()`, `.quantile(0.9)`가 있습니다.
- GPU를 쓸 수 있으면 자동으로 씁니다. 다만 GPU는 켜는 데 시간이 걸려서 작은 파일(처음 256MB까지)은
  CPU로 처리합니다. `write(..., device="gpu")`나 `"cpu"`로 직접 정할 수도 있습니다.
- 메모리는 비어 있는 만큼 알아서 씁니다. 덜 쓰게 하려면 `write(..., ram="4GB", vram="4GB")`처럼 상한을
  정합니다. 결과는 같습니다.
- 이미 있는 파일은 `write(..., overwrite=True)`일 때만 덮어씁니다.
- 끝까지 성공해야 결과 파일이 생깁니다. 오래 걸리는 일이 중간에 끊기면 이어서 할 수 있습니다(아래
  "중단된 일 이어 하기").

날짜도 그대로 다룹니다. 요일과 시간대마다 이용 시간이 얼마나 되는지는 이렇게 구합니다.

```python
start, end = col("started_at").to_datetime(), col("ended_at").to_datetime()
(
    gpp.read("trips/*.csv")
    .with_columns(seconds=end - start, weekday=start.weekday(), hour=start.hour())
    .group_by("weekday", "hour")
    .agg(trips=gpp.count(), mean=col("seconds").mean())
    .write("by_hour.parquet")
)
```

- `to_datetime()`은 `2024-01-31`, `2024-01-31 09:30`, `2024-01-31T09:30:00.123` 같은 모양을 읽습니다. 다른
  모양은 파이썬의 `strptime`처럼 적습니다. 쓸 수 있는 것은 `%Y %y %m %d %H %I %M %S %f %p %b %z`입니다.
- 빈칸과 `NA`는 빈 값이 되고, 못 읽는 값이나 없는 날짜가 나오면 그 값을 알려주고 멈춥니다. 날짜 대신 쓴
  값은 먼저 비웁니다: `when(col("d") != "0000-00-00", col("d")).to_datetime()`
- `%z`로 시간대까지 읽으면 UTC로 맞춥니다. `hour()`와 `date()`도 UTC 기준입니다.
- 요일은 월요일이 0, 일요일이 6입니다.

학습에 쓸 글을 다듬는 일도 됩니다. 태그와 이어진 빈칸을 지우고, 광고와 짧은 글과 되풀이된 글을 빼고,
지역을 번호로 바꿉니다.

```python
text = col("review").replace("<[^>]+>", " ", regex=True).replace(r"\s+", " ", regex=True)
(
    gpp.read("reviews/*.csv")
    .select("city", review=text.strip().lower())
    .filter(~col("review").contains("광고|협찬", regex=True) & (col("review").length() >= 10))
    .drop_duplicates("review")
    .encode("city")
    .write("clean.parquet")
)
```

- `regex=True`의 규칙은 파이썬의 `re`와 같습니다. `\b`, `(?=...)`, `\1`, `(?i)`는 쓸 수 없고, 만나면 알려줍니다.
  바꿔 넣을 글자는 적힌 그대로 들어갑니다.
- 바꾸기에서 `a*`처럼 빈 글자에도 맞는 정규식은 받지 않습니다. `a+`처럼 적습니다.
- `lower()`와 `upper()`는 글자 하나를 글자 하나로 바꿉니다. 그래서 `ß`의 대문자처럼 두 글자가 되는 드문
  글자는 파이썬과 다릅니다.
- `encode()`의 번호는 값의 순서대로 0부터이고, 빈 값은 비워 둡니다. CSV 글자 열의 빈칸은 빈 값이 아니라
  길이가 0인 글자라서 번호를 받습니다. 새 데이터에도 같은 번호를 쓰려면
  `data.categories("city").write("cities.parquet")`로 저장해 두었다가
  `new.join(gpp.read("cities.parquet"), on="city", how="left")`로 붙입니다. 번호는 `city_code` 열에 있고, 처음 보는
  값은 빈 값입니다.

칸 하나에 목록이 들어갈 수 있습니다. 대화로 된 학습 데이터에서 봇의 마지막 답만 뽑고, 태그마다 몇 번
나오는지 셉니다.

```python
last = col("messages")[-1]
chats = gpp.read("chats/*.jsonl")
chats.filter(last["role"] == "assistant").select("id", answer=last["content"]).write(
    "answers.parquet"
)
chats.explode("tags").group_by("tags").agg(rows=gpp.count()).write("tags.parquet")
```

- 순서는 파이썬처럼 0부터이고 음수는 뒤에서부터입니다. 그만큼 길지 않거나 없는 키면 빈 값입니다.
- `explode()`는 비어 있는 목록도 한 행을 남기고 그 자리를 비워 둡니다. 원래 행이 말없이 사라지지 않습니다.
- `join()`은 빈 값인 항목을 건너뜁니다. `contains()`는 목록에서는 항목과 통째로 같은지 봅니다.
- 글자 열에 JSON 객체가 적혀 있으면(JSONL의 객체 등) 키로 바로 꺼낼 수 있습니다. 이때 결과는 언제나 글자라서
  숫자는 `col("meta")["age"].to_int()`처럼 바꿉니다. `{`로 시작하는데 문법이 틀린 글이 있으면 멈춥니다.
- 목록과 객체 열로는 정렬하거나 묶거나 합칠 수 없습니다. `explode()`로 펼치거나 항목을 꺼내 쓰면 됩니다.
  CSV의 칸에는 담을 수 없어서 `.join()`으로 잇거나 JSONL이나 Parquet으로 저장합니다.

사진 폴더를 학습용 배열로 바꿔 둡니다. 사진 한 장이 한 행입니다.

```python
(
    gpp.read("photos/**/*.jpg")
    .select(label=col("path").split("/")[-2], image=col("image").resize(224, 224, crop=True))
    .encode("label")
    .write("train.parquet")
)
```

학습할 때는 압축된 사진을 다시 풀지 않고 배열로 바로 읽습니다.

```python
import pyarrow.parquet as pq
import gpuprep  # 배열 열의 크기를 알아보게 합니다

for batch in pq.ParquetFile("train.parquet").iter_batches(256):
    images = batch["image"].to_numpy()  # (256, 224, 224, 3), 0~255의 정수
```

같은 고객의 바로 앞 주문 금액도 한 줄입니다. 앞 주문이 파일의 훨씬 앞에 있어도 됩니다.

```python
data.with_columns(before=col("price").previous("customer"))
```

다른 표를 붙이고 정렬하는 것도 됩니다. 붙일 표에도 `filter`나 `group_by`를 먼저 쓸 수 있습니다.

```python
customers = gpp.read("customers.csv").select("customer", "age")
(
    gpp.read("orders.csv")
    .join(customers, on="customer", how="left")
    .sort("city", "price", descending=["price"])
    .write("sorted.parquet")
)
```

- `sort`는 값이 같은 행의 원래 순서를 지키고, 빈 값을 항상 맨 뒤에 둡니다. 데이터가 메모리보다 크면
  결과를 저장할 폴더에 임시 파일을 만들었다가 지웁니다.
- `join`은 짝이 없는 행을 뺍니다. `how="left"`면 남기고 붙인 열을 비워 둡니다. 결과는 원래 행의
  순서이고, 짝이 여럿이면 행이 그만큼 늘어납니다. 빈 값끼리는 짝이 되지 않습니다.
- 큰 표에서 시작해 작은 표를 붙이는 쪽이 빠릅니다. `join`에 넣는 표가 메모리에 들어가면 원래 표는 흘려
  보내기만 하면 되지만, 안 들어가면 양쪽 다 임시 파일을 거칩니다.

## 학습 데이터 만들기

글을 토큰 번호로 바꾸고, 행을 넘어 이어 붙여 같은 길이로 자릅니다. 사전 학습 데이터를 만드는 흔한 순서입니다.

```python
tokens = col("text").tokenize("tokenizer.json", special_tokens=False)
(
    gpp.read("corpus/*.jsonl")
    .select(tokens=tokens)
    .blocks("tokens", 2048, between=0)
    .write("blocks.parquet")
)
```

- `tokenize()`는 `pip install "gpuprep[text]"`로 Hugging Face tokenizers를 함께 설치해야 하고, 파이썬 3.11 이상이 필요합니다.
  `tokenizer`에는 `tokenizer.json`의 경로나 Hugging Face의 모델 이름을 적습니다. 결과는 int32 목록입니다. CPU에서 합니다.
- `blocks(열, 길이, between=번호)`는 행 사이에 `between`을 넣고 이어 붙여 `길이`개씩 자릅니다. 남는 끝은 버리고, 결과는 그 열
  하나입니다. 청크를 어떻게 나누든 같은 블록이 나옵니다.
- 글에서 처음 맞는 부분만 꺼낼 때는 `col("text").find(r"[0-9]+", regex=True)`입니다. 없으면 빈 값입니다.

나누고 섞는 것도 저장 전에 합니다.

```python
train, test = gpp.read("data.parquet").shuffle(seed=1).split(0.9)
train.write("train.parquet")
test.write("test.parquet")
```

- `split(0.9)`는 겹치지 않는 두 표입니다. 같은 사용자의 행이 양쪽에 섞이지 않게 하려면 `split(0.9, by="user")`입니다.
- 저장한 파일은 `gpp.read("train.parquet").batches(256)`으로 256행씩 NumPy 배열의 dict로 꺼낼 수 있습니다.
  `batches(256, shuffle=0, epochs=10)`이면 열 번 보면서 볼 때마다 새로 섞습니다.

## 형식별 안내

### 나뉜 파일

- 목록은 적은 순서대로, 폴더와 `*`는 이름 순서대로 이어 읽습니다. `part2`가 `part10`보다 앞입니다.
- 폴더는 바로 아래의 파일만 읽습니다. 안쪽 폴더까지는 `"폴더/**/*.parquet"`처럼 적습니다.
- 열 이름은 모든 파일이 같아야 하고(JSONL은 달라도 됨) 순서는 달라도 됩니다. 정수인 파일과 소수인 파일이 섞이면 소수로 읽습니다.
- 8MB보다 작은 파일은 GPU를 쓸 때도 해석은 CPU가 하고, 그 뒤의 계산을 GPU가 합니다.

### CSV

- 첫 줄은 열 이름이어야 하고, 글자는 UTF-8이어야 합니다.
- 자료형은 앞부분 1MB와 뒤쪽 여덟 군데를 조금씩 보고 정수, 소수, 참/거짓, 글자 중에서 정합니다. 날짜는
  글자로 두니 `to_datetime()`으로 바꿉니다. `00123` 같은 우편번호나 19자리가 넘는 긴 번호도 숫자로 바꾸면 값이 달라져서 글자로 둡니다.
- 직접 정할 수도 있습니다: `gpp.read("a.csv", types={"price": float})`. 보지 못한 곳에서 자료형과 다른
  값이 나오면 멈추고, 어느 열의 어떤 값인지와 어떻게 적으면 되는지 알려줍니다.
- `4110.10`처럼 소수로 보이는 번호는 가격과 구별할 수 없어서 소수가 되고 끝의 0이 사라집니다. 번호로 쓰는
  열은 `types={"station_id": str}`로 정해 주세요.
- `.tsv`는 탭으로 나눕니다. 구분 글자가 다르면 `gpp.read("a.csv", separator=";")`처럼 적습니다.
- 숫자 열의 빈칸과 `NA`는 빈 값이 됩니다. 글자 열에서는 적힌 그대로 둡니다.

### JSONL

한 줄에 `{...}` 하나씩 적힌 파일입니다. 확장자는 `.jsonl`, `.ndjson`, `.json`을 받습니다.

- 키가 열 이름입니다. 줄에 없는 키와 `null`은 빈 값입니다. 문법은 파이썬의 `json`과 같습니다.
- 목록은 목록 열이 됩니다. 안에 든 것이 모두 정수면 정수 목록, 글자면 글자 목록입니다.
- 객체는 줄마다 키가 다를 수 있어서 적힌 그대로 글자로 두고, `col("열")["키"]`로 꺼냅니다. 객체의 목록은
  그런 글자의 목록입니다. 숫자와 글자가 섞인 열이나 목록도 글자가 됩니다.
- 열과 자료형은 앞부분 1MB와 뒤쪽 여덟 군데를 보고 정합니다. 거기서 못 본 키가 나중에 나오면 조용히 빼지
  않고 멈춰서 알려줍니다. `gpp.read("a.jsonl", types={"새 키": str})`로 열에 넣거나, `select()`로 쓸 열만 고르면
  됩니다. 자료형도 `types`로 정할 수 있고, 목록은 `types={"tags": list[str]}`처럼 적습니다.
- 나뉜 파일끼리는 키가 달라도 됩니다. 없는 쪽은 빈 값입니다.
- 이모지가 중간에 잘려 짝이 없는 `\ud83d`는 UTF-8로 적을 수 없어서, 알 수 없는 글자 표시(�)로 바꿉니다.
- 전체가 `[...]` 하나인 JSON 파일은 읽지 않습니다. JSONL로 바꾸는 명령을 알려줍니다.

`write("이름.jsonl")`로 저장할 수도 있습니다. 대화 데이터를 걸러서 같은 모양으로 내보내는 일은 이렇게 합니다.

```python
data = gpp.read("chats.jsonl")
data.filter(col("messages").length() >= 2).write("clean.jsonl")
```

질문과 답이 따로 있는 표는 `gpp.object()`와 `gpp.array()`로 묶어 대화로 만듭니다.

```python
data = gpp.read("qa.csv")
user = gpp.object(role="user", content=col("question"))
answer = gpp.object(role="assistant", content=col("answer"))
data.select(messages=gpp.array(user, answer)).write("chats.jsonl")
```

어떤 행에만 있는 말은 `gpp.when(조건, gpp.array(system, user, answer), gpp.array(user, answer))`처럼 고릅니다. 한 목록이나 한
열에 들어가는 객체는 키와 그 순서, 자료형이 같아야 합니다. 파이썬의 이름으로 쓸 수 없는 키는
`gpp.object({"top-k": col("k")})`처럼 적습니다.

- JSONL에서 읽은 객체는 다시 객체로 적습니다. `[0]`, `[:3]`, `explode()`, `sort()`, `join()`을 거쳐도 그대로입니다.
- `["키"]`로 꺼낸 값과 `.replace()` 등으로 고친 값은 글자로 적습니다. `{"a": 1}`처럼 생긴 글자도 글자로 남습니다.
- 한 열에 글자와 객체가 섞여 있었다면 온전한 객체나 목록 모양인 것만 객체로 적고, 숫자는 글자로 적습니다. 글자였는지
  숫자였는지는 읽을 때 이미 알 수 없습니다.
- 빈 값은 `null`입니다. JSON에는 `NaN`과 무한대가 없어서 이것도 `null`로 적습니다. 시각은 `"2024-01-31T09:30:00.000000"`
  같은 글자가 됩니다. 한글과 이모지는 `\uXXXX`로 바꾸지 않고 그대로 적습니다.
- 바이너리, 맵, 크기를 맞춘 그림과 소리 배열은 저장할 수 없습니다. Parquet으로 저장합니다.

### Parquet

- 필요한 열만 읽습니다.
- 목록과 객체(struct)도 읽고 저장합니다. 항목의 수를 정해 둔 목록(fixed size list)은 보통 목록이 됩니다.
- 십진수(decimal), 맵(map), 바이너리가 든 목록처럼 GPU에서 다룰 수 없는 열을 쓰면 전체를 CPU로 처리합니다.

### 그림 파일

파일 하나가 한 행이고 열은 `path`, `width`, `height`, `image`(파일의 바이트 그대로)입니다. JPEG, PNG, WebP, BMP,
GIF를 읽습니다.

- `resize(가로, 세로)`의 결과는 (세로, 가로, 3) 크기의 0~255 RGB 배열입니다. 흑백은 세 색에 같은 값을 넣고,
  투명도는 버리고, 돌려 보라고 적힌 휴대폰 사진은 바로 세웁니다. 움직이는 그림은 첫 장면만 씁니다.
- 비율이 다르면 늘이거나 줄여서 맞춥니다. `crop=True`면 비율을 지키고 넘치는 양쪽을 잘라 냅니다.
- 풀 수 없는 그림이 있으면 멈춥니다. `skip_broken=True`면 빈 값으로 두고 계속합니다. 한 색이 16비트 이상인
  그림은 아직 풀지 못합니다.
- 줄이는 계산은 Pillow의 `BILINEAR`입니다. 한꺼번에 줄인 것과는 값이 1까지 다를 수 있습니다. 목표보다 훨씬 큰
  JPEG은 Pillow의 `thumbnail()`처럼 작게 풀어서 조금 더 다릅니다.
- Parquet에 바이트로 든 그림에도 똑같이 씁니다. `{"bytes", "path"}` 객체로 들어 있으면
  `col("image")["bytes"].resize(224, 224)`입니다.
- 배열 열은 Parquet에만 저장할 수 있고, 정렬하거나 묶는 기준은 될 수 없습니다. 이 패키지를 불러오지 않고 읽으면
  바이트로 보입니다: `np.frombuffer(칸, np.uint8).reshape(224, 224, 3)`
- GPU는 흔한 JPEG을 직접 풉니다. PNG 같은 다른 형식, progressive JPEG, 아주 큰 사진은 CPU가 풀고 화면에
  `GPU + CPU`로 표시합니다. 결과는 같습니다.

### 소리 파일

파일 하나가 한 행이고 열은 `path`, `sample_rate`, `channels`, `seconds`(길이), `audio`(파일의 바이트 그대로)입니다.
WAV, FLAC, MP3, OGG(Vorbis, Opus)를 읽습니다.

```python
(
    gpp.read("speech/**/*.wav")
    .filter(col("seconds") >= 1)
    .select(
        "seconds", speaker=col("path").split("/")[-2], x=col("audio").resample(16000, seconds=5)
    )
    .write("speech.parquet")
)
```

- `resample(16000, seconds=5)`의 결과는 float32 80,000개짜리 배열이고, 가장 큰 소리가 -1과 1입니다. 긴 소리는
  앞부분만 쓰고, 짧은 소리는 뒤를 0으로 채웁니다. 어디까지가 소리인지는 `seconds` 열로 압니다.
- `seconds`를 적지 않으면 길이가 제각각인 목록이 됩니다.
- 스테레오는 평균을 내 하나로 합칩니다. MP3와 표본 수를 바꾼 소리는 -1과 1을 조금 넘을 수 있고, 자르지 않습니다.
- 표본 수를 바꾸는 계산은 torchaudio의 `kaiser_best` 설정과 같은 식입니다.
- 풀 수 없는 소리가 있으면 멈춥니다. `skip_broken=True`면 빈 값으로 두고 계속합니다. 중간에 끊긴 WAV, FLAC,
  MP3도 풀 수 없는 것으로 봅니다. 끊긴 OGG는 알아낼 수 없어서 남은 만큼만 읽습니다. `seconds`를 정했을 때
  쓰지 않는 뒷부분의 손상은 알려주지 않습니다.
- 손상된 MP3를 풀 때는 MP3 라이브러리가 화면에 직접 경고를 찍어서 진행 화면이 어지러워질 수 있습니다.
- `resample(16000, seconds=5).mel(80)`은 멜 스펙트로그램입니다. 결과는 (500, 80) 크기의 float32 배열이고, 앞이
  시간(10ms마다 하나), 뒤가 높이입니다. 창과 간격은 25ms와 10ms이고 `mel(80, window=400, step=160)`처럼 표본
  수로 바꿀 수 있습니다. 길이를 정한 소리에만 됩니다.
- 멜의 값은 상용로그이고 가장 작은 값은 -10입니다. Whisper와 같은 식이지만, Whisper가 마지막에 하는 크기
  맞추기는 하지 않습니다: `x = (np.maximum(x, x.max() - 8) + 4) / 4`
- Parquet에 든 소리는 `col("audio")["bytes"].resample(16000)`처럼 씁니다. 저장된 배열을 이 패키지 없이 읽을 때는
  `np.frombuffer(칸, np.float32)`입니다.
- GPU는 WAV를 직접 읽습니다. 나머지 형식은 CPU가 풀고 표본 수만 GPU가 바꿔서 화면에 `GPU + CPU`로 표시합니다.
  다만 소리와 멜은 대체로 CPU가 더 빨라서, `device`를 정하지 않으면 CPU로 처리합니다. 결과는 같습니다.

### PCAP, PCAPNG

| 열 | 내용 |
|---|---|
| `timestamp` | 캡처한 시각 (UTC, 나노초). PCAPNG에는 시각이 없는 패킷도 있어 빈 값일 수 있음 |
| `length` | 실제 패킷 길이 |
| `captured_length` | 파일에 저장된 길이 |
| `protocol` | `TCP`, `UDP`, `ICMP` 등. 이름을 모르는 번호는 `IP-253`처럼 표시 |
| `src_ip`, `dst_ip` | IPv4 또는 IPv6 주소 |
| `src_port`, `dst_port` | TCP와 UDP만 |
| `tcp_flags`, `tcp_seq`, `tcp_ack`, `tcp_window`, `tcp_checksum` | TCP 헤더의 숫자 그대로 |
| `tcp_options` | TCP 옵션 바이트. 옵션이 없으면 길이가 0 |
| `payload` | TCP/UDP 헤더 다음 내용. 그 밖의 IP 패킷은 IP 헤더 다음 내용 |

두 형식의 열은 같고, 확장자가 `.pcap`이어도 속을 보고 구별합니다. PCAPNG에 장치가 여러 개면 링크 종류와
시각의 단위를 장치마다 따로 맞춥니다. 메모, 장치 이름 같은 부가 정보는 읽지 않습니다.

알 수 없는 값은 추측하지 않고 비워 둡니다. ARP처럼 IP가 아닌 패킷도 행은 남습니다.
`filter`는 결과가 빈 값인 행을 빼므로 `col("protocol") != "TCP"`에는 ARP가 나오지 않습니다.
필요하면 `| col("protocol").is_null()`을 붙이세요.

### 라이다 (LAS, LAZ)

```python
# 땅에 맞고 돌아온 점만
data = gpp.read("survey/*.laz")
data.filter(col("classification") == 2).select("x", "y", "z").write("ground.parquet")
```

- 점 하나가 한 행이고, 점의 모양 0~10을 읽습니다. 좌표는 배율과 기준점을 적용한 값입니다.
- 시각(`gps_time`), 색(`red`, `green`, `blue`), 근적외선(`nir`)은 파일의 점 모양에 있을 때만 열이 됩니다.
- 파일이 덧붙인 값(extra bytes)도 적힌 이름으로 읽습니다. 원래 있는 열과 이름이 같으면 `extra_`를 붙입니다.
- `scan_angle`은 도 단위입니다. 파형(waveform)은 읽지 않습니다.
- 압축된 LAZ는 `pip install "gpuprep[lidar]"`가 필요합니다. 압축은 CPU가 풉니다.

### 지진파 (SEG-Y)

확장자는 `.sgy`와 `.segy`입니다.

```python
data = gpp.read("survey.sgy", headers={"inline": 9, "crossline": 21})
data.select("inline", "crossline", "samples").write("traces.parquet")
```

- 트레이스 하나가 한 행이고, 파형은 `samples` 열의 배열입니다. 표본의 수가 모두 같은 파일만 읽습니다.
- IBM 소수는 float32로, 나머지는 적힌 자료형 그대로 읽습니다. 좌표와 고도는 헤더의 배율을 적용한 값입니다.
- `inline`, `crossline`, `cdp_x`, `cdp_y`는 규격 1(2002년)부터 자리가 정해졌습니다. 그 전 규격의 파일에서는 빈
  값이니, 파일의 설명을 보고 `headers`로 자리를 적어 주세요.

### 유전체 (FASTQ)

확장자는 `.fastq`와 `.fq`이고, 뒤에 `.gz`가 붙은 것도 읽습니다.

```python
data = gpp.read("sample.fastq.gz")
data.filter((col("sequence").size() >= 50) & (col("mean_quality") >= 20)).write("good.parquet")
```

- 서열 하나가 한 행입니다. `name`은 첫 줄에서 첫 빈칸 앞까지, `description`은 그 뒤입니다.
- `mean_quality`는 품질 점수(글자의 번호 - 33)의 산술 평균입니다.
- 기록 하나가 네 줄인 파일만 읽습니다. 서열과 품질의 길이가 다르거나 중간에 끊긴 파일은 오류를 냅니다.

### 웹 기록 (WARC)

```python
pages = gpp.read("crawl/*.warc.gz").filter(
    (col("type") == "response") & (col("http_status") == 200)
)
pages.select("url", "date", html=col("body").to_text()).drop_nulls("html").write("pages.parquet")
```

- 기록 하나가 한 행입니다. HTTP로 받은 것이면 `http_headers`와 `body`로 나누고, 아니면 `body`에 내용 전부가 듭니다.
- `body`는 저장된 바이트 그대로입니다. HTTP의 압축(gzip)이나 나눠 보내기(chunked)가 남아 있으면 풀지 않습니다.
- `to_text()`는 UTF-8로 읽고, 다른 인코딩인 페이지는 빈 값이 됩니다.
- 헤더의 값이 UTF-8이 아니거나 여러 줄로 이어지면 그 칸은 빈 값입니다. 헤더 전부는 `headers`에 있습니다.

FASTQ와 WARC는 gzip으로 압축한 채로 읽습니다. bgzip처럼 여러 조각으로 나눠 압축한 파일은 여러 스레드가 함께
풀고, 한 조각인 파일은 차례로 풉니다.

## 중단된 일 이어 하기

같은 코드를 다시 실행하면 됩니다. Ctrl+C, 닫힌 터미널, 꽉 찬 디스크는 물론이고 `kill -9`로 꺼져도
이어집니다.

```
out.parquet: stopped, 57% kept in out.parquet.partial (946MB). Run the same code again to continue.
```

- 30초쯤마다 어디까지 했는지 적어 둡니다. 그래서 끊기면 마지막으로 적은 뒤의 일만 다시 합니다. 30초 안에
  끊긴 일은 남기는 것 없이 처음부터 합니다.
- 남는 것은 결과 옆의 `이름.partial`, `이름.partial.notes`과 `이름.partial.rows` 폴더이고, 끝나면
  사라집니다. 이어 하지 않을 거라면 지워도 됩니다. 처음부터 남기지 않으려면 `write(..., resume=False)`를
  씁니다.
- 정렬, 묶기, 앞 행 보기, 중복 제거도 이어집니다. 그때까지 모아 둔 행을 `.partial.rows`에 남기므로 디스크를
  더 씁니다. 정렬은 필요한 열의 전체 크기만큼 들 수 있습니다. 디스크가 모자라면 남기는 것만 그만두고 하던
  일은 계속합니다.
- 읽는 파일이나 할 일이 바뀌었으면 남은 것을 버리고 처음부터 합니다. 파일이 바뀌었는지는 크기와 고친
  시각으로 봅니다. `device`, `ram`, `vram`, `chunk_size`는 바꿔도 이어집니다.
- 다시 하는 것도 있습니다. `join()`으로 붙일 표는 다시 읽습니다. 전체 통계(`x.mean()`)와 `encode()`는
  파일을 먼저 한 번 다 읽어야 하는데, 그 첫 번째 읽기에서 끊기면 처음부터 합니다.

## 메모리

파일이 아무리 커도 청크(기본 64MB)로 나눠 흘려보내므로 전부 메모리에 올리지 않습니다. 묶기, 앞 행 보기,
정렬, 합치기처럼 행을 모아 둬야 하는 일은 정해진 만큼만 RAM에 두고, 넘으면 결과를 저장할 폴더에 임시
파일로 두었다가 끝나면 지웁니다. 결과는 순서까지 같습니다.

- 아무것도 정하지 않으면 비어 있는 RAM의 절반까지 씁니다. 도커처럼 쓸 수 있는 RAM을 따로 묶어 둔 곳에서는
  그 안에서 남은 양의 절반입니다.
- `write(..., ram="2GB")`로 상한을 정할 수 있습니다. 적어도 CPU는 600MB, GPU는 1.1GB가 필요합니다.
- 상한은 목표로 삼는 값입니다. 재 본 작업들은 실제로 쓴 메모리가 상한 안팎(최대 8% 초과)이었습니다. 임시
  파일을 읽는 동안에는 작업 관리자에 0.5GB쯤 더 많게 보일 수 있는데, 다른 프로그램이 필요로 하면
  운영체제가 바로 거둬 가는 메모리입니다.
- 상한이 작으면 디스크를 오가느라 느려집니다. 임시 파일은 다루는 데이터만큼 커질 수 있습니다.

GPU에서는 여러 청크를 GPU 메모리에 모아 한 번에 계산하고, 얼마나 모을지는 VRAM 상한에 맞춰 처리하면서
정합니다. GPU 메모리가 모자라면 중간 결과를 RAM으로 내리거나 청크를 더 잘게 나눕니다.
`device`를 정하지 않았을 때 비어 있는 GPU 메모리가 1GB보다 적으면 CPU로 처리합니다.

여러 스레드에서 `write()`를 동시에 불러도 되지만 GPU는 차례로 씁니다. 여러 프로세스로 나눌 때는
`multiprocessing.get_context("spawn")`을 쓰세요. GPU를 이미 쓴 뒤
`fork`로 만든 프로세스에서는 GPU를 켤 수 없습니다.
