# 기여 안내

이슈와 풀 리퀘스트 모두 환영합니다. 문서, 주석, 오류 메시지는 한국어로 씁니다. 코드를 고치기 전에
아래 "코드 읽는 순서"를 먼저 보고 고칠 곳을 찾아 주세요.

## 테스트

```
uv run pytest
uv run ruff check .
```

tshark(Wireshark)가 있으면 결과를 자동으로 비교합니다. 가진 파일로 확인하려면:

```
CAPTURE=내파일.pcap uv run pytest tests/test_against_tshark.py
```

pytest보다 오래 걸리는 검사는 따로 돌립니다. 자세한 설명은 각 파일의 맨 위에 있습니다.

| 명령 | 하는 일 |
|---|---|
| `uv run python tests/random_work.py 0 1000` | 기능을 무작위로 섞은 작업 1,000개를 정답 계산과 견줌 |
| `uv run python tests/planted_bugs.py` | 사본에 버그를 하나씩 넣어, 테스트가 잡는지 봄 |
| `uv run --group compare python tests/real_data.py` | 공개된 실제 데이터의 결과를 DuckDB, librosa, laspy 등 다른 프로그램의 답과 견줌 |

GPU도 함께 보려면 `uv run` 뒤에 `--extra gpu`를 붙입니다. 코드를 올릴 때 저절로 도는 테스트
(`.github/workflows/tests.yml`)는 CPU와 가짜 GPU(`PRETEND_GPU=1`)로만 돕니다.

## 문서의 GIF

`docs/images/run.gif`는 `docs/images/run.py`를 실행해 기록한 것입니다. 진행 화면을 고쳤으면 새로 만들어 주세요.
지금 폴더의 코드로 실행하므로 고친 화면이 나옵니다.

```
uv run --extra gpu --group docs python docs/images/record.py docs/images/run.py --folder 폴더 --code
```

`폴더` 안에는 PCAP 파일이 든 `captures/`가 있어야 하고, 결과 `tcp.parquet`도 거기에 생깁니다. GPU가 없으면
`--extra gpu`를 뺍니다. 다른 예제를 녹화하려면 `run.py` 대신 그 파일을 적습니다.

## 코드 읽는 순서

`gpuprep/` 아래의 코드는 데이터가 지나가는 순서로 읽으면 됩니다.

1. `dataset.py`: 사용자가 만지는 객체. 무엇을 할지 적어 둡니다. `run.py`가 그것을 실행하고 저장합니다.
2. `formats/`: 폴더 하나가 형식 하나입니다. 파일을 청크로 나누고 열로 바꿉니다. 새 형식을 더하는
   법은 `formats/__init__.py`에 있습니다.
3. `steps/`, `expr.py`: 열을 거르고 계산하고 묶고 정렬하고 합칩니다. 형식을 모릅니다.
4. `ram.py`: RAM을 얼마나 쓸지 정하고 넘치면 디스크로 보냅니다. `scattered.py`는 키마다 나눠 두는
   일을, `sorted_runs.py`는 순서대로 합치는 일을 합니다.
5. `engine.py`: CPU와 GPU 중 어디서 할지 고릅니다. `gpu/`에 3과 같은 일을 하는 GPU 코드가 있습니다.
6. `conveyor.py`: 읽기, 처리, 압축, 파일에 쓰기를 겹쳐 돌립니다.

## 지켜야 할 것

- 청크 크기, 장치, 메모리 상한을 바꿔도 결과는 순서까지 같아야 합니다.
- CPU용과 GPU용 계산이 따로 있는 곳은 함께 고칩니다. GPU가 없으면 `PRETEND_GPU=1 uv run pytest`로 확인합니다.
- 알 수 없는 값은 짐작하지 않고 빈 값으로 두거나 멈춥니다.
- 오류 메시지에는 무엇이 잘못됐고 어떻게 고치는지까지 적습니다.
- 단계나 식을 고쳤으면 무작위 검사를 더 돌리고, 파이썬이나 pyarrow의 버전에 따라 달라질 수 있는 것을 고쳤으면
  `uv run --isolated --python 3.10 pytest`로 가장 낮은 버전에서도 돌립니다.
