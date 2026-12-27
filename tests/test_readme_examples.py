"""README의 파이썬 예를 실제 데이터와 함께 실행한다."""

import importlib.util
import json
import re
import wave
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

import gpuprep as gpp

README = Path(__file__).parent.parent / "README.md"
EXAMPLES = re.findall(r"```python\n(.*?)\n```", README.read_text(encoding="utf-8"), re.S)


@pytest.fixture
def example_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    orders = tmp_path / "orders"
    orders.mkdir()
    (orders / "part.csv").write_text(
        "city,quantity,price,discount\n서울,2,10,0.1\n", encoding="utf-8"
    )
    pq.write_table(pa.table({"city": ["서울", "부산"], "price": [10.0, 4.0]}), "orders.parquet")

    reviews = tmp_path / "reviews"
    reviews.mkdir()
    (reviews / "part.jsonl").write_text(
        json.dumps({"review": "useful <b>long</b> review"}) + "\n", encoding="utf-8"
    )

    photos = tmp_path / "photos" / "cat"
    photos.mkdir(parents=True)
    Image.new("RGB", (8, 8), (40, 80, 120)).save(photos / "photo.jpg")

    speech = tmp_path / "speech" / "speaker"
    speech.mkdir(parents=True)
    with wave.open(str(speech / "clip.wav"), "wb") as sound:
        sound.setnchannels(1)
        sound.setsampwidth(2)
        sound.setframerate(16000)
        sound.writeframes(np.zeros(16000, np.int16).tobytes())

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "part.jsonl").write_text(
        "".join(json.dumps({"text": "hello world"}) + "\n" for _ in range(1100)),
        encoding="utf-8",
    )
    if importlib.util.find_spec("tokenizers"):
        from tokenizers import Tokenizer, models, pre_tokenizers

        tokenizer = Tokenizer(
            models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]")
        )
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        tokenizer.save("tokenizer.json")


@pytest.mark.parametrize("code", EXAMPLES, ids=lambda code: code.splitlines()[0][:60])
def test_readme_python_examples_execute(example_files, code):
    if ".tokenize(" in code and not importlib.util.find_spec("tokenizers"):
        pytest.skip("tokenizers 선택 설치가 필요합니다")
    namespace = {"gpp": gpp, "col": gpp.col}
    exec(compile(code, str(README), "exec"), namespace)
