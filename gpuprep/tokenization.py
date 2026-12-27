"""글자 청크를 Hugging Face 토크나이저로 토큰 번호 목록으로 바꾼다."""

import os
from functools import lru_cache
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc

from gpuprep.errors import ExpressionError


def definition(source):
    """토크나이저의 내용을 고정한다. 내용이 바뀌면 이어 할 때 다른 일이다."""
    try:
        from tokenizers import Tokenizer
    except ImportError as error:
        raise ExpressionError(
            "tokenize()에는 tokenizers가 필요합니다. Python 3.11 이상에서 "
            'pip install "gpuprep[text]"로 설치해 주세요.'
        ) from error
    if not isinstance(source, (str, os.PathLike)) or not str(source):
        raise ExpressionError("tokenizer.json의 경로나 Hugging Face 모델 이름을 적어 주세요.")
    name = os.fspath(source)
    is_file = Path(name).is_file()
    if not is_file and (Path(name).suffix.lower() == ".json" or os.path.isabs(name)):
        raise ExpressionError(
            f"토크나이저 파일을 찾을 수 없습니다: {name!r}. 경로를 확인해 주세요."
        )
    try:
        tokenizer = Tokenizer.from_file(name) if is_file else Tokenizer.from_pretrained(name)
        return tokenizer.to_str()
    except Exception as error:  # tokenizers는 모든 오류를 Exception으로 낸다.
        raise ExpressionError(
            f"토크나이저를 열 수 없습니다: {name!r}. "
            "파일 또는 모델 이름과 연결 상태를 확인해 주세요. "
            f"이유: {error}"
        ) from error


@lru_cache(maxsize=2)
def _tokenizer(content):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(content)
    # 배치마다 가장 긴 행에 맞춰 채우면 청크 크기에 따라 결과가 달라진다. 자르기도 하지 않는다.
    if hasattr(tokenizer, "compile"):  # tokenizers 1.0부터
        tokenizer.padding = None
        tokenizer.truncation = None
        return tokenizer.compile()
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def tokenize(values, content, special_tokens):
    if values.type != pa.string():
        raise TypeError(f"{values.type}은(는) 글자가 아닙니다")
    if not len(values):
        return pa.array([], pa.list_(pa.int32()))
    try:
        texts = pc.fill_null(values, "").to_pylist()
        encodings = _tokenizer(content).encode_batch(texts, add_special_tokens=special_tokens)
        return pa.array(
            [encoding.ids for encoding in encodings],
            type=pa.list_(pa.int32()),
            mask=values.is_null().to_numpy(zero_copy_only=False),
        )
    except MemoryError:
        raise  # 토크나이저의 문제가 아니다.
    except (OverflowError, pa.ArrowInvalid) as error:
        raise ExpressionError(
            "토큰 번호가 int32에 담기지 않거나 목록이 너무 큽니다. "
            "토크나이저를 확인하거나 chunk_size를 줄여 주세요."
        ) from error
    except Exception as error:
        raise ExpressionError(
            f"토큰으로 나누지 못했습니다. 토크나이저와 입력을 확인해 주세요: {error}"
        ) from error
