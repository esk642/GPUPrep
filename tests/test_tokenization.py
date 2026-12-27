"""토크나이저의 답과 표 처리 결과가 같은지 확인한다."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col

tokenizers = pytest.importorskip("tokenizers")


@pytest.fixture
def tokenizer_file(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    tokenizer = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "hello": 3, "가": 4}, unk_token="[UNK]"
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    if hasattr(tokenizer, "compile"):
        tokenizer.post_processor = processors.TemplateProcessing(
            [{"ids": [1]}, {"seq": "A"}, {"ids": [2]}]
        )
    else:
        tokenizer.post_processor = processors.TemplateProcessing(
            single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
        )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return path


@pytest.mark.parametrize("chunk_size", [None, 2, 50])
@pytest.mark.parametrize("special", [True, False])
def test_tokens_match_tokenizer_and_keep_missing(
    tmp_path, tokenizer_file, device, chunk_size, special
):
    values = ["hello 가", "", None, "unknown", "가 hello"] * 10
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"text": values}), path, row_group_size=3)
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_file))
    tokenizer = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
    expected = [
        None if item is None else tokenizer.encode(item, add_special_tokens=special).ids
        for item in values
    ]
    result = (
        gpp.read(path, chunk_size=chunk_size)
        .select(x=col("text").tokenize(tokenizer_file, special_tokens=special))
        .to_arrow(progress=False, device=device)
    )
    assert result.schema.field("x").type == pa.list_(pa.int32())
    assert result.column("x").to_pylist() == expected


def test_tokenizer_contents_form_part_of_identity(tmp_path, tokenizer_file):
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"text": ["hello"]}), path)
    original = col("text").tokenize(tokenizer_file)
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_file))
    tokenizer.add_tokens(["new"])
    tokenizer.save(str(tokenizer_file))
    changed = col("text").tokenize(tokenizer_file)
    assert original._expression_key != changed._expression_key
    data = gpp.read(path)
    assert data.select(x=original).to_arrow(progress=False, device="cpu").num_rows == 1


def test_tokenizer_rejects_invalid_arguments(tokenizer_file):
    with pytest.raises(gpp.ExpressionError, match="True 또는 False"):
        col("text").tokenize(tokenizer_file, special_tokens="yes")
    with pytest.raises(gpp.ExpressionError, match="경로"):
        col("text").tokenize(tokenizer_file.parent / "missing.json")


def test_padding_and_truncation_in_file_do_not_change_tokens(tmp_path, tokenizer_file, device):
    tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_file))
    if hasattr(tokenizer, "compile"):
        tokenizer.padding = tokenizers.Padding(pad_id=0)
        tokenizer.truncation = tokenizers.Truncation(3)
    else:
        tokenizer.enable_padding(pad_id=0)
        tokenizer.enable_truncation(max_length=3)
    tokenizer.save(str(tokenizer_file))
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"text": ["hello", "hello 가 hello", "가"]}), path, row_group_size=1)
    for size in [1, 1000]:
        data = gpp.read(path, chunk_size=size).select(
            x=col("text").tokenize(tokenizer_file, special_tokens=False)
        )
        assert data.to_arrow(progress=False, device=device).column("x").to_pylist() == [
            [3],
            [3, 4, 3],
            [4],
        ]


def test_tokenize_nested_strings(tmp_path, tokenizer_file, device):
    path = tmp_path / "nested.parquet"
    values = [["hello 가", None, ""], None, [], ["hello"]]
    pq.write_table(pa.table({"text": pa.array(values, pa.list_(pa.string()))}), path)
    result = (
        gpp.read(path, chunk_size=3)
        .select(x=col("text").tokenize(tokenizer_file, special_tokens=False))
        .to_arrow(progress=False, device=device)
    )
    assert result.column("x").to_pylist() == [[[3, 4], None, []], None, [], [[3]]]
