"""공개 이름으로 쓰는 법과, 공개하지 않는 이름."""

import pyarrow as pa
import pyarrow.parquet as pq

import gpuprep as gpp
from gpuprep import col


def test_readme_quick_start(tmp_path, monkeypatch):
    folder = tmp_path / "orders"
    folder.mkdir()
    pq.write_table(pa.table({"unused": []}), tmp_path / "unrelated.parquet")
    (folder / "part.csv").write_text(
        "city,quantity,price,discount\n서울,2,10,0.1\n", encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    (
        gpp.read("orders/*.csv")
        .filter(col("quantity") > 0)
        .select("city", paid=col("price") * col("quantity") * (1 - col("discount")))
        .write("train.parquet", device="cpu", progress=False)
    )
    assert pq.read_table("train.parquet").to_pylist() == [{"city": "서울", "paid": 18.0}]


def test_internal_expression_names_are_not_public():
    expression = col("x")
    for name in (
        "key",
        "children",
        "calculate",
        "parts",
        "columns",
        "spreads",
        "with_children",
        "is_constant",
        "aggregates",
        "sees_row_numbers",
        "is_column",
        "windows",
        "added_bytes",
        "new_bytes",
        "mark",
        "is_faster_on_cpu",
        "apply",
        "per_value",
    ):
        assert not hasattr(expression, name)
    for item in (col("x"), col("x").uint(0), gpp.count(), gpp.row_number()):
        for name in ("place", "needs", "read"):
            assert not hasattr(item, name)
