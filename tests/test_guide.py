"""help()가 보여주는 예가 정말로 실행되는지."""

from datetime import date, datetime, timezone
from decimal import Decimal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import gpuprep as gpp
from gpuprep import col
from gpuprep.arrays import from_rows
from gpuprep.guide import column_examples, table_examples

COLUMNS = {
    "order_id": pa.array([1, 2]),
    "도시": pa.array(["2024-01-31", None]),
    'my "price"': pa.array([1.5, 2.5]),
    "energy-kcal": pa.array([1.5, None], pa.float32()),
    "flag": pa.array([True, None]),
    "time": pa.array([datetime(2024, 1, 1), None]),
    "utc": pa.array([datetime(2024, 1, 1, tzinfo=timezone.utc), None]),
    "day": pa.array([date(2024, 1, 1), None]),
    "bytes": pa.array([b"abc", None]),
    "decimal": pa.array([Decimal("1.5"), None]),
    "list": pa.array([[1], None]),
    "words": pa.array([["a", None], []]),
    "object": pa.array([{"x": 1, "말": "a"}, None]),
    "array": from_rows(np.zeros((2, 12), np.uint8), (2, 2, 3), np.array([True, False])),
    "objects": pa.array([[{"x": 1}], None]),
}


def open_table(folder, columns):
    pq.write_table(pa.table(columns), folder / "in.parquet")
    return gpp.read(folder / "in.parquet")


def run(code, data, folder):
    result = eval(code, {"gpp": gpp, "col": col, "data": data})
    if result is not None:  # write()는 이미 끝까지 실행했다.
        result.write(folder / "out.parquet", overwrite=True, progress=False, device="cpu")


@pytest.mark.parametrize("names", [list(COLUMNS), *([name] for name in COLUMNS)], ids=str)
def test_table_examples_run(tmp_path, monkeypatch, names):
    monkeypatch.chdir(tmp_path)
    data = open_table(tmp_path, {name: COLUMNS[name] for name in names})
    for _, examples in table_examples(data._schema):
        for _, code in examples:
            if "other.csv" in code:
                key = code.split("on=")[1][1:-2]
                value = "1" if key == "order_id" else "a"
                (tmp_path / "other.csv").write_text(f"{key},more\n{value},x\n")
            run(code, data, tmp_path)


@pytest.mark.parametrize("name", COLUMNS)
def test_column_examples_run(tmp_path, capsys, name):
    data = open_table(tmp_path, COLUMNS)
    data.help(name)
    assert capsys.readouterr().out.startswith(f"{name}: ")
    for _, code in column_examples(data._schema, name):
        if "%m/%d/%Y" in code:  # 열의 날짜가 다른 모양이라 읽지 못하는 것이 맞다.
            code = code.replace("%m/%d/%Y", "%Y-%m-%d")
        run(code, data, tmp_path)


def test_screens(tmp_path, capsys):
    data = open_table(tmp_path, COLUMNS)
    data.help()
    shown = capsys.readouterr().out
    # 번호 열보다 계산할 만한 열을 예로 쓴다.
    assert "data.filter(col('my \"price\"') > 0)" in shown
    data.help("도시")
    shown = capsys.readouterr().out
    assert shown.startswith("도시: 글자\n") and ".to_datetime()" in shown and ".mean()" not in shown
    with pytest.raises(gpp.UnknownColumnError):
        data.help("도씨")
    gpp.help()
    assert "data.help()" in capsys.readouterr().out


def test_star_import_keeps_the_builtin_help():
    names = {}
    exec("from gpuprep import *", names)
    assert "help" not in names


def test_integer_list_help_shows_blocks(tmp_path, capsys):
    data = open_table(tmp_path, {"tokens": pa.array([[1, 2], None], pa.list_(pa.int32()))})
    data.help("tokens")
    shown = capsys.readouterr().out
    assert ".blocks(" in shown
    for _, code in column_examples(data._schema, "tokens"):
        run(code, data, tmp_path)
