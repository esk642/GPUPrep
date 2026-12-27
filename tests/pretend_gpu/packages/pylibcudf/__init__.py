"""pylibcudf 26.12를 흉내 낸 것. framework가 부르는 것과 곧 부를 만한 것만 있다.

진짜와 다르거나 확실하지 않은 곳
- 헤더에 순서가 없다고 적힌 결과(묶음, 짝, 안정적이지 않은 정렬의 같은 값끼리)는 일부러 섞는다.
  진짜에서 언제나 순서대로 나오더라도 여기서는 섞인다.
- 소수의 합은 더하는 순서를 섞는다. 끝자리가 진짜와 같다고 볼 수 없다.
- 자료형이 맞지 않을 때의 예외는 종류만 맞추고 문장은 맞추지 않는다. 종류는 exception_handler.pxd가
  정한 대로다. logic_error는 RuntimeError, invalid_argument는 ValueError, data_type_error는
  TypeError, out_of_range는 IndexError, bad_alloc은 MemoryError가 된다.
- 빈 값인 행에 내용이 남은 글자와 목록, 틀린 null_count, 자료형에 안 맞는 값은 진짜가
  조용히 넘어가지만 여기서는 PretendGpuError다.
- 임시로 쓰는 VRAM의 양은 어림이다.
"""

import types as _types

from pylibcudf import nested, numbers, parquet, rows, types
from pylibcudf.column import Column, Scalar, Table, gpumemoryview
from pylibcudf.types import DataType, TypeId

__version__ = "26.12.00"
__all__ = ["Column", "DataType", "Scalar", "Table", "TypeId", "gpumemoryview", "types"]


def _space(name, *sources, **renamed):
    """진짜의 하위 모듈 하나. sources의 앞은 가져올 파일, 뒤는 그 안의 이름들이다."""
    made = _types.ModuleType(f"pylibcudf.{name}")

    def missing(wanted):
        raise AttributeError(
            f"가짜 pylibcudf에는 {name}.{wanted}이(가) 없습니다. 진짜에 있다면 libcudf의 헤더와 "
            "pylibcudf의 .pyx에서 뜻을 확인하고 tests/pretend_gpu/packages/pylibcudf에 더해 주세요."
        )

    made.__getattr__ = missing
    source, *names = sources
    for one in names:
        setattr(made, one, getattr(source, one))
    for one, value in renamed.items():
        setattr(made, one, value)
    return made


def __getattr__(name):
    raise AttributeError(f"가짜 pylibcudf에는 {name}이(가) 없습니다. 이 파일에 더해 주세요.")


aggregation = _space(
    "aggregation", numbers, "count", "nunique", "quantile", "nth_element", "mean", "median",
    "variance", "std", sum=numbers.sum_, min=numbers.min_, max=numbers.max_,
)  # fmt: skip
binaryop = _space("binaryop", numbers, "BinaryOperator", "binary_operation")
concatenate = _space("concatenate", rows, "concatenate")
copying = _space(
    "copying", rows, "OutOfBoundsPolicy", "gather", "scatter", "boolean_mask_scatter", "shift",
    "slice", "copy_if_else",
)  # fmt: skip
datetime = _space("datetime", numbers, "DatetimeComponent", "extract_datetime_component")
filling = _space("filling", rows, "repeat")
groupby = _space("groupby", numbers, "GroupBy", "GroupByRequest")
io = _space(
    "io", parquet, "SourceInfo", "SinkInfo",
    types=_space(
        "io.types", parquet, "CompressionType", "ColumnEncoding", "StatisticsFreq",
        "TableInputMetadata", "SourceInfo", "SinkInfo",
    ),
    parquet=_space(
        "io.parquet", parquet, "ParquetReaderOptions", "read_parquet",
        "ChunkedParquetWriterOptions", "ChunkedParquetWriter",
    ),
)  # fmt: skip
join = _space("join", rows, "inner_join", "left_join")
lists = _space(
    "lists", nested, "count_elements", "explode_outer", "extract_list_element",
    "apply_retention_mask", "sort_lists",
)  # fmt: skip
merge = _space("merge", rows, "merge")
partitioning = _space("partitioning", rows, "HashId", "hash_partition")
reduce = _space("reduce", numbers, "ScanType", "minmax", "reduce", "scan")
replace = _space("replace", rows, "ReplacePolicy", "replace_nulls")
reshape = _space("reshape", rows, "interleave_columns", "tile")
round = _space("round", numbers, "RoundingMethod", round=numbers.round_)
search = _space("search", rows, "contains")
sorting = _space(
    "sorting", rows, "sorted_order", "stable_sorted_order", "sort", "sort_by_key",
    "stable_sort_by_key",
)  # fmt: skip
stream_compaction = _space("stream_compaction", rows, "apply_retention_mask")
strings = _space(
    "strings", nested, "SideType",
    attributes=_space("strings.attributes", nested, "count_characters"),
    combine=_space(
        "strings.combine", nested, "SeparatorOnNulls", "OutputIfEmptyList", "join_list_elements",
        "concatenate",
    ),
    convert=_space(
        "strings.convert", numbers,
        convert_booleans=_space("strings.convert.convert_booleans", numbers, "from_booleans"),
        convert_floats=_space("strings.convert.convert_floats", numbers, "from_floats"),
        convert_integers=_space(
            "strings.convert.convert_integers", numbers, "from_integers", "to_integers"
        ),
    ),
    extract=_space("strings.extract", nested, "extract", "extract_single"),
    regex_flags=_space("strings.regex_flags", nested, "RegexFlags"),
    regex_program=_space("strings.regex_program", nested, "RegexProgram"),
    slice=_space("strings.slice", nested, "slice_strings"),
    split=_space(
        "strings.split", nested, split=_space("strings.split.split", nested, "split_record")
    ),
    strip=_space("strings.strip", nested, "strip"),
)  # fmt: skip
transform = _space("transform", numbers, "bools_to_mask")
unary = _space(
    "unary", numbers, "UnaryOperator", "cast", "bit_cast", "is_null", "is_valid", "is_nan",
    "is_not_nan", "is_supported_cast", "unary_operation",
)  # fmt: skip
