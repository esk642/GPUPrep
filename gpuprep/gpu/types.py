"""GPU에서 다룰 수 있는 자료형.

GPU를 켜기 전에 확인할 수 있도록 GPU용 패키지를 불러오지 않는다.
"""

import pyarrow as pa

from gpuprep.arrays import is_array

# 값은 libcudf의 자료형 이름. 여기 없는 자료형을 쓰는 단계는 CPU에서 처리한다.
NAMES = {
    pa.bool_(): "BOOL8",
    pa.int8(): "INT8",
    pa.int16(): "INT16",
    pa.int32(): "INT32",
    pa.int64(): "INT64",
    pa.uint8(): "UINT8",
    pa.uint16(): "UINT16",
    pa.uint32(): "UINT32",
    pa.uint64(): "UINT64",
    pa.float32(): "FLOAT32",
    pa.float64(): "FLOAT64",
    pa.string(): "STRING",
    # libcudf에는 바이너리 자료형이 없다. 글자도 안에서는 바이트라 그대로 담을 수 있다.
    pa.binary(): "STRING",
    pa.date32(): "TIMESTAMP_DAYS",
}
# 시간대는 저장하는 숫자에 영향이 없어서 GpuColumn.type에만 적어 둔다.
TIMESTAMPS = {
    "s": "TIMESTAMP_SECONDS",
    "ms": "TIMESTAMP_MILLISECONDS",
    "us": "TIMESTAMP_MICROSECONDS",
    "ns": "TIMESTAMP_NANOSECONDS",
}


def type_name(arrow_type):
    """libcudf의 자료형 이름. 다룰 수 없으면 None."""
    if pa.types.is_timestamp(arrow_type):
        return TIMESTAMPS[arrow_type.unit]
    inside = item_types(arrow_type)
    if inside:
        # 안쪽의 바이너리는 글자와 구별할 방법이 없어서 CPU에 맡긴다.
        if any(kind == pa.binary() or type_name(kind) is None for kind in inside):
            return None
        return "LIST" if pa.types.is_list(arrow_type) else "STRUCT"
    if is_array(arrow_type):
        return "STRING"  # 바이너리처럼 바이트 그대로 담는다.
    return NAMES.get(arrow_type)


def item_types(arrow_type):
    """목록이나 객체 안에 든 것들의 자료형. 둘 다 아니면 비어 있다."""
    if pa.types.is_list(arrow_type):
        return [arrow_type.value_type]
    if pa.types.is_struct(arrow_type):
        return [field.type for field in arrow_type]
    return []


def missing_types(schema, columns):
    """columns 중 GPU에서 다룰 수 없는 열을 "이름(자료형)"으로 적는다."""
    return ", ".join(
        f"{field.name}({field.type})"
        for field in schema
        if field.name in columns and type_name(field.type) is None
    )
