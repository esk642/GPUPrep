"""Parquet 파일 끝의 목차를 읽고 고쳐 쓴다. 나눠 쓴 파일을 데이터는 그대로 두고 하나로 잇는 데 쓴다.

    "PAR1" | 데이터 | 목차 | 목차의 길이 (4) | "PAR1"

온전한 파일 여러 개를 그대로 이어 붙이고, 모든 데이터의 위치를 담은 목차를 끝에 한 번 더 쓰면
그것도 온전한 Parquet 파일이다. 사이에 남은 옛 목차는 아무도 가리키지 않아서 읽히지 않는다.

목차는 Thrift의 compact 방식으로 적혀 있다. 무엇인지 모르는 항목도 그대로 옮겨 적는다.
"""

import struct

MAGIC = b"PAR1"

# Thrift의 자료형 번호
TRUE, FALSE, BYTE, I16, I32, I64, DOUBLE, BINARY, LIST, SET, MAP, STRUCT = range(1, 13)

# 목차에서 고치거나 견주는 항목의 번호. 이름은 parquet.thrift에 있다.
SCHEMA, NUM_ROWS, ROW_GROUPS, KEY_VALUES, COLUMN_ORDERS = 2, 3, 4, 5, 7
COLUMNS, GROUP_OFFSET, ORDINAL = 1, 5, 7
CHUNK_OFFSET, CHUNK_META = 2, 3
PAGE_INDEX = 4, 5, 6, 7
PAGE_OFFSETS = 9, 10, 11, 14


def join(file, ends):
    """ends에서 끝나는 Parquet 파일들이 이어진 file의 끝에 전체의 목차를 쓴다."""
    whole = None
    for start, end in zip([0, *ends], ends, strict=False):
        footer = read(file, end)
        for group in footer[ROW_GROUPS][1][1]:
            _move(group, start)
        if whole is None:
            whole = footer
        else:
            _add(whole, footer)
    for number, group in enumerate(whole[ROW_GROUPS][1][1]):
        if ORDINAL in group:
            # 16비트라서 넘치면 적지 않는다. 없어도 되는 항목이다.
            group[ORDINAL] = I16, number
            if number >= 2**15:
                del group[ORDINAL]
    content = bytearray()
    _write_struct(content, whole)
    file.seek(0, 2)
    file.write(content + struct.pack("<I", len(content)) + MAGIC)


def read(file, end):
    file.seek(end - 8)
    size, magic = struct.unpack("<I4s", file.read(8))
    if magic != MAGIC:
        raise ValueError("Parquet 목차가 있어야 할 자리에 없습니다")
    file.seek(end - 8 - size)
    return _Input(file.read(size)).struct()


def _add(whole, footer):
    if shape(whole) != shape(footer):
        raise ValueError("나눠 쓴 Parquet의 열 구성이 서로 다릅니다")
    whole[NUM_ROWS] = I64, whole[NUM_ROWS][1] + footer[NUM_ROWS][1]
    whole[ROW_GROUPS][1][1].extend(footer[ROW_GROUPS][1][1])
    # Arrow의 자료형은 CPU로 쓴 쪽에만 적혀 있을 수 있다.
    if KEY_VALUES not in whole and KEY_VALUES in footer:
        whole[KEY_VALUES] = footer[KEY_VALUES]
    # 가장 작은 값과 큰 값을 어떤 순서로 정했는지. 적지 않은 쪽이 있으면 모두에 대해 말할 수 없다.
    if COLUMN_ORDERS not in footer:
        whole.pop(COLUMN_ORDERS, None)


def shape(footer):
    """열마다 (자료형, 길이, 비어도 되는지, 이름, 안쪽 열의 수)."""
    root, *columns = footer[SCHEMA][1][1]
    return root[5][1], [
        tuple(element.get(field, (0, None))[1] for field in (1, 2, 3, 4, 5)) for element in columns
    ]


def _move(group, by):
    _shift(group, by, [GROUP_OFFSET])
    for chunk in group[COLUMNS][1][1]:
        _shift(chunk, by, [CHUNK_OFFSET])
        _shift(chunk[CHUNK_META][1], by, PAGE_OFFSETS)
        # 쪽 색인은 데이터의 위치를 색인 안에도 적어 두어서 여기서 옮길 수 없다. 없어도 되는 것이고,
        # 틀린 위치가 남으면 색인을 쓰는 다른 프로그램이 엉뚱한 곳을 읽는다.
        for field in PAGE_INDEX:
            chunk.pop(field, None)


def _shift(fields, by, offsets):
    for field in offsets:
        # 파일의 맨 앞은 "PAR1"이라, 0은 적지 않았다는 뜻이다.
        if field in fields and fields[field][1] > 0:
            kind, offset = fields[field]
            fields[field] = kind, offset + by


class _Input:
    """struct는 {항목 번호: (자료형, 값)}, 목록은 (자료형, 값들)로 읽는다."""

    def __init__(self, content):
        self._content = content
        self._at = 0

    def _byte(self):
        self._at += 1
        return self._content[self._at - 1]

    def _varint(self):
        value = shift = 0
        while True:
            byte = self._byte()
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return value
            shift += 7

    def _integer(self):
        value = self._varint()
        return (value >> 1) ^ -(value & 1)

    def _bytes(self, size):
        self._at += size
        return self._content[self._at - size : self._at]

    def struct(self):
        fields, number = {}, 0
        while head := self._byte():
            kind = head & 15
            number = number + (head >> 4) if head >> 4 else self._integer()
            fields[number] = kind, kind == TRUE if kind in (TRUE, FALSE) else self._value(kind)
        return fields

    def _value(self, kind):
        if kind in (I16, I32, I64):
            return self._integer()
        if kind == BINARY:
            return self._bytes(self._varint())
        if kind == STRUCT:
            return self.struct()
        if kind in (LIST, SET):
            head = self._byte()
            size = head >> 4 if head >> 4 < 15 else self._varint()
            inside = head & 15
            return inside, [self._value(inside) for _ in range(size)]
        if kind in (TRUE, FALSE, BYTE):  # 목록 안의 참/거짓은 한 바이트다.
            return self._byte()
        if kind == DOUBLE:
            return self._bytes(8)
        raise ValueError(f"Parquet 목차에 모르는 자료형이 있습니다: {kind}")


def _write_varint(out, value):
    while value >= 0x80:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)


def _write_integer(out, value):
    _write_varint(out, value << 1 if value >= 0 else (-value << 1) - 1)


def _write_struct(out, fields):
    before = 0
    for number, (kind, value) in sorted(fields.items()):
        if kind in (TRUE, FALSE):
            kind = TRUE if value else FALSE
        if 0 < number - before < 16:
            out.append((number - before) << 4 | kind)
        else:
            out.append(kind)
            _write_integer(out, number)
        before = number
        if kind not in (TRUE, FALSE):
            _write_value(out, kind, value)
    out.append(0)


def _write_value(out, kind, value):
    if kind in (I16, I32, I64):
        _write_integer(out, value)
    elif kind == BINARY:
        _write_varint(out, len(value))
        out += value
    elif kind == STRUCT:
        _write_struct(out, value)
    elif kind in (LIST, SET):
        inside, values = value
        out.append(min(len(values), 15) << 4 | inside)
        if len(values) >= 15:
            _write_varint(out, len(values))
        for item in values:
            _write_value(out, inside, item)
    elif kind == DOUBLE:
        out += value
    else:
        out.append(value)
