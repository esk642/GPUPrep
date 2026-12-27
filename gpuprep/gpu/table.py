"""GPU 메모리에 있는 표. libcudf의 열에 원래의 Arrow 자료형을 붙여 둔다."""

from dataclasses import dataclass

import cupy as cp
import numpy as np
import pyarrow as pa
import pylibcudf as plc

from gpuprep.arrays import is_array, numpy_type
from gpuprep.cells import boundaries, built, places
from gpuprep.gpu.types import item_types, type_name
from gpuprep.unfinished import Mark

# RAM으로 내릴 때 글자 열 하나에 담을 바이트의 수. Arrow의 글자 열은 2GB를 넘을 수 없다.
MOST_TEXT = 1024 * 1024 * 1024


class NotOnGpu(Exception):
    """GPU에서 CPU와 같은 결과를 낼 수 없는 자료형이나 연산."""


class UnsureValues(Exception):
    """값 때문에 오류가 날 수 있는 계산. 이 행들은 CPU가 다시 계산해 정확한 오류를 낸다."""


def data_type(arrow_type):
    name = type_name(arrow_type)
    if name is None:
        raise NotOnGpu(arrow_type)
    return plc.DataType(getattr(plc.TypeId, name))


@dataclass
class GpuColumn:
    data: plc.Column
    type: pa.DataType

    @classmethod
    def from_values(cls, values, arrow_type, valid=None):
        """CuPy 배열을 복사하지 않고 열로 쓴다. valid는 값이 있는 행이 참인 배열."""
        column = plc.Column(
            data_type(arrow_type), len(values), plc.gpumemoryview(values), None, 0, 0, []
        )
        return cls(column if valid is None else with_valid(column, valid), arrow_type)

    @classmethod
    def from_bytes(cls, content, ends, arrow_type, mask=None, nulls=0):
        """한 덩어리로 이은 바이트와 행마다의 경계로 글자나 바이너리 열을 만든다."""
        kind = plc.DataType(plc.TypeId.INT32 if ends.dtype == cp.int32 else plc.TypeId.INT64)
        boundaries = plc.Column(kind, len(ends), plc.gpumemoryview(ends), None, 0, 0, [])
        mask = None if mask is None else plc.gpumemoryview(mask)
        content = plc.gpumemoryview(content)
        rows = len(ends) - 1
        return cls(
            plc.Column(data_type(arrow_type), rows, content, mask, nulls, 0, [boundaries]),
            arrow_type,
        )

    @classmethod
    def from_rows(cls, rows, valid, arrow_type):
        """행마다 칸 하나의 바이트가 이어진 2차원 배열로 만든다. valid는 NumPy 배열이다."""
        if not valid.all():
            # 빈 값에 내용이 남아 있으면 libcudf가 잘못 계산할 때가 있어서 바이트를 빼고 만든다.
            rows = rows[cp.asarray(np.flatnonzero(valid))]
        return cls.from_present(rows.ravel(), valid, arrow_type)

    @classmethod
    def from_present(cls, kept, valid, arrow_type):
        """빈 값이 아닌 행의 바이트만 차례로 이은 것으로 만든다. arrays.py의 from_present와 같다."""
        ends = np.zeros(len(valid) + 1, np.int64)
        np.cumsum(valid * np.int64(arrow_type.nbytes), out=ends[1:])
        ends = cp.asarray(ends, cp.int32 if ends[-1] < 2**31 else cp.int64)
        column = cls.from_bytes(kept if len(kept) else cp.zeros(1, cp.uint8), ends, arrow_type)
        if valid.all():
            return column
        return cls(with_valid(column.data, cp.asarray(valid)), arrow_type)

    @classmethod
    def from_arrow(cls, array):
        original = array.type
        data_type(original)
        if array.offset and (array.null_count or pa.types.is_boolean(original)):
            # 비트로 된 부분(빈 값 표시, 참/거짓)이 중간부터 시작하면 libcudf가 못 올리곤 한다.
            array = pa.concat_arrays([array])
        if pa.types.is_list(original) and array.null_count:
            # 빈 값인 행에 항목이 남아 있으면 libcudf가 잘못 계산할 때가 있다.
            items, begins, sizes, valid = boundaries(array)
            if sizes.sum() < array.offsets[-1].as_py() - array.offsets[0].as_py():
                array = built(items.take(pa.array(places(begins, sizes))), sizes, valid)
        if is_array(original):
            if array.null_count:
                kept, valid = array.present()
                kept = np.ascontiguousarray(kept).reshape(-1).view(np.uint8)
                return cls.from_present(cp.asarray(kept), valid, original)
            array = array.storage
            array = pa.Array.from_buffers(
                pa.large_string(), len(array), array.buffers(), offset=array.offset
            )
        if pa.types.is_binary(original):
            array = pa.Array.from_buffers(
                pa.string(), len(array), array.buffers(), offset=array.offset
            )
        return cls(plc.Column.from_arrow(array), original)

    @classmethod
    def repeat(cls, scalar, rows):
        one = cls.from_arrow(pa.array([scalar.as_py()], scalar.type))
        return cls(plc.Column.from_scalar(one.data.to_scalar(), rows), scalar.type)

    @classmethod
    def from_items(cls, items, ends, mask=None, nulls=0):
        """모든 항목을 이은 열과 행마다의 경계(int32)로 목록 열을 만든다."""
        kind = pa.list_(items.type)
        boundaries = from_plain(ends, plc.TypeId.INT32)
        mask = None if mask is None else plc.gpumemoryview(mask)
        return cls(
            plc.Column(
                data_type(kind), len(ends) - 1, None, mask, nulls, 0, [boundaries, items.data]
            ),
            kind,
        )

    def standing_alone(self):
        """다른 열의 중간부터 보고 있으면 따로 복사한 열.

        libcudf의 몇몇 함수는 어디부터 보고 있는지를 잊고 엉뚱한 행을 계산한다. 오류도 나지 않는다.
        """
        return GpuColumn(self.data.copy(), self.type) if self.data.offset() else self

    def items(self):
        """목록 열의 (이 행들에 든 모든 항목의 열, 0부터 시작하는 행마다의 경계).

        배열이면 여러 축이라도 한 줄로 이은 값들이다.
        """
        first, rows = self.data.offset(), self.data.size()
        if is_array(self.type):
            dtype = self.type.dtype
            content, ends = self.bytes()
            begin, end = (int(ends[0]), int(ends[-1])) if rows else (0, 0)
            if (end - begin) // dtype.itemsize >= 2**31:
                raise MemoryError  # libcudf의 열에는 21억 개까지만 들어간다. 행을 나눠 다시 한다.
            items = self.from_values(content[begin:end].view(dtype), pa.from_numpy_dtype(dtype))
            return items, ((ends - begin) // dtype.itemsize).astype(cp.int32)
        kind = self.type.value_type
        if not rows:
            return GpuColumn.from_arrow(pa.array([], kind)), cp.zeros(1, cp.int32)
        ends = cp.asarray(self.data.child(0).data()).view(cp.int32)[first : first + rows + 1]
        begin, end = int(ends[0]), int(ends[-1])
        items = _slice(self.data.child(1), begin, end)
        return GpuColumn(items, kind), ends - begin if begin else ends

    def fields(self):
        """객체 열의 키마다 열 하나."""
        first, rows = self.data.offset(), self.data.size()
        return [
            GpuColumn(_slice(self.data.child(i), first, first + rows), field.type)
            for i, field in enumerate(self.type)
        ]

    def values(self):
        """값을 CuPy 배열로 본다. 빈 값 자리에는 아무 값이나 들어 있을 수 있다."""
        if pa.types.is_timestamp(self.type):
            kind = cp.int64
        elif self.type == pa.date32():
            kind = cp.int32
        else:
            kind = numpy_type(self.type)
        if not self.data.size():
            return cp.empty(0, kind)
        raw = cp.asarray(self.data.data()).view(kind)
        return raw[self.data.offset() : self.data.offset() + self.data.size()]

    def bytes(self):
        """글자나 바이너리 열의 (모든 바이트, 행마다의 경계)."""
        rows = self.data.size()
        content = self.data.data()
        content = cp.empty(0, cp.uint8) if content is None else cp.asarray(content).view(cp.uint8)
        if not rows:
            return content, cp.zeros(1, cp.int64)
        ends = self.data.child(0)
        wide = ends.type().id() == plc.TypeId.INT64
        ends = cp.asarray(ends.data()).view(cp.int64 if wide else cp.int32)
        return content, ends[self.data.offset() : self.data.offset() + rows + 1]

    def host_sizes(self):
        """RAM으로 내릴 때 (빈 값 표시, 값) 또는 (빈 값 표시, 경계, 바이트)의 크기.

        목록은 (빈 값 표시, 경계), 객체는 (빈 값 표시) 다음에 안쪽 열의 것이 이어진다.
        """
        rows = self.data.size()
        mask = (rows + 7) // 8 if self.data.null_count() else 0
        if pa.types.is_list(self.type):
            return mask, (rows + 1) * 4, *self.items()[0].host_sizes()
        if pa.types.is_struct(self.type):
            return mask, *(size for field in self.fields() for size in field.host_sizes())
        if pa.types.is_boolean(self.type):
            return mask, (rows + 7) // 8
        if self.data.type().id() != plc.TypeId.STRING:
            return mask, rows * self.type.bit_width // 8
        if not rows:
            return mask, 0, 0
        ends = self.bytes()[1]
        return mask, (rows + 1) * (8 if is_array(self.type) else 4), int(ends[-1]) - int(ends[0])

    def largest_text(self):
        """안쪽까지 보아 가장 큰 글자 열의 바이트 수."""
        if pa.types.is_list(self.type):
            return self.items()[0].largest_text()
        if pa.types.is_struct(self.type):
            return max((field.largest_text() for field in self.fields()), default=0)
        if self.data.type().id() != plc.TypeId.STRING or not self.data.size():
            return 0
        if is_array(self.type):
            return 0  # RAM에서는 경계가 없어 2GB를 넘어도 된다.
        ends = self.bytes()[1]
        return int(ends[-1]) - int(ends[0])

    def to_host(self, places):
        """host_sizes()만큼 잡아 둔 자리에 복사하고, 그 자리를 가리키는 Arrow 배열을 준다."""
        if item_types(self.type):
            return self._nested_to_host(iter(places))
        column = self.data
        if column.offset():
            column = column.copy()  # 일부만 보고 있으면 빈 값 표시가 바이트 중간부터 시작한다.
        whole = GpuColumn(column, self.type)
        if pa.types.is_boolean(self.type):
            parts = [plc.transform.bools_to_mask(column)[0]]
        elif is_array(self.type):
            content, ends = whole.bytes()
            parts = [(ends - ends[0]).astype(cp.int64), content[int(ends[0]) :]]
        elif len(places) == 3:
            content, ends = whole.bytes()
            if ends.dtype != cp.int32:
                # 2GB가 넘는 열에서 온 조각이다. Arrow의 글자 열은 경계가 32비트다.
                content, ends = content[int(ends[0]) :], (ends - ends[0]).astype(cp.int32)
            parts = [ends, content]
        else:
            parts = [column.data()]
        for part, place in zip([column.null_mask(), *parts], places, strict=True):
            if len(place):
                cp.asarray(part).view(cp.uint8)[: len(place)].get(out=place)
        buffers = [pa.py_buffer(place) for place in places]
        nulls = column.null_count()
        if not nulls:
            buffers[0] = None
        if is_array(self.type):
            storage = self.type.storage_type
            storage = pa.Array.from_buffers(storage, column.size(), buffers, null_count=nulls)
            return pa.ExtensionArray.from_storage(self.type, storage)
        return pa.Array.from_buffers(self.type, column.size(), buffers, null_count=nulls)

    def as_byte_lists(self):
        """배열 열을 libcudf의 바이트 목록으로. 경계만 새로 만든다."""
        content, ends = self.bytes()
        begin, end = int(ends[0]), int(ends[-1])
        if end - begin >= 2**31:
            raise MemoryError  # 목록의 경계는 32비트다. 행을 나눠 다시 한다.
        ends = from_plain((ends - begin).astype(cp.int32), plc.TypeId.INT32)
        items = from_plain(content[begin:end], plc.TypeId.UINT8)
        whole = self.data.copy() if self.data.null_count() and self.data.offset() else self.data
        mask, nulls = whole.null_mask() if whole.null_count() else None, whole.null_count()
        rows = self.data.size()
        return plc.Column(plc.DataType(plc.TypeId.LIST), rows, None, mask, nulls, 0, [ends, items])

    @classmethod
    def from_byte_lists(cls, column, kind):
        """Parquet에서 읽은 배열 열. libcudf는 파일에 따라 바이트의 목록이나 글자로 읽는다."""
        if column.type().id() == plc.TypeId.STRING:
            return cls(column, kind)
        ends, items = column.children()
        shape = column.size(), items.data(), column.null_mask(), column.null_count()
        return cls(plc.Column(data_type(kind), *shape, column.offset(), [ends]), kind)

    def _nested_to_host(self, places):
        """places는 안쪽 열과 함께 차례로 꺼내 쓰는 iterator다."""
        rows, nulls = self.data.size(), self.data.null_count()
        mask = next(places)
        if nulls:
            valid = self.data
            if valid.offset():
                # 표시가 바이트 중간부터 시작할 수 있다. 안쪽까지 복사하지 않고 표시만 새로 만든다.
                valid = GpuColumn.from_values(self.valid(), pa.bool_(), self.valid()).data
            cp.asarray(valid.null_mask()).view(cp.uint8)[: len(mask)].get(out=mask)
        buffers = [pa.py_buffer(mask) if nulls else None]
        if pa.types.is_list(self.type):
            items, ends = self.items()
            place = next(places)
            ends.view(cp.uint8).get(out=place)
            buffers.append(pa.py_buffer(place))
            inside = [items]
        else:
            inside = self.fields()
        children = []
        for column in inside:
            if item_types(column.type):
                children.append(column._nested_to_host(places))
            else:
                children.append(column.to_host([next(places) for _ in column.host_sizes()]))
        return pa.Array.from_buffers(self.type, rows, buffers, nulls, children=children)

    def to_arrow(self):
        # libcudf에 맡기면 객체의 키 이름을 잃고, 이름이 안 맞는 값은 모두 빈 값이 된다.
        if is_array(self.type) or item_types(self.type):
            if not self.data.size():
                return pa.array([], self.type)
            return self.to_host([np.empty(size, np.uint8) for size in self.host_sizes()])
        array = self.data.to_arrow()
        if pa.types.is_binary(self.type) and pa.types.is_string(array.type):
            array = pa.Array.from_buffers(
                pa.binary(), len(array), array.buffers(), offset=array.offset
            )
        return array.cast(self.type)

    def valid(self):
        if not self.data.null_count():
            present = cp.empty(self.data.size(), cp.bool_)
            present.data.memset(1, present.nbytes)
            return present
        return GpuColumn(plc.unary.is_valid(self.data), pa.bool_()).values()


def from_plain(values, kind):
    """자료형을 맞춰 둔 CuPy 배열을 libcudf의 열로 본다."""
    return plc.Column(plc.DataType(kind), len(values), plc.gpumemoryview(values), None, 0, 0, [])


def _slice(column, first, last):
    if (first, last) == (0, column.size()):
        return column
    return plc.copying.slice(plc.Table([column]), [first, last])[0].columns()[0]


def with_valid(column, valid):
    flags = plc.Column(
        plc.DataType(plc.TypeId.BOOL8), len(valid), plc.gpumemoryview(valid), None, 0, 0, []
    )
    mask, nulls = plc.transform.bools_to_mask(flags)
    return column.with_mask(mask, nulls) if nulls else column


class GpuTable:
    """Arrow RecordBatch 대신 단계 사이를 오간다."""

    def __init__(self, columns, nbytes=None):
        """nbytes는 다른 표의 일부만 볼 때의 크기. 열에게 물으면 그 표 전체의 크기를 답한다."""
        self.columns = columns
        self._nbytes = nbytes
        self.schema = pa.schema([(name, column.type) for name, column in columns.items()])
        self.num_rows = next(iter(columns.values())).data.size()

    @classmethod
    def from_plc(cls, table, schema, nbytes=None):
        columns = zip(schema, table.columns(), strict=True)
        return cls({field.name: GpuColumn(data, field.type) for field, data in columns}, nbytes)

    @classmethod
    def from_arrow(cls, batch):
        return cls(
            {
                name: GpuColumn.from_arrow(column)
                for name, column in zip(batch.schema.names, batch.columns, strict=True)
            }
        )

    @classmethod
    def concat(cls, tables):
        joined = plc.concatenate.concatenate([table.plc() for table in tables])
        return cls.from_plc(joined, tables[0].schema)

    @property
    def nbytes(self):
        if self._nbytes is not None:
            return self._nbytes
        return sum(column.data.device_buffer_size() for column in self.columns.values())

    def column(self, name):
        return self.columns[name]

    def plc(self):
        return plc.Table([column.data for column in self.columns.values()])

    def rows(self, first, last):
        """일부 행만 복사 없이 본다."""
        if (first, last) == (0, self.num_rows):
            return self
        size = self.nbytes * (last - first) // max(self.num_rows, 1)
        return self.from_plc(plc.copying.slice(self.plc(), [first, last])[0], self.schema, size)

    def to_batches(self):
        """RAM으로 내린다. 글자가 아주 많으면 행을 나눠 여러 개로 준다."""
        sizes = [column.host_sizes() for column in self.columns.values()]
        text = max((column.largest_text() for column in self.columns.values()), default=0)
        if text > MOST_TEXT and self.num_rows > 1:
            middle = self.num_rows // 2
            halves = self.rows(0, middle), self.rows(middle, self.num_rows)
            return [batch for half in halves for batch in half.to_batches()]
        return [self._to_batch(sizes)]

    def _to_batch(self, sizes):
        """모든 열을 큰 메모리 한 덩어리에 담는다.

        열마다 메모리를 따로 잡으면 운영체제가 작은 페이지를 수십만 개 만드느라, 열이 많은 표에서는
        복사 자체보다 몇 배 오래 걸린다.
        """
        if self.num_rows == 0:
            columns = [column.to_arrow() for column in self.columns.values()]
            return pa.record_batch(columns, schema=self.schema)
        block = np.empty(sum(_aligned(size) for parts in sizes for size in parts), np.uint8)
        columns = []
        at = 0
        for column, parts in zip(self.columns.values(), sizes, strict=True):
            places = []
            for size in parts:
                places.append(block[at : at + size])
                at += _aligned(size)
            columns.append(column.to_host(places))
        return pa.record_batch(columns, schema=self.schema)


def _aligned(size):
    return -(-size // 64) * 64


# CPU가 이어받아 마무리한 결과를 한 번에 다시 올리는 행의 수.
ROWS_TO_UPLOAD = 1_000_000


def uploaded(batches):
    for batch in batches:
        if isinstance(batch, Mark):
            yield batch
            continue
        for first in range(0, max(batch.num_rows, 1), ROWS_TO_UPLOAD):
            yield GpuTable.from_arrow(batch.slice(first, ROWS_TO_UPLOAD))


def in_ram(tables):
    for table in tables:
        yield from [table] if isinstance(table, Mark) else table.to_batches()
