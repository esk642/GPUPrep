"""formats/fixed_records.py의 read_fields와 같은 계산. 규칙을 바꿀 때는 함께 고친다."""

import cupy as cp
import numpy as np

from gpuprep.arrays import numpy_type
from gpuprep.gpu.columns import number_column, pack_masks
from gpuprep.gpu.kernels import Kernels, launch

UNSIGNED, SIGNED, FLOAT = range(3)

FIELDS = np.dtype(
    [
        *(("out", "u8"), ("at", "i8"), ("size", "i8"), ("kind", "i8"), ("big", "i8")),
        *(("shift", "i8"), ("mask", "u8"), ("out_size", "i8")),
        *(("scaled", "i8"), ("scale", "f8"), ("offset", "f8"), ("scalar_at", "i8")),
        *(("can_miss", "i8"), ("missing", "u8"), ("valid", "u8")),
    ]
)

KERNELS = Kernels(
    f"enum {{ UNSIGNED = {UNSIGNED}, SIGNED = {SIGNED}, FLOAT = {FLOAT} }};\n"
    + r"""
struct Field {
    void *out; i64 at, size, kind, big, shift; u64 mask; i64 out_size;
    i64 scaled; double scale, offset; i64 scalar_at;
    i64 can_miss; u64 missing; u8 *valid;
};
__device__ u64 read(const u8 *from, i64 size, i64 big) {
    u64 value = 0;
    for (i64 i = 0; i < size; ++i) value |= (u64)from[big ? size - 1 - i : i] << (8 * i);
    return value;
}
__device__ i64 with_sign(u64 value, i64 size) {
    const int left = 64 - 8 * (int)size;
    return (i64)(value << left) >> left;
}
// float32의 비트를 double로. CUDA는 아주 작은 float32를 0으로 버려서 정수로 계산한다.
__device__ double widen(u32 bits) {
    if (bits & 0x7F800000) return (double)*(const float *)&bits;
    const double size = (double)(bits & 0x7FFFFF) * 1.401298464324817e-45;
    return bits >> 31 ? -size : size;
}
extern "C" __global__ void read_fields(
    const Field *fields, i64 count, const u8 *data, i64 stride, i64 rows)
{
    const i64 me = THREAD;
    if (me >= count * rows) return;
    const Field &field = fields[me / rows];
    const i64 row = me % rows;
    const u8 *record = data + row * stride;
    u64 raw = read(record + field.at, field.size, field.big);
    if (field.kind == SIGNED) raw = (u64)with_sign(raw, field.size);
    if (field.mask) raw = raw >> field.shift & field.mask;

    double value = 0;
    if (field.kind == FLOAT) value = field.size == 4 ? widen((u32)raw) : *(const double *)&raw;
    if (field.can_miss) {
        const double missing = *(const double *)&field.missing;
        const bool same = field.kind != FLOAT ? raw == field.missing
            : isnan(missing) ? isnan(value) : value == missing;
        field.valid[row] = !same;
    }
    if (field.scaled || field.scalar_at >= 0) {
        if (field.kind == SIGNED) value = (double)(i64)raw;
        if (field.kind == UNSIGNED) value = (double)raw;
        if (field.scaled) { value *= field.scale; value += field.offset; }
        if (field.scalar_at >= 0) {
            const i64 scalar = with_sign(read(record + field.scalar_at, 2, field.big), 2);
            if (scalar > 0) value *= (double)scalar;
            if (scalar < 0) value /= (double)-scalar;
        }
        raw = isnan(value) ? 0x7FF8ULL << 48 : *(const u64 *)&value;
    }
    if (field.out_size == 1) ((u8 *)field.out)[row] = (u8)raw;
    if (field.out_size == 2) ((unsigned short *)field.out)[row] = (unsigned short)raw;
    if (field.out_size == 4) ((u32 *)field.out)[row] = (u32)raw;
    if (field.out_size == 8) ((u64 *)field.out)[row] = raw;
}
"""
)


def read_fields(fields, data, stride, rows):
    """이름마다의 GpuColumn. data는 GPU에 올린 바이트다."""
    if not fields:
        return {}
    table = np.zeros(len(fields), FIELDS)
    outs = [cp.empty(rows, numpy_type(field.type)) for field in fields]
    can_miss = [i for i, field in enumerate(fields) if field.missing is not None]
    valids = cp.empty((len(can_miss), rows), cp.uint8)
    for i, (field, out, row) in enumerate(zip(fields, outs, table, strict=True)):
        dtype = np.dtype(field.dtype)
        row["out"], row["out_size"] = out.data.ptr, out.dtype.itemsize
        row["at"], row["size"], row["big"] = field.at, dtype.itemsize, field.dtype[0] == ">"
        row["kind"] = {"u": UNSIGNED, "i": SIGNED, "f": FLOAT}[dtype.kind]
        row["shift"], row["mask"] = field.shift, field.mask
        row["scaled"] = field.scale is not None
        row["scale"], row["offset"] = field.scale or 0, field.offset
        row["scalar_at"] = -1 if field.scalar_at is None else field.scalar_at
        if field.missing is not None:
            row["can_miss"] = 1
            row["valid"] = valids.data.ptr + can_miss.index(i) * rows
            as_bits = np.float64 if dtype.kind == "f" else np.int64 if dtype.kind == "i" else "u8"
            row["missing"] = np.array(field.missing, as_bits).view(np.uint64)
    launch(
        KERNELS["read_fields"],
        len(fields) * rows,
        *(cp.asarray(table.view(np.uint8)), cp.int64(len(fields)), data),
        *(cp.int64(stride), cp.int64(rows)),
    )
    missing = {}
    if can_miss:
        masks, nulls, _ = pack_masks(valids)
        missing = {i: (masks[k], nulls[k]) for k, i in enumerate(can_miss)}
    return {
        field.name: number_column(out, field.type, *missing.get(i, ()))
        for i, (field, out) in enumerate(zip(fields, outs, strict=True))
    }
