"""gpuprep/spectrum.py와 같은 계산. 규칙을 바꿀 때는 함께 고친다."""

import cupy as cp
import numpy as np
import pyarrow as pa

from gpuprep import audio, spectrum
from gpuprep.arrays import ArrayType, is_array
from gpuprep.gpu.elementary import ELEMENTARY
from gpuprep.gpu.kernels import Kernels, launch
from gpuprep.gpu.table import GpuColumn, with_valid

# 한 번에 계산하는 구간들이 쓸 작업 공간. 값마다 실수와 허수를 두 벌씩, 16바이트를 쓴다.
WORK_BYTES = 128 * 1024 * 1024

KERNELS = Kernels(
    ELEMENTARY
    + f"#define SILENCE {float(audio.SILENCE).hex()}f\n"
    + f"#define FAINTEST {float(spectrum.FAINTEST).hex()}f\n"
    + r"""
__device__ float loud(float value) { return fabsf(value) < SILENCE ? 0.0f : value; }

// 구간 하나가 읽을 곳. left는 구간의 첫 값이 소리의 몇 번째 표본인지다.
struct Frame { i64 begin, length, left; };

extern "C" __global__ void place(
    const i64* begins, const i64* lengths, const i64* ends, i64 rows, i64 step, i64 size, i64 first,
    i64 total, Frame* frames) {
    if (THREAD >= total) return;
    const i64 row = find(ends, rows, first + THREAD);
    Frame& frame = frames[THREAD];
    frame.begin = begins[row];
    frame.length = lengths[row];
    frame.left = (first + THREAD - ends[row]) * step - size / 2;
}

extern "C" __global__ void load(
    const float* samples, const Frame* frames, const float* fade, i64 size, i64 total, float* real,
    float* imaginary) {
    if (THREAD >= total * size) return;
    const Frame& frame = frames[THREAD / size];
    const i64 j = THREAD % size;
    i64 at = frame.left + j;
    if (at < 0 || at >= frame.length) {
        // 양 끝은 거울처럼 뒤집어 잇는다. 창의 절반보다도 짧은 소리는 여러 번 뒤집힌다.
        const i64 around = frame.length > 1 ? 2 * (frame.length - 1) : 1;
        at %= around;
        if (at < 0) at += around;
        if (at >= frame.length) at = around - at;
    }
    real[THREAD] = loud(samples[frame.begin + at]) * fade[j];
    imaginary[THREAD] = 0.0f;
}

extern "C" __global__ void join(
    const float* real, const float* imaginary, const float* cosine, const float* sine, i64 size,
    i64 done, i64 factor, i64 total, float* next_real, float* next_imaginary) {
    const i64 apart = size / (done * factor);
    const i64 each = (done * factor / 2 + 1) * apart;
    if (THREAD >= total * each) return;
    const i64 frame = THREAD / each, k = THREAD % each / apart, j = THREAD % each % apart;
    i64 source = k % done;
    float sign = 1.0f;
    if (source > done / 2) { source = done - source; sign = -1.0f; }
    const i64 from = frame * size + source * apart * factor + j;
    float a = 0.0f, b = 0.0f;
    for (i64 q = 0; q < factor; q++) {
        const i64 turn = k * q * apart % size;
        const float c = cosine[turn], s = sine[turn];
        const float x = real[from + apart * q], y = imaginary[from + apart * q];
        a += x * c - sign * y * s;
        b += x * s + sign * y * c;
    }
    next_real[frame * size + k * apart + j] = loud(a);
    next_imaginary[frame * size + k * apart + j] = loud(b);
}

// FAINTEST부터의 상용로그. NaN과 무한대는 NaN이다.
__device__ float log_10(float value) {
    if (!(value <= 3.4028234663852886e38f)) {
        const u32 nan = 0x7FC00000;
        return *(const float*)&nan;
    }
    return (float)elementary_log(M_LOG10, (double)(value > FAINTEST ? value : FAINTEST));
}

extern "C" __global__ void gather(
    const float* real, const float* imaginary, i64 size, const i64* begins, const i64* ends,
    const float* weights, i64 bands, i64 total, float* out) {
    if (THREAD >= total * bands) return;
    const i64 frame = THREAD / bands, band = THREAD % bands;
    const i64 from = frame * size + begins[band] - ends[band];
    float sum = 0.0f;
    for (i64 i = ends[band]; i < ends[band + 1]; i++) {
        const float x = real[from + i], y = imaginary[from + i];
        sum += (x * x + y * y) * weights[i];
    }
    out[THREAD] = log_10(sum);
}
"""
)


def mel(values, target):
    """소리마다 (구간, 높이) 크기의 배열. 길이가 제각각인 소리면 구간마다 높이의 목록이 든 목록."""
    if not values.data.size():
        return GpuColumn.from_arrow(spectrum.mel(pa.array([], values.type), target))
    valid = values.valid().get()
    if is_array(values.type):
        content, ends = values.bytes()
        dtype = values.type.dtype
        samples = content[: len(content) // dtype.itemsize * dtype.itemsize].view(dtype)
        ends = ends.get() // dtype.itemsize
    else:
        items, ends = values.items()
        samples, ends = items.values(), ends.get()
        if items.data.null_count():
            samples = cp.where(items.valid(), samples, spectrum.NAN)
    samples = samples.astype(cp.float32, copy=False)
    begins, lengths = ends[:-1].astype(np.int64), np.diff(ends).astype(np.int64) * valid
    frames = lengths // target.step
    edges = np.concatenate([[0], np.cumsum(frames)])
    out = cp.empty((int(edges[-1]), target.bands), cp.float32)
    if not is_array(values.type) and out.size >= 2**31:
        raise MemoryError  # 목록의 경계는 32비트다. 행을 나눠 다시 한다.
    _draw(samples, *map(cp.asarray, (begins, lengths, edges)), target, out)

    if is_array(values.type):
        kind = ArrayType(target.shape(*values.type.shape), "float32")
        return GpuColumn.from_present(out.ravel().view(cp.uint8), valid, kind)
    bands = cp.arange(len(out) + 1, dtype=cp.int32) * target.bands
    inside = GpuColumn.from_items(GpuColumn.from_values(out.ravel(), pa.float32()), bands)
    column = GpuColumn.from_items(inside, cp.asarray(edges, cp.int32))
    if valid.all():
        return column
    return GpuColumn(with_valid(column.data, cp.asarray(valid)), column.type)


def _draw(samples, begins, lengths, edges, target, out):
    """모든 소리의 구간을 이어 센 순서대로 out에 적는다. 긴 소리 하나도 구간마다 나눠 한다."""
    used = spectrum.plan(target)
    fade, cosine, sine, weights = map(cp.asarray, (used.fade, used.cos, used.sin, used.weights))
    bank = cp.asarray(used.begins), cp.asarray(used.ends), weights, cp.int64(target.bands)
    size, rows = target.window, len(lengths)
    at_once = max(WORK_BYTES // (16 * size), 1)
    for first in range(0, len(out), at_once):
        total = min(at_once, len(out) - first)
        frames = cp.empty((total, 3), cp.int64)
        sizes = map(cp.int64, (rows, target.step, size, first, total))
        launch(KERNELS["place"], total, begins, lengths, edges, *sizes, frames)
        now, later = ([cp.empty(total * size, cp.float32) for _ in range(2)] for _ in range(2))
        sizes = cp.int64(size), cp.int64(total)
        launch(KERNELS["load"], total * size, samples, frames, fade, *sizes, *now)
        done = 1
        for factor in used.factors.tolist():
            threads = total * (done * factor // 2 + 1) * (size // (done * factor))
            sizes = map(cp.int64, (size, done, factor, total))
            launch(KERNELS["join"], threads, *now, cosine, sine, *sizes, *later)
            now, later = later, now
            done *= factor
        ends = cp.int64(total), out[first:]
        launch(KERNELS["gather"], total * target.bands, *now, cp.int64(size), *bank, *ends)
