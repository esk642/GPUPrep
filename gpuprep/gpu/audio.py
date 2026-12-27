"""gpuprep/audio.py와 같은 계산. 규칙을 바꿀 때는 함께 고친다.

WAV는 바이트를 그대로 올려 GPU가 읽는다. 압축된 형식은 CPU가 풀고, 시간이 가장 많이 드는 표본 수
바꾸기를 GPU가 한다.
"""

import cupy as cp
import numpy as np
import pyarrow as pa
import pylibcudf as plc

from gpuprep import audio
from gpuprep.arrays import ArrayType
from gpuprep.audio_heads import BEGIN, CHANNELS, FRAMES, KIND, RATE, U8, read_heads
from gpuprep.file_bytes import check, each
from gpuprep.gpu.kernels import FLOAT32, Kernels, launch
from gpuprep.gpu.table import GpuColumn, from_plain, with_valid

# 한 번에 다루는 표본과 가중치의 수. 하나가 4바이트다. 압축된 소리는 푼 것이 RAM에도 있어서 더 적다.
WORK_FRAMES = 512 * 1024 * 1024 // 4
HOST_FRAMES = 128 * 1024 * 1024 // 4

# CPU가 풀어서 올린 표본. audio_heads.py의 kind 다음 번호다.
DECODED = 7

NAMES = (
    *("kind", "channels", "begin", "frames"),
    *("up", "down", "reach", "table"),  # table은 가중치가 전체에서 몇 번째부터인지
    "out",  # 결과를 적을 자리
)

KERNELS = Kernels(
    f"struct Sound {{ long long {', '.join(NAMES)}; }};\n"
    f"#define SILENCE {int(np.float32(audio.SILENCE).view(np.uint32))}u\n"
    f"enum {{ U8 = {U8}, S16, S24, S32, F32, F64, DECODED }};\n"
    + FLOAT32
    + r"""
__device__ double sample(const u8* data, i64 at, i64 kind) {
    static const int WIDTHS[] = {0, 1, 2, 3, 4, 4, 8};
    const int size = WIDTHS[kind];
    u64 word = 0;
    for (int i = 0; i < size; i++) word |= (u64)data[at + i] << (8 * i);
    if (kind == U8) return ((double)word - 128.0) / 128.0;
    if (kind == F32) return widen((unsigned int)word);
    if (kind == F64) return *(const double*)&word;
    const int bits = 8 * size;
    const i64 whole = (i64)(word << (64 - bits)) >> (64 - bits);
    return (double)whole / (double)(1LL << (bits - 1));
}

// 바꿀 소리에서는 SILENCE보다 작은 값을 0으로 둔다.
__device__ unsigned int kept(unsigned int bits, i64 reach) {
    return reach && (bits & 0x7FFFFFFF) < SILENCE ? 0 : bits;
}

extern "C" __global__ void mix(
    const Sound* sounds, const i64* starts, i64 count, i64 total, const u8* data,
    const unsigned int* decoded, unsigned int* out) {
    const i64 at = THREAD;
    if (at >= total) return;
    const i64 number = find(starts, count, at);
    const Sound& s = sounds[number];
    const i64 frame = at - starts[number] - s.reach;
    if (frame < 0 || frame >= s.frames) { out[at] = 0; return; }
    if (s.kind == DECODED) { out[at] = kept(decoded[s.begin + frame], s.reach); return; }
    const i64 size = s.kind == F64 ? 8 : s.kind == F32 ? 4 : s.kind;
    double sum = 0.0;
    for (i64 c = 0; c < s.channels; c++)
        sum += sample(data, s.begin + (frame * s.channels + c) * size, s.kind);
    out[at] = kept(narrow(sum / (double)s.channels), s.reach);
}

extern "C" __global__ void resample(
    const Sound* sounds, const i64* starts, const i64* ends, i64 count, i64 total,
    const unsigned int* samples, const float* tables, unsigned int* out, u8* bad) {
    const i64 at = THREAD;
    if (at >= total) return;
    const i64 number = find(ends, count, at);
    const Sound& s = sounds[number];
    const i64 n = at - ends[number];
    const unsigned int* from = samples + starts[number];
    unsigned int bits;
    if (!s.reach) {
        bits = from[n];
    } else {
        // 양 끝에 0이 reach개씩 있다.
        const float* x = (const float*)from + n * s.down / s.up + 1;
        const float* weights = tables + s.table + n * s.down % s.up * 2 * s.reach;
        // 가중치는 16바이트 단위로 놓여 있어 네 개씩 읽는다. 하나씩 읽으면 두 배 넘게 느리다.
        const float4* v = (const float4*)weights;
        const i64 q = s.reach / 2, r = q / 4;
#define SUM(j, i, m) ((x[j] * v[i].m + x[j + q] * v[i + r].m) \
                      + (x[j + 2 * q] * v[i + 2 * r].m + x[j + 3 * q] * v[i + 3 * r].m))
        float a = 0, b = 0, c = 0, d = 0, e = 0, f = 0, g = 0, h = 0;
        for (const float4* end = v + r; v < end; v += 2, x += 8) {
            a += SUM(0, 0, x); b += SUM(1, 0, y); c += SUM(2, 0, z); d += SUM(3, 0, w);
            e += SUM(4, 1, x); f += SUM(5, 1, y); g += SUM(6, 1, z); h += SUM(7, 1, w);
        }
        const float sum = ((a + b) + (c + d)) + ((e + f) + (g + h));
        bits = *(const unsigned int*)&sum;
    }
    if ((bits & 0x7F800000) == 0x7F800000) bad[number] = 1;
    out[s.out + n] = bits;
}
"""
)


def resampled(values, target):
    """(소리마다 (count,) 크기의 배열이나 목록, CPU의 도움을 받았는지)."""
    count = target.count
    rows = values.data.size()
    if not rows:
        kind = pa.list_(pa.float32()) if count is None else ArrayType((count,), "float32")
        return GpuColumn.from_arrow(pa.array([], kind)), False
    content, ends = values.bytes()
    on_host = values.to_arrow()
    valid = on_host.is_valid().to_numpy(zero_copy_only=False)
    data, heads = read_heads(on_host)
    direct, others, problems = audio.sorted_out(valid, heads, target)
    # 열의 일부만 보고 있으면 GPU에 있는 바이트는 다른 자리에서 시작한다.
    moved = int(ends[0]) - int(np.frombuffer(on_host.buffers()[1], np.int32)[on_host.offset])

    result = _Lists(rows) if count is None else _Rows(rows, count)
    for some in _batches(direct, heads, target):
        kinds, channels, begins, frames, rates = heads[some][
            :, [KIND, CHANNELS, BEGIN, FRAMES, RATE]
        ].T
        sounds = some, kinds, channels, begins + moved, frames.tolist(), rates.tolist()
        _change(sounds, content, None, target, result, problems)

    waiting, left = iter(others), len(others)
    while left:
        found, sizes = {}, []

        def work(row, found=found, sizes=sizes):
            rates, blocks = zip(*audio.decoded(data, heads[row], target), strict=True)
            found[row] = np.concatenate(blocks), rates[0]
            sizes.append(len(found[row][0]))

        broken = each(waiting, work, lambda sizes=sizes: sum(sizes) >= HOST_FRAMES)
        problems |= broken
        left -= len(found) + len(broken)
        if not found:
            continue
        some = sorted(found)
        frames = [len(found[row][0]) for row in some]
        begins = np.cumsum([0, *frames[:-1]])
        samples = cp.asarray(np.concatenate([found[row][0] for row in some]))
        rates = [found[row][1] for row in some]
        ones = np.ones(len(some), np.int64)
        sounds = some, ones * DECODED, ones, begins, frames, rates
        _change(sounds, content, samples, target, result, problems)

    check(problems, target)
    valid[list(problems)] = False
    return result.column(valid), len(others) > 0


def _batches(rows, heads, target):
    """작업 공간에 들어가는 만큼씩 나눈 행들. rows에는 1초의 표본 수가 같은 것끼리 이어져 있다."""
    some, size, rate = [], 0, None
    for row in rows:
        frames, new_rate = heads[row, [FRAMES, RATE]].tolist()
        used = audio.weights(new_rate, target.rate)
        need = frames + 2 * used.reach + target.length(frames, new_rate)
        table = used.up * 2 * used.reach  # 소리보다 클 때도 있다.
        if some and size + need + (table if new_rate != rate else 0) > WORK_FRAMES:
            yield some
            some, size, rate = [], 0, None
        some.append(row)
        size += need + (table if new_rate != rate else 0)
        rate = new_rate
    if some:
        yield some


def _change(sounds, content, decoded, target, result, problems):
    """소리 여러 개의 표본 수를 바꿔 result에 적는다."""
    rows, kinds, channels, begins, frames, rates = sounds
    count = len(rows)
    lengths = [target.length(n, rate) for n, rate in zip(frames, rates, strict=True)]
    out, places = result.place(rows, lengths)
    tables, where, size = [], {}, 0
    for rate in dict.fromkeys(rates):
        table = audio.weights(rate, target.rate).table
        where[rate] = size
        tables.append(table.ravel())
        size += table.size
    used = [audio.weights(rate, target.rate) for rate in rates]
    info = np.stack(
        [
            *(kinds, channels, begins, np.array(frames)),
            *(np.array([getattr(one, name) for one in used]) for name in ("up", "down", "reach")),
            np.array([where[rate] for rate in rates]),
            places,
        ],
        1,
    ).astype(np.int64)
    info = cp.asarray(np.ascontiguousarray(info))
    padded = [n + 2 * one.reach for n, one in zip(frames, used, strict=True)]
    starts = np.cumsum([0, *padded], dtype=np.int64)
    ends = np.cumsum([0, *lengths], dtype=np.int64)
    total_in, total_out = int(starts[-1]), int(ends[-1])
    starts, ends = cp.asarray(starts), cp.asarray(ends)
    if decoded is None:
        decoded = cp.empty(0, cp.float32)

    samples = cp.empty(total_in, cp.float32)
    head = info, starts, cp.int64(count), cp.int64(total_in)
    launch(KERNELS["mix"], total_in, *head, content, decoded, samples)
    bad = cp.zeros(count, cp.uint8)
    launch(
        *(KERNELS["resample"], total_out, info, starts, ends, cp.int64(count)),
        *(cp.int64(total_out), samples, cp.asarray(np.concatenate(tables)), out, bad),
    )
    for i in np.flatnonzero(bad.get()).tolist():
        problems[rows[i]] = audio.NOT_NUMBERS


class _Rows:
    """길이를 맞춘 결과. 처음부터 0으로 채워 두고 소리가 있는 데까지만 적는다."""

    def __init__(self, rows, count):
        self._count = count
        self._values = cp.zeros((rows, count), cp.float32)

    def place(self, rows, lengths):
        return self._values, np.array(rows, np.int64) * self._count

    def column(self, valid):
        kind = ArrayType((self._count,), "float32")
        return GpuColumn.from_rows(self._values.view(cp.uint8), valid, kind)


class _Lists:
    """길이가 제각각인 결과. 처리한 순서대로 쌓고 마지막에 행의 순서로 놓는다."""

    def __init__(self, rows):
        self._rows = rows
        self._order = []
        self._lengths = []
        self._parts = []

    def place(self, rows, lengths):
        self._order += rows
        self._lengths += lengths
        self._parts.append(cp.empty(sum(lengths), cp.float32))
        return self._parts[-1], np.cumsum([0, *lengths[:-1]])

    def column(self, valid):
        if sum(self._lengths) >= 2**31:
            raise MemoryError  # 목록의 경계는 32비트다. 행을 나눠 다시 한다.
        items = cp.concatenate(self._parts or [cp.empty(0, cp.float32)])
        self._parts = []
        # 풀지 못한 행은 빈 목록으로 뒤에 붙여 두고 가져온다.
        ends = np.cumsum([0, *self._lengths, 0], dtype=np.int64).astype(np.int32)
        lists = GpuColumn.from_items(GpuColumn.from_values(items, pa.float32()), cp.asarray(ends))
        places = np.full(self._rows, len(self._order), np.int32)
        places[self._order] = np.arange(len(self._order))
        places[~valid] = len(self._order)
        if len(self._order) != self._rows or not valid.all() or (np.diff(places) != 1).any():
            index = from_plain(cp.asarray(places), plc.TypeId.INT32)
            keep = plc.copying.OutOfBoundsPolicy.DONT_CHECK
            data = plc.copying.gather(plc.Table([lists.data]), index, keep).columns()[0]
        else:
            data = plc.copying.slice(plc.Table([lists.data]), [0, self._rows])[0].columns()[0]
        if not valid.all():
            data = with_valid(data, cp.asarray(valid))
        return GpuColumn(data, lists.type)
