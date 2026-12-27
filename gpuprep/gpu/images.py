"""gpuprep/images.py와 같은 계산. 규칙을 바꿀 때는 함께 고친다.

흔한 JPEG은 파일의 바이트를 그대로 올려 압축을 푸는 것부터 GPU가 한다. NVIDIA의 nvJPEG은 Pillow가
쓰는 libjpeg-turbo와 값이 1씩 다른 자리가 있어서 쓰지 않았다. 여기의 계산은 모두 libjpeg과 Pillow의
정수 계산을 그대로 옮긴 것이라 결과가 비트까지 같다.

압축된 그림 하나는 처음부터 차례로 풀어야 해서 스레드 하나가 맡고, 대신 수천 장을 함께 푼다. 그래서
큰 사진 몇 장은 CPU가 더 빠르다. 흔하지 않은 모양과 큰 사진은 CPU의 Pillow에 맡긴다.
"""

import cupy as cp
import numpy as np
import pyarrow as pa

from gpuprep import images, jpeg
from gpuprep.arrays import ArrayType
from gpuprep.gpu.kernels import BLOCK, Kernels, launch
from gpuprep.gpu.table import GpuColumn

# 한 번에 푸는 그림들이 쓸 작업 공간.
WORK_BYTES = 512 * 1024 * 1024

# GPU 스레드 하나는 압축을 CPU 전체의 약 90분의 1 속도로 푼다. CPU는 압축된 크기와 상관없이 그림마다
# 75KB를 더 푸는 만큼의 시간이 든다. RTX 5060 Ti와 6코어 CPU에서 잰 값이다.
GPU_TIMES = 90
CPU_EXTRA = 75_000

# 줄이는 정도가 이보다 심하면 한 점에 더할 점이 많아진다. 아주 길쭉한 그림뿐이라 CPU에 맡긴다.
MOST_TAPS = 32

# 커널이 읽는 그림마다의 숫자. 앞부분은 jpeg.FIELDS와 같다.
MORE = (
    "blocks",  # 이 그림의 첫 블록이 전체에서 몇 번째인지
    "blocks_1",
    "blocks_2",
    "wide",  # 한 줄에 있는 블록의 수
    "wide_1",
    "units_across",  # 묶음(MCU)의 수
    "units_down",
    "line",  # 가로로 줄인 줄들이 전체에서 몇 번째부터인지
    "top",  # 그중 첫 줄이 그림의 몇 번째 줄인지
    "upright_width",
    "lines",
    "out",  # 결과의 몇 번째 행인지
)
NAMES = (*jpeg.FIELDS, *MORE)

KERNELS = Kernels(
    f"struct Picture {{ long long {', '.join(NAMES)}; }};\n"
    f"#define FAST_BITS {jpeg.FAST_BITS}\n#define FAST {jpeg.FAST}\n"
    f"#define CODE_SIZE {jpeg.CODE_SIZE}\n#define CODES {jpeg.CODES}\n#define TAPS {MOST_TAPS}\n"
    f"#define SPREAD {BLOCK // 8}\n"
    f"__device__ const int NATURAL[64] = {{{', '.join(map(str, jpeg.NATURAL))}}};\n"
    + r"""
struct Bits {
    const u8 *at, *stop;
    u64 held;     // 앞쪽(높은 자리)부터 쓴다.
    int count;    // held에 있는 비트의 수
    int padding;  // 그중 데이터가 끝나서 0으로 채운 것
};
__device__ void fill(Bits &bits) {
    while (bits.count <= 56) {
        u64 next = 0;
        if (bits.at < bits.stop && bits.at[0] != 0xFF) {
            next = *bits.at++;
        } else if (bits.at + 1 < bits.stop && bits.at[1] == 0) {
            next = 0xFF;
            bits.at += 2;
        } else {
            bits.padding += 8;
        }
        bits.held |= next << (56 - bits.count);
        bits.count += 8;
    }
}
__device__ int take(Bits &bits, int size) {
    if (!size) return 0;
    const int value = (int)(bits.held >> (64 - size));
    bits.held <<= size;
    bits.count -= size;
    return value;
}
__device__ int symbol(Bits &bits, const int *table, bool &bad) {
    const int quick = table[bits.held >> (64 - FAST_BITS)];
    if (quick) {
        take(bits, quick >> 8);
        return quick & 255;
    }
    const int code = (int)(bits.held >> 48);
    const int *longest = table + FAST, *first = longest + 18, *values = first + 17;
    int size = FAST_BITS + 1;
    while (code >= longest[size]) ++size;
    if (size > 16) { bad = true; return 0; }
    take(bits, size);
    return values[(first[size] + (code >> (16 - size))) & 255];
}
__device__ int signed_value(Bits &bits, int size) {
    const int value = take(bits, size);
    return size && value < (1 << (size - 1)) ? value - (1 << size) + 1 : value;
}
// 남은 비트가 없고 바로 다음이 기다리던 표시인지.
__device__ bool at_marker(Bits &bits, int marker) {
    fill(bits);
    const int left = bits.count - bits.padding;
    return left >= 0 && left < 8 && bits.at + 1 < bits.stop && bits.at[1] == marker;
}

// 압축된 비트를 블록마다 64개의 계수로 푼다. 그림 하나를 스레드 하나가 맡는다.
extern "C" __global__ void unpack(
    const Picture *pictures, i64 count, const u8 *data, const int *tables, short *coefficients,
    u8 *good)
{
    // 그림마다 하는 일이 달라서, 함께 움직이는 32개 스레드에 그림을 몰아넣으면 서로를 기다린다.
    if (THREAD % SPREAD) return;
    const i64 me = THREAD / SPREAD;
    if (me >= count) return;
    const Picture p = pictures[me];
    const int *mine = tables + me * CODES * CODE_SIZE;
    Bits bits = {data + p.scan, data + p.stop, 0, 0, 0};
    int before[3] = {0, 0, 0};
    bool bad = false;
    i64 until = p.restart, marker = 0;
    good[me] = 0;
    for (i64 unit = 0; unit < p.units_across * p.units_down; ++unit) {
        if (p.restart && !until) {
            if (!at_marker(bits, 0xD0 + (int)(marker++ & 7))) return;
            bits.at += 2;
            bits.held = 0;
            bits.count = bits.padding = 0;
            before[0] = before[1] = before[2] = 0;
            until = p.restart;
        }
        --until;
        const i64 x = unit % p.units_across, y = unit / p.units_across;
        const int bright = (int)(p.across * p.down);
        const int blocks = p.colors == 1 ? 1 : bright + 2;
        for (int b = 0; b < blocks; ++b) {
            const int color = b < bright ? 0 : b - bright + 1;
            i64 block;
            if (color) block = (color == 1 ? p.blocks_1 : p.blocks_2) + y * p.wide_1 + x;
            else block = p.blocks + (y * p.down + b / p.across) * p.wide + x * p.across
                + b % p.across;
            short *out = coefficients + 64 * block;
            const int *dc = mine + (color ? CODE_SIZE : 0), *ac = dc + 2 * CODE_SIZE;
            fill(bits);
            const int size = symbol(bits, dc, bad);
            if (bad || size > 11) return;
            before[color] += signed_value(bits, size);
            out[0] = (short)before[color];
            for (int k = 1; k < 64; ++k) {
                if (bits.count < 32) fill(bits);
                const int pair = symbol(bits, ac, bad);
                if (bad) return;
                const int skip = pair >> 4, wide = pair & 15;
                if (!wide) {
                    if (skip != 15) break;
                    k += 15;
                    continue;
                }
                k += skip;
                if (k > 63) return;
                out[NATURAL[k]] = (short)signed_value(bits, wide);
            }
            if (bits.count < bits.padding) return;
        }
    }
    good[me] = at_marker(bits, 0xD9);
}

__device__ u8 clamp(int value) { return value < 0 ? 0 : value > 255 ? 255 : value; }

// libjpeg의 jidctint.c(ISLOW)와 같은 정수 계산. 8개를 stride 간격으로 읽고 쓴다.
__device__ void transform(int *v, int stride, int shift, int extra) {
    int z2 = v[2 * stride], z3 = v[6 * stride];
    int z1 = (z2 + z3) * 4433;
    int t2 = z1 - z3 * 15137, t3 = z1 + z2 * 6270;
    z2 = v[0]; z3 = v[4 * stride];
    int t0 = (z2 + z3) * 8192, t1 = (z2 - z3) * 8192;
    const int a0 = t0 + t3, a3 = t0 - t3, a1 = t1 + t2, a2 = t1 - t2;
    t0 = v[7 * stride]; t1 = v[5 * stride]; t2 = v[3 * stride]; t3 = v[stride];
    z1 = t0 + t3; z2 = t1 + t2; z3 = t0 + t2;
    int z4 = t1 + t3;
    const int z5 = (z3 + z4) * 9633;
    t0 *= 2446; t1 *= 16819; t2 *= 25172; t3 *= 12299;
    z1 *= -7373; z2 *= -20995; z3 = z3 * -16069 + z5; z4 = z4 * -3196 + z5;
    t0 += z1 + z3; t1 += z2 + z4; t2 += z2 + z3; t3 += z1 + z4;
    const int half = (1 << (shift - 1)) + extra;
    v[0] = (a0 + t3 + half) >> shift;          v[7 * stride] = (a0 - t3 + half) >> shift;
    v[stride] = (a1 + t2 + half) >> shift;     v[6 * stride] = (a1 - t2 + half) >> shift;
    v[2 * stride] = (a2 + t1 + half) >> shift; v[5 * stride] = (a2 - t1 + half) >> shift;
    v[3 * stride] = (a3 + t0 + half) >> shift; v[4 * stride] = (a3 - t0 + half) >> shift;
}

// libjpeg-turbo는 여기까지를 16비트로 계산한다. 멀쩡한 그림은 넘치지 않는다. 넘치면 CPU에 맡긴다.
__device__ bool fits(const int *v, int stride) {
    bool good = true;
    for (int i = 0; i < 4; ++i) {
        // 더한 값이 32비트마저 넘치는 그림도 있어서 부호 없이 더한다.
        const u32 a = abs(v[i * stride]), b = abs(v[(i + 4) * stride]);
        good &= a + b < 32768u;
    }
    return good;
}

// 블록 하나의 계수를 8x8의 밝기로. starts는 그림의 색마다 첫 블록이다.
extern "C" __global__ void draw_blocks(
    const Picture *pictures, const i64 *starts, i64 planes, i64 blocks, const int *steps,
    const short *coefficients, u8 *samples, u8 *good)
{
    const i64 me = THREAD;
    if (me >= blocks) return;
    const i64 plane = find(starts, planes, me), color = plane % 3;
    const Picture &p = pictures[plane / 3];
    const int *step = steps + (plane / 3 * 2 + (color > 0)) * 64;
    const short *in = coefficients + 64 * me;
    int v[64];
    bool fine = true;
    for (int i = 0; i < 64; ++i) v[i] = in[i] * step[i];
    for (int i = 0; i < 8; ++i) {
        fine &= fits(v + i, 8);
        transform(v + i, 8, 11, 0);
    }
    for (int i = 0; i < 8; ++i) {
        fine &= fits(v + 8 * i, 1);
        transform(v + 8 * i, 1, 18, 128 << 18);
    }
    if (!fine) good[plane / 3] = 0;
    const i64 number = me - starts[plane], wide = color ? p.wide_1 : p.wide;
    u8 *out = samples + 64 * starts[plane] + number / wide * wide * 64 + number % wide * 8;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) out[y * wide * 8 + x] = clamp(v[8 * y + x]);
}

__device__ i64 within(i64 value, i64 size) {
    return value < 0 ? 0 : value >= size ? size - 1 : value;
}

// 성기게 적힌 색을 늘린다. libjpeg의 "fancy upsampling"과 같다.
__device__ int color_at(const Picture &p, const u8 *plane, i64 x, i64 y) {
    const i64 stride = p.wide_1 * 8;
    if (p.across == 1) return plane[y * stride + x];
    const i64 width = (p.width + 1) / 2, cx = x / 2;
    const i64 beside = within(x & 1 ? cx + 1 : cx - 1, width);
    if (p.down == 1) {
        const u8 *line = plane + y * stride;
        return (3 * line[cx] + line[beside] + (x & 1 ? 2 : 1)) >> 2;
    }
    const i64 height = (p.height + 1) / 2, cy = y / 2;
    const u8 *near = plane + cy * stride;
    const u8 *far = plane + within(y & 1 ? cy + 1 : cy - 1, height) * stride;
    const int here = 3 * near[cx] + far[cx], there = 3 * near[beside] + far[beside];
    return (3 * here + there + (x & 1 ? 7 : 8)) >> 4;
}
// 바로 세운 그림의 (x, y)에 있는 RGB.
__device__ void pixel(const Picture &p, const u8 *samples, i64 x, i64 y, int *rgb) {
    i64 sx = x, sy = y;
    if (p.turn >= 5) { sx = y; sy = x; }
    if (p.turn == 2 || p.turn == 3 || p.turn == 7 || p.turn == 8) sx = p.width - 1 - sx;
    if (p.turn == 3 || p.turn == 4 || p.turn == 6 || p.turn == 7) sy = p.height - 1 - sy;
    const int bright = samples[64 * p.blocks + sy * p.wide * 8 + sx];
    if (p.colors == 1) { rgb[0] = rgb[1] = rgb[2] = bright; return; }
    const int blue = color_at(p, samples + 64 * p.blocks_1, sx, sy) - 128;
    const int red = color_at(p, samples + 64 * p.blocks_2, sx, sy) - 128;
    rgb[0] = clamp(bright + ((91881 * red + 32768) >> 16));
    rgb[1] = clamp(bright + ((-22554 * blue - 46802 * red + 32768) >> 16));
    rgb[2] = clamp(bright + ((116130 * blue + 32768) >> 16));
}

// 결과의 점마다 원본의 어디부터 몇 점을 얼마씩 더할지. Pillow의 Resample.c와 같다.
struct Taps { int first, count, weight[TAPS]; };
__device__ double triangle(double x) {
    if (x < 0) x = -x;
    return x < 1 ? 1 - x : 0;
}
extern "C" __global__ void weigh(
    const Picture *pictures, const float *boxes, i64 count, i64 wide, i64 high, Taps *taps)
{
    const i64 me = THREAD;
    if (me >= count * (wide + high)) return;
    const i64 number = me / (wide + high), place = me % (wide + high);
    const bool down = place >= wide;
    const Picture &p = pictures[number];
    const float begin = boxes[4 * number + down], end = boxes[4 * number + 2 + down];
    const int size = (int)(down ? p.lines : p.upright_width);
    const double scale = (double)(end - begin) / (double)(down ? high : wide);
    const double support = scale < 1 ? 1 : scale;
    const double center = begin + ((double)(down ? place - wide : place) + 0.5) * scale;
    int first = (int)(center - support + 0.5), last = (int)(center + support + 0.5);
    if (first < 0) first = 0;
    if (last > size) last = size;
    const double inverse = 1.0 / support;
    double total = 0;
    for (int i = first; i < last; ++i) total += triangle((i - center + 0.5) * inverse);
    Taps &out = taps[me];
    out.first = first;
    out.count = last - first;
    for (int i = first; i < last && i - first < TAPS; ++i) {
        double weight = triangle((i - center + 0.5) * inverse);
        if (total != 0) weight /= total;
        out.weight[i - first] = (int)(0.5 + weight * 4194304);
    }
}
#define HALF (1 << 21)

// images.py의 _fitted와 같은 순서로 줄인다. 사이에 8비트로 반올림하는 것까지 Pillow와 같다.
extern "C" __global__ void narrow_lines(
    const Picture *pictures, const i64 *starts, i64 count, i64 lines, i64 wide, i64 high,
    const Taps *taps, const u8 *samples, u8 *out)
{
    const i64 me = THREAD;
    if (me >= lines * wide) return;
    const i64 line = me / wide, number = find(starts, count, line);
    const Picture &p = pictures[number];
    const i64 y = p.top + line - starts[number];
    const Taps &tap = taps[number * (wide + high) + me % wide];
    int total[3] = {HALF, HALF, HALF}, rgb[3];
    for (int i = 0; i < tap.count; ++i) {
        pixel(p, samples, tap.first + i, y, rgb);
        for (int c = 0; c < 3; ++c) total[c] += rgb[c] * tap.weight[i];
    }
    for (int c = 0; c < 3; ++c) out[3 * me + c] = clamp(total[c] >> 22);
}
extern "C" __global__ void shorten(
    const Picture *pictures, i64 count, i64 wide, i64 high, const Taps *taps, const u8 *lines,
    u8 *out)
{
    const i64 me = THREAD;
    if (me >= count * wide * high) return;
    const i64 number = me / (wide * high), y = me / wide % high, x = me % wide;
    const Picture &p = pictures[number];
    const Taps &tap = taps[number * (wide + high) + wide + y];
    const u8 *in = lines + 3 * ((p.line + tap.first) * wide + x);
    int total[3] = {HALF, HALF, HALF};
    for (int i = 0; i < tap.count; ++i)
        for (int c = 0; c < 3; ++c) total[c] += in[3 * wide * i + c] * tap.weight[i];
    u8 *to = out + 3 * (p.out * wide * high + y * wide + x);
    for (int c = 0; c < 3; ++c) to[c] = clamp(total[c] >> 22);
}
extern "C" __global__ void clear(u64 *out, i64 count) { if (THREAD < count) out[THREAD] = 0; }
"""
)


def resized(values, target):
    """(그림마다 (세로, 가로, 3) 크기의 RGB 배열, CPU의 도움을 받았는지)."""
    kind = ArrayType(target.shape)
    count = values.data.size()
    if not count:
        return GpuColumn.from_arrow(pa.array([], kind)), False
    content, ends = values.bytes()
    on_host = values.to_arrow()
    data = np.frombuffer(on_host.buffers()[2] or b"", np.uint8)
    host_ends = np.frombuffer(on_host.buffers()[1], np.int32)[on_host.offset :][: count + 1]
    present = on_host.is_valid().to_numpy(zero_copy_only=False)

    plan = _plan(jpeg.read_heads(data, host_ends), target)
    # 열의 일부만 보고 있으면 GPU에 있는 바이트는 다른 자리에서 시작한다.
    moved = int(ends[0]) - int(host_ends[0])
    out = cp.empty((count, target.nbytes), cp.uint8)
    done = np.zeros(count, np.bool_)
    for numbers in _batches(plan, target):
        tables = jpeg.read_tables(data, host_ends, numbers)
        good = _draw(numbers, plan, tables, content, moved, target, out)
        done[numbers[good]] = True

    left = np.flatnonzero(present & ~done)
    if len(left):
        rows = np.empty((len(left), target.nbytes), np.uint8)
        problems = images.draw(on_host.take(pa.array(left)), target, rows)
        out[cp.asarray(left)] = cp.asarray(rows)
        done[np.delete(left, list(problems))] = True
    return GpuColumn.from_rows(out, done, kind), len(left) > 0


class _Plan:
    """GPU가 풀 그림들. 배열은 모두 전체 그림의 번호로 찾는다."""


def _plan(info, target):
    plan = _Plan()
    count = len(info)
    field = {name: info[:, i] for i, name in enumerate(jpeg.FIELDS)}
    plan.boxes = np.zeros((count, 4), np.float32)
    plan.lines = np.zeros((count, 2), np.int64)
    plan.widths = np.zeros(count, np.int64)
    usable = []
    for i in np.flatnonzero(field["usable"]).tolist():
        turn = int(field["turn"][i])
        size = int(field["width"][i]), int(field["height"][i])
        width, height = images.upright(size, turn)
        smallest = target.smallest(width, height)
        if width * height > images.MOST_PIXELS:
            continue  # 받지 않는 크기다. 이유는 CPU가 알린다.
        if min(width // smallest[0], height // smallest[1]) >= 2:
            continue  # Pillow가 작게 풀 큰 사진이다.
        box = target.box(width, height)
        across, down = (box[2] - box[0]) / target.width, (box[3] - box[1]) / target.height
        if max(across, down) * 2 + 2 > MOST_TAPS:
            continue
        first, last = plan.lines[i] = target.lines(width, height)
        plan.boxes[i] = box[0], box[1] - first, box[2], box[3] - first
        plan.widths[i] = width
        usable.append(i)
    plan.usable = np.array(usable, np.int64)
    plan.info = info
    plan.units_across = -(-field["width"] // (8 * np.maximum(field["across"], 1)))
    plan.units_down = -(-field["height"] // (8 * np.maximum(field["down"], 1)))
    units = plan.units_across * plan.units_down
    plan.bright = units * field["across"] * field["down"]
    plan.color = np.where(field["colors"] == 3, units, 0)
    return plan


def _batches(plan, target):
    """작업 공간에 들어가는 만큼씩 나눈 그림의 번호. CPU가 푸는 편이 빠른 그림은 뺀다."""
    sizes = plan.info[:, jpeg.F_STOP] - plan.info[:, jpeg.F_SCAN]
    # 함께 푸는 시간은 그중 가장 큰 그림이 정하므로, 크기가 비슷한 것끼리 묶는다.
    order = plan.usable[np.argsort(-sizes[plan.usable], kind="stable")]
    # 값 하나에 계수 2바이트와 밝기 1바이트가 든다. 계수를 버린 자리에 줄이는 데 쓸 것을 만든다.
    values = (plan.bright + 2 * plan.color)[order] * 64
    narrowed = 3 * target.width * (plan.lines[order, 1] - plan.lines[order, 0])
    taps = 4 * (2 + MOST_TAPS) * (target.width + target.height)
    needs = np.cumsum(jpeg.TABLE_BYTES + values + np.maximum(2 * values, narrowed + taps))
    begin = 0
    while begin < len(needs):
        before = needs[begin - 1] if begin else 0
        end = max(int(np.searchsorted(needs, before + WORK_BYTES, side="right")), begin + 1)
        skipped = _best_skip(sizes[order[begin:end]])
        if begin + skipped < end:
            yield order[begin + skipped : end]
        begin = end


def _best_skip(sizes):
    """큰 것부터 늘어놓은 그림 중 앞의 몇 장을 CPU에 맡기면 가장 빨리 끝나는지."""
    on_cpu = np.concatenate([[0], np.cumsum(sizes + CPU_EXTRA)])
    on_gpu = np.concatenate([sizes * GPU_TIMES, [0]])
    return int(np.argmin(on_cpu + on_gpu))


def _draw(numbers, plan, tables, content, moved, target, out):
    """numbers번째 그림들을 풀어 out의 같은 행에 그리고, 끝까지 풀린 것이 참인 배열을 준다."""
    count = len(numbers)
    steps, codes = map(cp.asarray, tables)
    bright, color = plan.bright[numbers], plan.color[numbers]
    starts = np.zeros(3 * count + 1, np.int64)
    np.cumsum(np.stack([bright, color, color], 1).ravel(), out=starts[1:])
    blocks = int(starts[-1])
    first_line, last_line = plan.lines[numbers].T
    lines = np.zeros(count + 1, np.int64)
    np.cumsum(last_line - first_line, out=lines[1:])
    info = plan.info[numbers]
    more = {
        "blocks": starts[0:-1:3],
        "blocks_1": starts[1:-1:3],
        "blocks_2": starts[2:-1:3],
        "wide": plan.units_across[numbers] * info[:, jpeg.F_ACROSS],
        "wide_1": plan.units_across[numbers],
        "units_across": plan.units_across[numbers],
        "units_down": plan.units_down[numbers],
        "line": lines[:-1],
        "top": first_line,
        "upright_width": plan.widths[numbers],
        "lines": last_line - first_line,
        "out": numbers,
    }
    table = np.concatenate([info, np.stack([more[name] for name in MORE], 1)], 1)
    table[:, [jpeg.F_SCAN, jpeg.F_STOP]] += moved
    pictures = cp.asarray(np.ascontiguousarray(table))
    count_, wide, high = cp.int64(count), cp.int64(target.width), cp.int64(target.height)

    coefficients = cp.empty(64 * blocks, cp.int16)
    launch(KERNELS["clear"], 16 * blocks, coefficients, cp.int64(16 * blocks))
    good = cp.empty(count, cp.uint8)
    spread = BLOCK // 8
    launch(KERNELS["unpack"], count * spread, pictures, count_, content, codes, coefficients, good)

    samples = cp.empty(64 * blocks, cp.uint8)
    starts = cp.asarray(starts)
    launch(
        *(KERNELS["draw_blocks"], blocks, pictures, starts, cp.int64(3 * count), cp.int64(blocks)),
        *(steps, coefficients, samples, good),
    )
    del coefficients
    taps = cp.empty((count * (target.width + target.height), 2 + MOST_TAPS), cp.int32)
    boxes = cp.asarray(plan.boxes[numbers])
    launch(KERNELS["weigh"], len(taps), pictures, boxes, count_, wide, high, taps)
    total = int(lines[-1])
    narrowed = cp.empty(3 * total * target.width, cp.uint8)
    launch(
        *(KERNELS["narrow_lines"], total * target.width, pictures, cp.asarray(lines), count_),
        *(cp.int64(total), wide, high, taps, samples, narrowed),
    )
    shape = pictures, count_, wide, high, taps, narrowed, out
    launch(KERNELS["shorten"], count * target.width * target.height, *shape)
    return good.get().astype(np.bool_)
