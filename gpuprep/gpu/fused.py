"""한 단계의 계산식 전체를 GPU 호출 한 번으로 계산한다.

libcudf는 연산마다 GPU를 따로 부르고, 부를 때마다 0.3~0.6ms가 고정으로 든다. 식이 많으면 GPU는
대부분 기다리기만 한다. 여기서는 식들을 짧은 명령 목록으로 바꾸고, GPU 스레드마다 한 행을 맡아
목록을 끝까지 실행한다. 식마다 코드를 새로 컴파일하지 않으므로 처음 쓰는 식도 바로 돈다.

여기서 못 하는 부분(글자 크기 비교 등)은 expr.py가 계산해 열로 넘겨준다. 넘침처럼 오류가 될 수 있는
값이 나오면 결과를 버린다. 그러면 expr.py가 CPU로 다시 계산해 정확한 오류를 낸다.
"""

from dataclasses import dataclass
from types import SimpleNamespace

import cupy as cp
import numpy as np
import pyarrow as pa
import pylibcudf as plc

from gpuprep import scramble
from gpuprep.arrays import numpy_type
from gpuprep.elementary import NAMES, PAIRS
from gpuprep.evaluate import constant, types_of
from gpuprep.expr import (
    TICKS,
    Binary,
    Cast,
    Clip,
    Elementary,
    Given,
    Hash,
    IsIn,
    IsNull,
    Not,
    Power,
    Random,
    Size,
    Uint,
    When,
    common_type,
    is_time,
    searchable,
)
from gpuprep.gpu.columns import number_column, pack_masks
from gpuprep.gpu.elementary import ELEMENTARY
from gpuprep.gpu.kernels import FLOAT32, Kernels, launch
from gpuprep.gpu.table import GpuColumn, NotOnGpu

REGISTERS = 48

OPERATIONS = """
LOAD CONSTANT STORE PRESENT TO_FLOAT
ADD SUB MUL FADD FSUB FMUL FDIV AND OR BIT_AND BIT_OR NOT CHOOSE
EQ NE LT LE GT GE FEQ FNE FLT FLE FGT FGE
ABS FUNCTION MOD POW
TO_INT FIT TO_SINGLE STIR FRACTION BUCKET
TEXT_EQ SIZE UINT_BIG UINT_LITTLE STIR_TEXT
""".split()  # 글자를 읽는 명령은 TEXT_EQ부터 맨 뒤에 모아 둔다.
OP = {name: number for number, name in enumerate(OPERATIONS)}
TEXT_OPERATIONS = OPERATIONS[OPERATIONS.index("TEXT_EQ") :]

KINDS = {
    pa.bool_(): 0,
    pa.int8(): 1,
    pa.int16(): 2,
    pa.int32(): 3,
    pa.int64(): 4,
    pa.uint8(): 5,
    pa.uint16(): 6,
    pa.uint32(): 7,
    pa.float32(): 8,
    pa.float64(): 9,
    pa.date32(): 3,
    pa.string(): 10,
    pa.binary(): 10,
}
WIDE_TEXT = 11  # 경계가 64비트인 글자 열

# is_in()에 적은 값이 이보다 많으면 하나씩 견주지 않고 libcudf의 찾기를 쓴다.
MOST_WANTED = 64

# 명령에 적을 수 있는 가장 먼 바이트 위치.
FARTHEST = 2**31 - 1

INSTRUCTION = np.dtype([(name, np.int32) for name in ("op", "out", "a", "b", "c", "pad")])
INPUT = np.dtype(
    [("data", np.uint64), ("mask", np.uint64), ("ends", np.uint64), ("offset", np.int64),
     ("kind", np.int64)]
)  # fmt: skip

KERNELS = Kernels(
    f"enum {{ {', '.join(OPERATIONS)} }};\n#define REGISTERS {REGISTERS}\n"
    + FLOAT32
    + ELEMENTARY
    + r"""
typedef unsigned char u8;
typedef unsigned int u32;
typedef unsigned long long u64;
typedef long long i64;
struct Instruction { int op, out, a, b, c, pad; };
struct Input { const void *data; const u32 *mask; const void *ends; i64 offset, kind; };

__device__ double as_float(i64 bits) { return *(double *)&bits; }
__device__ i64 as_bits(double value) { return *(i64 *)&value; }

__device__ i64 load(const Input &input, i64 at) {
    switch (input.kind) {
        case 0: return ((const u8 *)input.data)[at] != 0;
        case 1: return ((const signed char *)input.data)[at];
        case 2: return ((const short *)input.data)[at];
        case 3: return ((const int *)input.data)[at];
        case 4: return ((const i64 *)input.data)[at];
        case 5: return ((const u8 *)input.data)[at];
        case 6: return ((const unsigned short *)input.data)[at];
        case 7: return ((const u32 *)input.data)[at];
        case 8: return as_bits(widen(((const u32 *)input.data)[at]));
        case 9: return ((const i64 *)input.data)[at];
    }
    return 0;
}
__device__ void store(void *out, i64 kind, i64 row, i64 value) {
    switch (kind) {
        case 0: ((u8 *)out)[row] = (u8)value; break;
        case 1: case 5: ((u8 *)out)[row] = (u8)value; break;
        case 2: case 6: ((unsigned short *)out)[row] = (unsigned short)value; break;
        case 3: case 7: ((u32 *)out)[row] = (u32)value; break;
        case 8: ((u32 *)out)[row] = narrow(as_float(value)); break;
        default: ((i64 *)out)[row] = value;
    }
}
// gpuprep/scramble.py와 같은 식. 규칙을 바꿀 때는 함께 고친다.
__device__ u64 stir(u64 state, u64 word) {
    state = (state + 0x9E3779B97F4A7C15ULL) ^ word;
    state = (state ^ (state >> 30)) * 0xBF58476D1CE4E5B9ULL;
    state = (state ^ (state >> 27)) * 0x94D049BB133111EBULL;
    return state ^ (state >> 31);
}
__device__ i64 text_end(const Input &input, i64 at) {
    return input.kind == 10 ? ((const int *)input.ends)[at] : ((const i64 *)input.ends)[at];
}

extern "C" __global__ void run(
    const Instruction *program, int steps, const Input *inputs, const i64 *constants,
    const u8 *letters, void *const *outputs, const i64 *output_kinds, u8 *valids, i64 rows,
    int *problem)
{
    const i64 row = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    i64 value[REGISTERS];
    bool valid[REGISTERS];
    bool bad = false;

    for (int step = 0; step < steps; ++step) {
        const Instruction I = program[step];
        // 글자를 읽는 명령의 a는 레지스터가 아니라 바이트 위치다. 번호로 쓰면 배열을 벗어난다.
        const bool on_text = I.op >= TEXT_EQ;
        const i64 a = on_text ? 0 : value[I.a], b = on_text ? 0 : value[I.b];
        const bool has_a = !on_text && valid[I.a], both = has_a && valid[I.b];
        i64 result = 0;
        bool good = both;
        switch (I.op) {
            case LOAD: {
                const Input &input = inputs[I.c];
                const i64 at = row + input.offset;
                good = !input.mask || (input.mask[at >> 5] >> (at & 31) & 1);
                result = good ? load(input, at) : 0;
                break;
            }
            case CONSTANT: result = constants[I.c]; good = I.pad; break;
            case STORE:
                store(outputs[I.c], output_kinds[I.c], row, has_a ? a : 0);
                valids[I.c * rows + row] = has_a;
                continue;
            case PRESENT: result = !has_a; good = true; break;
            case TO_FLOAT: result = as_bits((double)a); good = has_a; break;
            case ADD:
                result = (i64)((u64)a + (u64)b);
                bad |= both && ((a ^ result) & (b ^ result)) < 0;
                break;
            case SUB:
                result = (i64)((u64)a - (u64)b);
                bad |= both && ((a ^ b) & (a ^ result)) < 0;
                break;
            case MUL:
                result = (i64)((u64)a * (u64)b);
                bad |= both && __mul64hi(a, b) != (result >> 63);
                break;
            case FADD: result = as_bits(as_float(a) + as_float(b)); break;
            case FSUB: result = as_bits(as_float(a) - as_float(b)); break;
            case FMUL: result = as_bits(as_float(a) * as_float(b)); break;
            case FDIV: result = as_bits(as_float(a) / as_float(b)); break;
            // 한쪽만 보고도 답이 정해지면 다른 쪽이 빈 값이어도 된다.
            case AND:
                result = both && a && b;
                good = both || (has_a && !a) || (valid[I.b] && !b);
                break;
            case OR:
                result = (has_a && a) || (valid[I.b] && b);
                good = both || result;
                break;
            case BIT_AND: result = a & b; break;
            case BIT_OR: result = a | b; break;
            case NOT: result = !a; good = has_a; break;
            case CHOOSE: {
                const int chosen = has_a && a ? I.b : I.c;
                result = value[chosen];
                good = valid[chosen];
                break;
            }
            case EQ: result = a == b; break;
            case NE: result = a != b; break;
            case LT: result = a < b; break;
            case LE: result = a <= b; break;
            case GT: result = a > b; break;
            case GE: result = a >= b; break;
            case FEQ: result = as_float(a) == as_float(b); break;
            case FNE: result = as_float(a) != as_float(b); break;
            case FLT: result = as_float(a) < as_float(b); break;
            case FLE: result = as_float(a) <= as_float(b); break;
            case FGT: result = as_float(a) > as_float(b); break;
            case FGE: result = as_float(a) >= as_float(b); break;
            case ABS:
                result = a < 0 ? (i64)(0 - (u64)a) : a;
                bad |= has_a && result < 0;
                good = has_a;
                break;
            case FUNCTION:
                result = as_bits(elementary(I.c, as_float(a), as_float(b)));
                break;
            case MOD:
                good = both && b;
                result = !good || b == -1 ? 0 : a % b;
                if (result && (result < 0) != (b < 0)) result += b;
                break;
            case POW:
                // 앞자리부터 제곱해 간다. 뒷자리부터 하면 쓰지 않을 제곱에서 넘친다.
                result = 1;
                for (int bit = both ? 63 - __clzll(b) : -1; bit >= 0; --bit) {
                    bad |= __mul64hi(result, result) != ((i64)((u64)result * (u64)result) >> 63);
                    result = (i64)((u64)result * (u64)result);
                    if (!(b >> bit & 1)) continue;
                    bad |= __mul64hi(result, a) != ((i64)((u64)result * (u64)a) >> 63);
                    result = (i64)((u64)result * (u64)a);
                }
                break;
            case TO_INT: {
                // 2^63은 소수로 적을 수 있지만 정수에는 담을 수 없다. NaN은 견주면 늘 거짓이다.
                const double number = trunc(as_float(a)), limit = 9223372036854775808.0;
                const bool fits = number >= -limit && number < limit;
                result = has_a && fits ? (i64)number : 0;
                bad |= has_a && !fits;
                good = has_a;
                break;
            }
            case FIT: {
                const i64 most = (1LL << (I.pad - 1)) - 1;
                result = a;
                bad |= has_a && (a > most || a < -most - 1);
                good = has_a;
                break;
            }
            // 정수를 double로 바꿨다가 다시 줄이면 반올림을 두 번 해서 끝자리가 달라질 수 있다.
            case TO_SINGLE:
                if (I.pad) result = as_bits(widen(narrow(as_float(a))));
                else { const float single = (float)a; result = as_bits((double)single); }
                good = has_a;
                break;
            case STIR:
                result = valid[I.b] ? stir(stir(a, 1), (u64)b * (u64)(i64)I.pad) : stir(a, 0);
                good = true;
                break;
            case FRACTION:
                result = as_bits((double)((u64)a >> 11) * 1.1102230246251565e-16);
                good = true;
                break;
            case BUCKET:
                result = (i64)((u64)a % (u64)constants[I.c]);
                good = valid[I.b];
                break;
            // 아래는 글자나 바이너리 열을 직접 읽는다.
            case STIR_TEXT: {
                const Input &input = inputs[I.c];
                const i64 at = row + input.offset;
                u64 state = value[I.a];
                good = true;
                if (input.mask && !(input.mask[at >> 5] >> (at & 31) & 1)) {
                    result = stir(state, 0);
                    break;
                }
                const i64 begin = text_end(input, at), size = text_end(input, at + 1) - begin;
                const u8 *text = (const u8 *)input.data + begin;
                state = stir(stir(state, 2), size);
                for (i64 from = 0; from < size; from += 8) {
                    u64 word = 0;
                    for (int i = 0; i < 8 && from + i < size; ++i)
                        word |= (u64)text[from + i] << (8 * i);
                    state = stir(state, word);
                }
                result = state;
                break;
            }
            case TEXT_EQ: case SIZE: case UINT_BIG: case UINT_LITTLE: {
                const Input &input = inputs[I.c];
                const i64 at = row + input.offset;
                good = !input.mask || (input.mask[at >> 5] >> (at & 31) & 1);
                if (!good) break;
                const i64 begin = text_end(input, at), size = text_end(input, at + 1) - begin;
                const u8 *text = (const u8 *)input.data + begin;
                if (I.op == SIZE) { result = size; break; }
                if (I.op == TEXT_EQ) {
                    result = size == I.pad;
                    for (i64 i = 0; result && i < size; ++i) result = text[i] == letters[I.a + i];
                    break;
                }
                good = (i64)I.a + I.pad <= size;
                for (int i = 0; good && i < I.pad; ++i)
                    result = result << 8 | text[I.a + (I.op == UINT_BIG ? i : I.pad - 1 - i)];
                break;
            }
        }
        value[I.out] = result;
        valid[I.out] = good;
    }
    if (bad) *problem = 1;
}

// 키 전체를 숫자 하나로 줄인다. 다른 키가 같은 숫자가 될 수 있어서 mark_groups가 확인한다.
__device__ u64 mix(u64 h, u64 value) {
    h ^= value + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}
__device__ bool present(const Input &input, i64 at) {
    return !input.mask || (input.mask[at >> 5] >> (at & 31) & 1);
}
extern "C" __global__ void hash_keys(const Input *keys, int count, i64 rows, u64 *hashes) {
    const i64 row = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    u64 h = 0;
    for (int k = 0; k < count; ++k) {
        const Input &key = keys[k];
        const i64 at = row + key.offset;
        if (!present(key, at)) { h = mix(h, 0x5bd1e995); continue; }
        if (key.kind < 10) { h = mix(h, load(key, at)); continue; }
        const i64 begin = text_end(key, at), end = text_end(key, at + 1);
        u64 word = 0;
        for (i64 i = begin; i < end; ++i) {
            word = word << 8 | ((const u8 *)key.data)[i];
            if (((i - begin) & 7) == 7) { h = mix(h, word); word = 0; }
        }
        h = mix(mix(h, word), end - begin);
    }
    hashes[row] = h;
}
// 정렬된 줄에서 새 키가 시작되는 자리를 표시한다. 숫자는 같은데 키가 다르면 problem을 켠다.
extern "C" __global__ void mark_groups(
    const Input *keys, int count, i64 rows, const u64 *hashes, const i64 *order, bool *first,
    int *problem)
{
    const i64 place = (i64)blockIdx.x * blockDim.x + threadIdx.x;
    if (place >= rows) return;
    first[place] = !place || hashes[order[place]] != hashes[order[place - 1]];
    if (first[place]) return;
    for (int k = 0; k < count; ++k) {
        const Input &key = keys[k];
        const i64 a = order[place] + key.offset, b = order[place - 1] + key.offset;
        bool same = present(key, a) == present(key, b);
        if (same && present(key, a)) {
            if (key.kind < 10) same = load(key, a) == load(key, b);
            else {
                const i64 from = text_end(key, a), other = text_end(key, b);
                const i64 size = text_end(key, a + 1) - from;
                same = size == text_end(key, b + 1) - other;
                const u8 *text = (const u8 *)key.data;
                for (i64 i = 0; same && i < size; ++i) same = text[from + i] == text[other + i];
            }
        }
        if (!same) *problem = 1;
    }
}

// 행마다 1바이트인 표시를 libcudf가 쓰는 1비트 표시로 바꾼다.
"""
)


@dataclass
class Value:
    """레지스터 하나에 들어갈 중간 결과. key가 같으면 같은 값이다."""

    key: int
    type: pa.DataType


class Program:
    """식들을 명령 목록으로 바꾼 것. 열의 자료형이 같으면 청크마다 다시 쓴다."""

    def __init__(self, exprs, schema, types=None):
        """types는 식과 그 안에 든 것마다의 자료형(types_of). 이미 알면 준다."""
        exprs = list(exprs)
        self._types = types_of(exprs, schema) if types is None else types
        self.leaves = []  # 여기서 읽을 열. 표의 열이 아니면 expr.py가 먼저 계산해야 한다.
        self._constants = []
        self._letters = bytearray()
        self._nodes = {}  # (연산, 재료의 key들, c, pad, a) → key
        self._values = {}  # 식의 key → Value. 레지스터에 담을 수 없는 값이면 None이다.
        self.types = []
        stored = []
        for expr in exprs:
            value = self._lower(expr)
            if value is None:
                raise NotOnGpu(self._types[expr._expression_key])
            stored.append(value.key)
            self.types.append(value.type)
        self._drop_unused(stored)
        self._assign_registers(stored)
        self._upload()

    # ------------------------------------------------------------ 식을 명령으로

    def _node(self, kind, op, *inputs, c=0, pad=0, a=0):
        # key에 재료를 통째로 넣으면, 같은 값을 두 번 쓰는 식이 겹칠 때마다 두 배로 불어난다.
        line = (OP[op], tuple(value.key for value in inputs), c, pad, a)
        return Value(self._nodes.setdefault(line, len(self._nodes)), kind)

    def _leaf(self, expr):
        keys = [leaf._expression_key for leaf in self.leaves]
        if expr._expression_key in keys:
            return keys.index(expr._expression_key)
        self.leaves.append(expr)
        return len(keys)

    def _lower(self, expr):
        """재료부터 차례로 바꾼다. 되부르면 길게 이은 식이 파이썬의 한도에 걸린다."""
        fixed = {}
        for part in expr._parts():
            fixed[part._expression_key] = not isinstance(part, Given) and all(
                fixed[child._expression_key] for child in part._children
            )
            if part._expression_key in self._values:
                continue
            kind = self._types[part._expression_key]
            try:
                if fixed[part._expression_key]:
                    value = self._constant(constant(part))
                elif isinstance(part, Given) or part._spreads(
                    [
                        SimpleNamespace(type=self._types[child._expression_key])
                        for child in part._children
                    ]
                ):
                    raise NotOnGpu(kind)  # 열은 읽어 오고, 칸을 여는 계산은 cells.py가 한다.
                else:
                    value = self._lower_operation(part)
            except NotOnGpu:
                value = self._node(kind, "LOAD", c=self._leaf(part)) if _fits(kind) else None
            self._values[part._expression_key] = value
        return self._values[expr._expression_key]

    def _drop_unused(self, stored):
        """통째로 열로 받는 식의 재료처럼, 만들어 놓고 쓰지 않는 명령과 열을 뺀다."""
        lines = {key: line for line, key in self._nodes.items()}
        used, waiting = set(), list(stored)
        while waiting:
            key = waiting.pop()
            if key not in used:
                used.add(key)
                waiting += lines[key][1]
        self._nodes = {line: key for line, key in self._nodes.items() if key in used}
        on_leaf = {OP[name] for name in ("LOAD", *TEXT_OPERATIONS)}
        read = sorted({line[2] for line in self._nodes if line[0] in on_leaf})
        self.leaves = [self.leaves[at] for at in read]
        self._nodes = {
            (op, inputs, read.index(c) if op in on_leaf else c, *rest): key
            for (op, inputs, c, *rest), key in self._nodes.items()
        }

    def _constant(self, scalar):
        kind = scalar.type
        if not _fits(kind):
            raise NotOnGpu(kind)
        if not scalar.is_valid:
            number = 0
        elif pa.types.is_floating(kind):
            number = int(np.float64(scalar.as_py()).view(np.int64))
        elif pa.types.is_timestamp(kind):
            number = scalar.value
        elif kind == pa.date32():
            number = scalar.cast(pa.int32()).as_py()
        else:
            number = int(scalar.as_py())
        return self._node(kind, "CONSTANT", c=self._number(number), pad=int(scalar.is_valid))

    def _number(self, number):
        """상수 목록에서 이 64비트 수의 자리. 같은 상수를 같은 것으로 알아야 계산도 한 번만 한다."""
        number = (number + 2**63) % 2**64 - 2**63
        if number not in self._constants:
            self._constants.append(number)
        return self._constants.index(number)

    def _lower_operation(self, expr):
        if isinstance(expr, IsNull):
            return self._is_null(expr._children[0])
        if isinstance(expr, Size | Uint):
            return self._bytes(expr)
        if isinstance(expr, Hash):
            [operand] = expr._children
            state = self._stirred(expr._children, scramble.start(expr.seed))
            buckets = self._number(expr.buckets)
            return self._node(pa.int64(), "BUCKET", state, self._presence(operand), c=buckets)
        if isinstance(expr, Random):
            state = self._stirred(expr._children, scramble.start(expr.seed, expr.nth))
            return self._node(pa.float64(), "FRACTION", state)
        if isinstance(expr, IsIn):
            return self._is_in(expr)
        if isinstance(expr, Binary):
            text = self._text_equals(expr)
            if text:
                return text
        values = [self._values[child._expression_key] for child in expr._children]
        if isinstance(expr, When | Clip):
            kind = common_type([self._types[child._expression_key] for child in expr._children[1:]])
            if isinstance(expr, Clip):
                return self._clip(expr, values)
            # None은 어디에나 담긴다.
            empty = self._constant(pa.scalar(None, kind)) if _fits(kind) else None
            nothing = [self._types[child._expression_key] == pa.null() for child in expr._children]
            values = [empty if none else v for none, v in zip(nothing, values, strict=True)]
            if None in values:
                raise NotOnGpu(kind)
            return self._when(kind, *values, *([empty] if len(values) == 2 else []))
        if None in values:
            raise NotOnGpu(expr)
        if isinstance(expr, Not):
            return self._node(pa.bool_(), "NOT", *values)
        if isinstance(expr, Elementary):
            return self._elementary(expr, *values)
        if isinstance(expr, Cast):
            return self._cast(expr.type, *values)
        if isinstance(expr, Binary):
            return self._binary(expr.symbol, *values)
        if isinstance(expr, Power):
            return self._power(expr, *values)
        raise NotOnGpu(expr)

    def _is_null(self, operand):
        return self._node(pa.bool_(), "PRESENT", self._presence(operand))

    def _presence(self, operand):
        """operand에 값이 있는지를 물려받는 값."""
        value = self._values[operand._expression_key]
        if value is None:
            # 글자 열도 값이 있는지만 본다면 읽을 수 있다.
            return self._node(pa.int64(), "SIZE", c=self._leaf(self._text(operand)))
        return value

    def _text(self, expr):
        if expr._is_constant() or KINDS.get(self._types[expr._expression_key]) != 10:
            raise NotOnGpu(expr)
        return expr

    def _bytes(self, expr):
        leaf = self._leaf(self._text(expr._children[0]))
        if isinstance(expr, Size):
            return self._node(pa.int64(), "SIZE", c=leaf)
        if expr.at + expr.size > FARTHEST:
            # 글자와 바이너리 하나는 2GB를 넘을 수 없어서 거기에는 아무것도 없다.
            return self._constant(pa.scalar(None, pa.int64()))
        op = "UINT_BIG" if expr.order == "big" else "UINT_LITTLE"
        return self._node(pa.int64(), op, c=leaf, pad=expr.size, a=expr.at)

    def _text_equals(self, expr):
        """글자 열과 상수가 같은지."""
        if expr.symbol not in ("==", "!="):
            return None
        for column, other in (expr._children, expr._children[::-1]):
            if column._is_constant() or not other._is_constant():
                continue
            scalar = constant(other)
            if not scalar.is_valid:
                continue
            if KINDS.get(scalar.type) != 10 or KINDS.get(self._types[column._expression_key]) != 10:
                continue
            same = self._same_text(column, scalar)
            return same if expr.symbol == "==" else self._node(pa.bool_(), "NOT", same)
        return None

    def _same_text(self, column, scalar):
        word = scalar.as_py()
        word = word.encode() if isinstance(word, str) else word
        at = self._letters.find(word)
        if at < 0:
            at = len(self._letters)
            self._letters += word
        return self._node(pa.bool_(), "TEXT_EQ", c=self._leaf(column), pad=len(word), a=at)

    def _is_in(self, expr):
        [operand] = expr._children
        kind, wanted = searchable(self._types[operand._expression_key], expr.wanted)
        if not 0 < len(wanted) <= MOST_WANTED:
            raise NotOnGpu(expr)
        if KINDS.get(kind) == 10:
            column = self._text(operand)
            found = [self._same_text(column, word) for word in wanted]
        else:
            value = self._values[operand._expression_key]
            if value is None or not _fits(kind):
                raise NotOnGpu(kind)
            floats = pa.types.is_floating(kind)
            value = self._float(value) if floats else self._to_time(value, kind)
            same = "FEQ" if floats else "EQ"
            found = [self._node(pa.bool_(), same, value, self._constant(one)) for one in wanted]
        result = found[0]
        for one in found[1:]:
            result = self._node(pa.bool_(), "OR", result, one)
        return result

    def _stirred(self, columns, first):
        """열의 값을 차례로 섞은 64비트 수. gpuprep/scramble.py와 같다."""
        state = self._node(pa.int64(), "CONSTANT", c=self._number(first), pad=1)
        for column in columns:
            times = scramble.check(self._types[column._expression_key])
            if times is None:
                leaf = self._leaf(self._text(column))
                state = self._node(pa.int64(), "STIR_TEXT", state, c=leaf)
                continue
            value = self._values[column._expression_key]
            if value is None:
                raise NotOnGpu(self._types[column._expression_key])
            state = self._node(pa.int64(), "STIR", state, value, pad=times)
        return state

    def _when(self, kind, condition, *values):
        if pa.types.is_floating(kind):
            values = [self._float(value) for value in values]
        return self._node(kind, "CHOOSE", condition, *(self._to_time(v, kind) for v in values))

    def _to_time(self, value, kind):
        """시각이면 kind의 단위로. 날짜는 그날 0시다. 시각이 아니면 그대로다."""
        if not pa.types.is_timestamp(kind) or value.type == kind:
            return value
        if value.type == pa.date32():
            times = 86_400 * TICKS[kind.unit]
        else:
            times = TICKS[kind.unit] // TICKS[value.type.unit]
        if times == 1:
            return Value(value.key, kind)
        return self._node(kind, "MUL", value, self._constant(pa.scalar(times)))

    def _same_unit(self, *values):
        kinds = [value.type for value in values]
        units = [kind.unit for kind in kinds if kind != pa.date32()]
        kind = pa.timestamp(max(units, key=TICKS.get, default="s"))
        return [self._to_time(value, kind) for value in values]

    def _cast(self, kind, value):
        if value.type == kind:
            return value
        is_float = pa.types.is_floating(value.type)
        if kind == pa.float64():
            # 레지스터의 float32는 이미 float64 값이다. 출력 자료형도 넓혀야 한다.
            widened = self._float(value)
            return Value(widened.key, kind)
        if kind == pa.float32():
            return self._node(kind, "TO_SINGLE", value, pad=int(is_float))
        if is_float:
            value = self._node(pa.int64(), "TO_INT", value)
        if kind.bit_width == 64 or value.type == pa.bool_():
            return Value(value.key, kind)
        return self._node(kind, "FIT", value, pad=kind.bit_width)

    def _elementary(self, expr, value):
        if not pa.types.is_floating(value.type) and expr.keeps_integers():
            if expr.name == "abs":
                return self._node(pa.int64(), "ABS", value)
            return Value(value.key, pa.int64())
        return self._function(expr.name, value, self._constant(pa.scalar(expr.scale)))

    def _function(self, name, *values):
        number = (NAMES + PAIRS).index(name)
        return self._node(pa.float64(), "FUNCTION", *map(self._float, values), c=number)

    def _power(self, expr, base, exponent):
        if expr.is_whole and not pa.types.is_floating(base.type):
            return self._node(pa.int64(), "POW", base, exponent)
        return self._function("power", base, exponent)

    def _clip(self, expr, values):
        kinds = [self._types[child._expression_key] for child in expr._children]
        if None in values:
            raise NotOnGpu(kinds)
        if not all(map(is_time, kinds)):
            kinds = [pa.float64() if pa.types.is_floating(k) else pa.int64() for k in kinds]
        kind = common_type(kinds)
        floats = pa.types.is_floating(kind)
        if floats:
            values = map(self._float, values)
        value, *bounds = (self._to_time(value, kind) for value in values)
        for symbol, bound in zip(expr.symbols, bounds, strict=True):
            name = "F" * floats + COMPARISONS[symbol]
            outside = self._node(pa.bool_(), name, value, bound)
            value = self._node(kind, "CHOOSE", outside, bound, value)
        return Value(value.key, kind)

    def _binary(self, symbol, left, right):
        kinds = left.type, right.type
        if symbol in "&|":
            names = {"&": "BIT_AND", "|": "BIT_OR"}
            if kinds == (pa.bool_(), pa.bool_()):
                names = {"&": "AND", "|": "OR"}
            return self._node(
                pa.bool_() if kinds[0] == pa.bool_() else pa.int64(), names[symbol], left, right
            )

        floats = any(pa.types.is_floating(kind) for kind in kinds)
        times = all(map(is_time, kinds))
        if times:
            left, right = self._same_unit(left, right)
        elif floats:
            left, right = self._float(left), self._float(right)
        if symbol in COMPARISONS:
            return self._node(pa.bool_(), "F" * floats + COMPARISONS[symbol], left, right)
        if times:
            gap = self._float(self._node(pa.int64(), "SUB", left, right))
            ticks = self._constant(pa.scalar(float(TICKS[left.type.unit])))
            return self._node(pa.float64(), "FDIV", gap, ticks)
        if symbol == "/":
            return self._node(pa.float64(), "FDIV", self._float(left), self._float(right))
        if symbol == "%":
            if floats:
                return self._function("remainder", left, right)
            return self._node(pa.int64(), "MOD", left, right)
        op = {"+": "ADD", "-": "SUB", "*": "MUL"}[symbol]
        return self._node(pa.float64() if floats else pa.int64(), "F" * floats + op, left, right)

    def _float(self, value):
        if pa.types.is_floating(value.type):
            return value
        return self._node(pa.float64(), "TO_FLOAT", value)

    # ------------------------------------------------------------ 레지스터 정하기

    def _assign_registers(self, stored):
        """만드는 순서대로 늘어놓고, 마지막으로 쓰인 레지스터는 다시 쓴다."""
        lines = sorted((key, line) for line, key in self._nodes.items())
        lines += [(None, (OP["STORE"], [key], i, 0, 0)) for i, key in enumerate(stored)]
        # 저장을 뒤로 미루면 레지스터를 오래 붙든다. 값을 만든 바로 다음에 저장한다.
        made = {key: at for at, (key, _) in enumerate(lines)}
        order = sorted(
            range(len(lines)),
            key=lambda at: (at, 0) if lines[at][0] is not None else (made[lines[at][1][1][0]], 1),
        )
        lines = [lines[at] for at in order]
        last_use = {name: at for at, (_, line) in enumerate(lines) for name in line[1]}

        free, where = list(range(REGISTERS))[::-1], {}
        self._instructions = np.zeros(len(lines), INSTRUCTION)
        for at, (key, (op, inputs, c, pad, a)) in enumerate(lines):
            registers = [where[name] for name in inputs]
            for name in set(inputs):
                if last_use[name] == at:
                    free.append(where[name])
            out = 0
            if key is not None:
                if not free:
                    raise NotOnGpu("레지스터 부족")
                out = where[key] = free.pop()
            if op == OP["CHOOSE"]:
                registers, c = registers[:2], registers[2]
            first, second = [*registers, 0, 0][:2]
            self._instructions[at] = (op, out, first if inputs else a, second, c, pad)

    def _upload(self):
        self._program = cp.asarray(self._instructions.view(np.int32))
        self._numbers = cp.asarray(np.array([*self._constants, 0], np.int64))
        self._words = cp.asarray(np.frombuffer(bytes(self._letters) + b"\0", np.uint8))
        self._kinds = cp.asarray(np.array([_kind(kind) for kind in self.types], np.int64))

    # ------------------------------------------------------------ 실행

    def run(self, columns, rows):
        """식마다의 열. 정확한 오류가 필요한 값이 나오면 None."""
        if not rows:
            return [GpuColumn.from_arrow(pa.array([], kind)) for kind in self.types]
        inputs = np.zeros(max(len(columns), 1), INPUT)
        for i, column in enumerate(columns):
            inputs[i] = _describe(column)
        dtypes = [_dtype(kind) for kind in self.types]
        outputs = [cp.empty(rows, dtype) for dtype in dtypes]
        pointers = np.array([out.data.ptr for out in outputs], np.uint64)
        count = len(outputs)
        valids = cp.empty((count, rows), cp.uint8)
        notes = cp.zeros(count + 1, cp.int32)
        launch(
            KERNELS["run"],
            rows,
            *(self._program, cp.int32(len(self._instructions))),
            *(cp.asarray(inputs.view(np.uint8)), self._numbers, self._words),
            *(cp.asarray(pointers), self._kinds, valids, cp.int64(rows), notes[count:]),
        )
        masks, nulls, [problem] = pack_masks(valids, notes)
        if problem:
            return None
        return [
            number_column(outputs[i], kind, masks[i], nulls[i]) for i, kind in enumerate(self.types)
        ]


def line_up(keys):
    """키가 같은 행끼리 모은 순서와, 새 키가 시작되는 자리. 서로 다른 키가 섞였으면 None."""
    rows = keys[0].data.size()
    if any(key.type == pa.uint64() for key in keys):
        return None
    inputs = np.array([_describe(key) for key in keys], INPUT)
    inputs = cp.asarray(inputs.view(np.uint8))
    shape = inputs, cp.int32(len(keys)), cp.int64(rows)
    hashes, first = cp.empty(rows, cp.uint64), cp.empty(rows, cp.bool_)
    launch(KERNELS["hash_keys"], rows, *shape, hashes)
    order = cp.argsort(hashes, kind="stable")
    problem = cp.zeros(1, cp.int32)
    launch(KERNELS["mark_groups"], rows, *shape, hashes, order, first, problem)
    return None if int(problem[0]) else (order, first)


def can_fuse(expr, schema, types=None):
    """혼자서라도 명령 목록이 되는지. 통째로 다른 곳에서 계산해 와야 하는 식이면 할 이유가 없다."""
    try:
        program = Program([expr], schema, types)
    except NotOnGpu:
        return False
    return all(leaf._expression_key != expr._expression_key for leaf in program.leaves)


COMPARISONS = {"==": "EQ", "!=": "NE", "<": "LT", "<=": "LE", ">": "GT", ">=": "GE"}


def _fits(kind):
    """레지스터 하나(8바이트)에 담을 수 있는지. 부호 없는 64비트 정수는 계산 규칙이 달라 뺀다."""
    return pa.types.is_timestamp(kind) or KINDS.get(kind, 10) < 10


def _kind(kind):
    return KINDS[pa.int64()] if pa.types.is_timestamp(kind) else KINDS[kind]


def _dtype(kind):
    if pa.types.is_timestamp(kind):
        return cp.int64
    return cp.int32 if kind == pa.date32() else numpy_type(kind)


def _describe(column):
    data = column.data
    mask = data.null_mask()
    pointer = data.data()
    text = KINDS.get(column.type) == 10
    ends, kind = 0, None
    if text:
        child = data.child(0)
        ends = child.data().ptr
        kind = WIDE_TEXT if child.type().id() == plc.TypeId.INT64 else 10
    return (
        pointer.ptr if pointer is not None else 0,
        mask.ptr if mask is not None and data.null_count() else 0,
        ends,
        data.offset(),
        _kind(column.type) if not text else kind,
    )
