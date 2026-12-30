"""kernels-qwen4 (s724) oracle: deterministic synthetic blocks + f64
reference, independent reimplementation of the ggml formats
(block_q8_0, block_iq4_nl + kvalues_iq4nl, bf16) read from
~/workspace/llama.cpp ggml headers. Python floats are f64."""
import struct

IQ4_CODEBOOK = [-127, -104, -83, -65, -49, -35, -22, -10,
                1, 13, 25, 38, 53, 69, 89, 113]


class LCG:
    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFFFFFFFFFF

    def next(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) \
            & 0xFFFFFFFFFFFFFFFF
        return self.s >> 33

    def byte(self):
        return self.next() & 0xFF

    def uniform(self, lo, hi):  # f64 in [lo, hi)
        return lo + (hi - lo) * (self.next() / 2147483648.0)


def f16_bits(x):
    return struct.unpack('<H', struct.pack('<e', x))[0]


def f16_val(bits):
    return struct.unpack('<e', struct.pack('<H', bits))[0]  # exact in f64


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def gen_q8_blocks(rng, n_blocks):
    """Random Q8_0 blocks: d in [0.0005, 0.002], qs uniform int8
    (full range incl. -128). Returns bytes."""
    out = bytearray()
    for _ in range(n_blocks):
        d = rng.uniform(0.0005, 0.002)
        out += struct.pack('<H', f16_bits(d))
        out += bytes(rng.byte() for _ in range(32))
    return bytes(out)


def gen_iq4_blocks(rng, n_blocks, cover_codebook=False):
    out = bytearray()
    for b in range(n_blocks):
        d = rng.uniform(0.0005, 0.002)
        out += struct.pack('<H', f16_bits(d))
        if cover_codebook and b == 0:
            # byte j: low nibble j, high nibble 15-j: all 16 values
            # in both positions across the block
            out += bytes((15 - j) << 4 | j for j in range(16))
        else:
            out += bytes(rng.byte() for _ in range(16))
    return bytes(out)


def gen_bf16(rng, n):
    """bf16 weights ~N-ish uniform [-0.5, 0.5): take f32, truncate."""
    vals = []
    for _ in range(n):
        bits = struct.unpack('<I', struct.pack('<f', rng.uniform(-0.5, 0.5)))[0]
        vals.append(bits >> 16)
    return vals


def gen_x(rng, n):
    return [f32(rng.uniform(-1.0, 1.0)) for _ in range(n)]


# ---- f64 references ----

def q8_dequant(blocks):
    y = []
    for b in range(len(blocks) // 34):
        blk = blocks[b * 34:(b + 1) * 34]
        d = f16_val(struct.unpack('<H', blk[:2])[0])
        y += [d * struct.unpack('<b', bytes([c]))[0] for c in blk[2:]]
    return y


def iq4_dequant(blocks):
    y = [0.0] * (len(blocks) // 18 * 32)
    for b in range(len(blocks) // 18):
        blk = blocks[b * 18:(b + 1) * 18]
        d = f16_val(struct.unpack('<H', blk[:2])[0])
        for j in range(16):
            y[b * 32 + j] = d * IQ4_CODEBOOK[blk[2 + j] & 0xF]
            y[b * 32 + j + 16] = d * IQ4_CODEBOOK[blk[2 + j] >> 4]
    return y


def bf16_val(bits16):
    return struct.unpack('<f', struct.pack('<I', bits16 << 16))[0]


def matvec_f64(w_rows, x):
    return [sum(w * xi for w, xi in zip(row, x)) for row in w_rows]


def q8_rows(w_bytes, rows, cols):
    per = cols // 32
    flat = q8_dequant(w_bytes)
    return [flat[r * cols:(r + 1) * cols] for r in range(rows)] \
        if per else []


def bf16_rows(w16, rows, cols):
    return [[bf16_val(v) for v in w16[r * cols:(r + 1) * cols]]
            for r in range(rows)]
