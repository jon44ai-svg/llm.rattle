#!/usr/bin/env python3
"""Generate a tiny Qwen3-shaped GGUF with real Q4_K-quantized weights.

Shapes (task spec): H=64, L=2, NQ=4, NKV=2, D=32 (NQ*D=128 != H, as in
Qwen3-0.6B), I=192, V=128. Norms are F32; every matvec weight including
the tied token embedding is Q4_K, quantized here from known f32 weights
(same LCG + fan-in scales as archive/transformer-s1/ref.py).

Q4_K layout note: ggml quantizes the contiguous (innermost, ne[0]) dim in
256-element blocks. Here ne[0] < 256 for every tensor, so a block spans
several rows of the flat row-major [out][in] stream. That is only possible
because every tensor's total element count is a multiple of 256. In a real
Qwen3-0.6B file ne[0] is 1024/2048/3072 (all multiples of 256), so blocks
never span rows and flat-stream dequant == per-row dequant. The engine
dequantizes by flat element index, which is correct for both.

Quantizer (per 256 block, 8 subblocks of 32): subblock step=(max-min)/15,
offset=-min; block d=max(step)/63, dmin=max(offset)/63, both rounded to
f16 first; scale/min are 6-bit roundings of step/d and offset/dmin;
nibbles round((w + dmin*min) / (d*scale)) clamped to 0..15. This is a
plain min/max quantizer, not ggml's weighted search -- the oracle only
needs the dequantized values, which are exact by construction:
w_hat = d*scale*u - dmin*min (ggml dequantize_row_q4_K).

Usage: gen_gguf.py [out.gguf] [--seed N]
"""
import math
import struct
import sys

H, L, NQ, NKV, D, I, V = 64, 2, 4, 2, 32, 192, 128
CTX = 4096
ALIGN = 32
F32_T, Q4_K = 0, 12
# metadata type ids
U32, I32, F32_M, BOOL, STR, ARR = 4, 5, 6, 7, 8, 9
BOS, EOS = 1, 3  # <|endoftext|>, <|im_end|>
MASK64 = (1 << 64) - 1


class Gen:
    """Same LCG as transformer-s1 (f32 weights)."""

    def __init__(self, seed):
        self.seed = seed & MASK64

    def u(self):
        self.seed = (self.seed * 6364136223846793005 + 1442695040888963407) & MASK64
        word = self.seed ^ (self.seed >> 33)
        return struct.unpack("<f", struct.pack("<f", (word >> 40) / 16777216.0))[0]

    def mat(self, rows, cols):
        s = struct.unpack("<f", struct.pack("<f", 1.0 / math.sqrt(cols)))[0]
        return [struct.unpack("<f", struct.pack("<f", (2.0 * self.u() - 1.0) * s))[0]
                for _ in range(rows * cols)]

    def normw(self, n):
        return [struct.unpack("<f", struct.pack("<f", 1.0 + 0.1 * (2.0 * self.u() - 1.0)))[0]
                for _ in range(n)]


def f16(x):
    """Round a Python float through f16, return the exact value."""
    return struct.unpack("<e", struct.pack("<e", x))[0]


def pack_scales(scales, mins):
    """Inverse of ggml get_scale_min_k4 (see q4k-block/oracle.py)."""
    p = bytearray(12)
    for j in range(4):
        p[j] = (scales[j] & 63) | ((scales[j + 4] >> 4) << 6)
        p[j + 4] = (mins[j] & 63) | ((mins[j + 4] >> 4) << 6)
        p[j + 8] = (scales[j + 4] & 0x0F) | ((mins[j + 4] & 0x0F) << 4)
    return bytes(p)


def quantize_q4k(w):
    """Flat f32 list (len % 256 == 0) -> Q4_K bytes."""
    assert len(w) % 256 == 0
    out = bytearray()
    for b in range(len(w) // 256):
        blk = w[b * 256:(b + 1) * 256]
        steps, offsets = [], []
        for j in range(8):
            sub = blk[j * 32:(j + 1) * 32]
            steps.append((max(sub) - min(sub)) / 15.0)
            offsets.append(-min(sub))
        d = f16(max(steps) / 63.0) if max(steps) > 0 else f16(1.0)
        dmin = f16(max(offsets) / 63.0) if max(offsets) > 0 else f16(1.0)
        scales, mins, nib = [], [], [0] * 256
        for j in range(8):
            sc = min(63, max(1, round(steps[j] / d))) if steps[j] > 0 else 0
            mn = min(63, max(0, round(offsets[j] / dmin))) if offsets[j] > 0 else 0
            scales.append(sc)
            mins.append(mn)
            for lane in range(32):
                if sc == 0:
                    u = 0
                else:
                    u = round((blk[j * 32 + lane] + dmin * mn) / (d * sc))
                    u = min(15, max(0, u))
                nib[j * 32 + lane] = u
        qs = bytearray(128)
        for i, u in enumerate(nib):
            # group g=i//64 owns qs[32g..32g+32]; low nibble if i%64<32
            byte = 32 * (i // 64) + (i % 32)
            if i % 64 < 32:
                qs[byte] |= u
            else:
                qs[byte] |= u << 4
        out += struct.pack("<ee", d, dmin) + pack_scales(scales, mins) + bytes(qs)
    return bytes(out)


def tokens():
    toks = ["<unk>", "<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    toks += [chr(c) for c in range(ord("a"), ord("z") + 1)]
    toks += [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    toks += [str(d) for d in range(10)]
    toks += list(" .,!?;:'\"-_/()[]{}<>|@#$%^&*+=~`")
    toks += [f"t{i}" for i in range(len(toks), V)]
    assert len(toks) == V, len(toks)
    return toks


def s(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def kv_str(v):
    return struct.pack("<I", STR) + s(v)


def kv_u32(v):
    return struct.pack("<II", U32, v)


def kv_f32(v):
    return struct.pack("<If", F32_M, v)


def kv_bool(v):
    return struct.pack("<IB", BOOL, 1 if v else 0)


def kv_arr_str(vals):
    return struct.pack("<IIQ", ARR, STR, len(vals)) + b"".join(s(v) for v in vals)


def kv_arr_i32(vals):
    return struct.pack("<IIQ", ARR, I32, len(vals)) + b"".join(
        struct.pack("<i", v) for v in vals)


def metadata():
    toks = tokens()
    return [
        ("general.architecture", kv_str("qwen3")),
        ("general.name", kv_str("qwen3-synth-engine")),
        ("general.alignment", kv_u32(ALIGN)),
        ("general.file_type", kv_u32(15)),  # MOSTLY_Q4_K_M tag; per-tensor types rule
        ("qwen3.context_length", kv_u32(CTX)),
        ("qwen3.embedding_length", kv_u32(H)),
        ("qwen3.block_count", kv_u32(L)),
        ("qwen3.feed_forward_length", kv_u32(I)),
        ("qwen3.attention.head_count", kv_u32(NQ)),
        ("qwen3.attention.head_count_kv", kv_u32(NKV)),
        ("qwen3.attention.key_length", kv_u32(D)),
        ("qwen3.attention.value_length", kv_u32(D)),
        ("qwen3.attention.layer_norm_rms_epsilon", kv_f32(1e-6)),
        ("qwen3.rope.freq_base", kv_f32(1000000.0)),
        ("qwen3.rope.dimension_count", kv_u32(D)),
        ("tokenizer.ggml.model", kv_str("gpt2")),
        ("tokenizer.ggml.pre", kv_str("qwen2")),
        ("tokenizer.ggml.tokens", kv_arr_str(toks)),
        ("tokenizer.ggml.token_type",
         kv_arr_i32([3, 3, 3, 3] + [1] * (V - 4))),
        ("tokenizer.ggml.merges", kv_arr_str(
            ["a b", "a c", "t h", "h e", "i n", "e r", "o n", "a n"])),
        ("tokenizer.ggml.bos_token_id", kv_u32(BOS)),
        ("tokenizer.ggml.eos_token_id", kv_u32(EOS)),
        ("tokenizer.ggml.add_bos_token", kv_bool(False)),
        ("tokenizer.chat_template", kv_str(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n"
            "{{ m.content }}<|im_end|>\n{% endfor %}")),
    ]


def tensor_specs(seed, untied=False):
    """(name, ggml dims ne[] innermost-first, type, flat f32 weights).
    Generation order mirrors transformer-s1: emb, per-layer, output_norm.
    Tied embeddings: no output.weight."""
    g = Gen(seed)
    spec = [("token_embd.weight", (H, V), Q4_K, g.mat(V, H))]
    for li in range(L):
        p = f"blk.{li}."
        spec += [
            (p + "attn_norm.weight", (H,), F32_T, g.normw(H)),
            (p + "attn_q.weight", (H, NQ * D), Q4_K, g.mat(NQ * D, H)),
            (p + "attn_k.weight", (H, NKV * D), Q4_K, g.mat(NKV * D, H)),
            (p + "attn_v.weight", (H, NKV * D), Q4_K, g.mat(NKV * D, H)),
            (p + "attn_q_norm.weight", (D,), F32_T, g.normw(D)),
            (p + "attn_k_norm.weight", (D,), F32_T, g.normw(D)),
            (p + "attn_output.weight", (NQ * D, H), Q4_K, g.mat(H, NQ * D)),
            (p + "ffn_norm.weight", (H,), F32_T, g.normw(H)),
            (p + "ffn_gate.weight", (H, I), Q4_K, g.mat(I, H)),
            (p + "ffn_up.weight", (H, I), Q4_K, g.mat(I, H)),
            (p + "ffn_down.weight", (I, H), Q4_K, g.mat(H, I)),
        ]
    spec.append(("output_norm.weight", (H,), F32_T, g.normw(H)))
    if untied:  # separate output.weight, generated last so tied weights match
        spec.append(("output.weight", (H, V), Q4_K, g.mat(V, H)))
    return spec


def build(seed, untied=False):
    meta = metadata()
    spec = tensor_specs(seed, untied)
    infos, blobs, offset = b"", [], 0
    for name, dims, tid, w in spec:
        data = (struct.pack(f"<{len(w)}f", *w) if tid == F32_T
                else quantize_q4k(w))
        blobs.append((offset, data))
        infos += (s(name) + struct.pack("<I", len(dims))
                  + b"".join(struct.pack("<Q", d) for d in dims)
                  + struct.pack("<IQ", tid, offset))
        offset = (offset + len(data) + ALIGN - 1) // ALIGN * ALIGN
    header = (b"GGUF" + struct.pack("<IQQ", 3, len(spec), len(meta))
              + b"".join(s(k) + v for k, v in meta) + infos)
    data_start = (len(header) + ALIGN - 1) // ALIGN * ALIGN
    body = bytearray(offset)
    for off, data in blobs:
        body[off:off + len(data)] = data
    return header + b"\x00" * (data_start - len(header)) + bytes(body), data_start


def main():
    out = "synthetic.gguf"
    untied = False
    # Seed scanned (120 candidates) for a varied greedy sequence with a
    # healthy top-2 gap: 6 distinct tokens in 20, min gap 0.027, so exact
    # token match vs the f32 engine is not a near-tie accident.
    seed = 0x9E37E0B97F4B2B1A
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        if args[i] == "--untied":
            untied = True
            i += 1
        elif args[i] == "--seed":
            seed = int(args[i + 1], 0)
            i += 2
        else:
            out = args[i]
            i += 1
    data, data_start = build(seed, untied)
    with open(out, "wb") as f:
        f.write(data)
    print(f"wrote {out} bytes={len(data)} data_start={data_start} seed={seed:#x} "
          f"H={H} L={L} NQ={NQ} NKV={NKV} D={D} I={I} V={V}")


if __name__ == "__main__":
    main()
