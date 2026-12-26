#!/usr/bin/env python3
"""Real-GGUF Q4_K/Q6_K dequant + matvec oracle (2026-12-26).

Dequant exactly per ggml (see ~/workspace/llm.rattle/kernels/q4k-block/
DESIGN.md and kernels/q6k/DESIGN.md):
  Q4_K block 144B: d f16, dmin f16, scales[12] (8x 6-bit scale/min),
    qs[128] nibbles; w = d*scale_j*u - dmin*min_j, j = i//32,
    byte = qs[32*(i//64) + i%32], low nibble if i%64<32 else high.
  Q6_K block 210B: ql[128], qh[64], scales[16] i8, d f16;
    u in 0..63 per quadrant table, w = d*scales[i//16]*(u-32).

Deterministic activation (identical formula in dequant_real.rt):
  x[i] = (((i*37+11) % 17) - 8) * 0.125      (exact in f32 and f64)

Two accumulations printed per row:
  f64: exact-ish reference (dequant values are f32-exact products of
       f16 scale x small ints, summed in f64).
  f32seq: every op rounded to f32 in the same order the Rattle scalar
       kernel performs it: w = f32(f32(d*scale)*u - f32(dmin*min))
       [Q6: f32(f32(d*scale)*(u-32))], acc = f32(acc + f32(w*x)).
       Rattle must match f32seq to ~1 ulp and f64 to 1e-5 rel.

Rows: blk.0.attn_q.weight (Q4_K) 0..3, blk.0.attn_v.weight (Q6_K)
0..3, token_embd.weight (Q6_K) rows 151645 and 9707 (if in range).
Row = dims[1] index; row length dims[0] (ggml innermost first).
"""
from __future__ import annotations

import struct
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path.home() / "workspace/llm.rattle/loader/gguf"))
from gguf_ref import parse_file  # noqa: E402

GGUF = Path.home() / "workspace/models/Qwen3-0.6B-Q4_K_M.gguf"


def f16(b: bytes, at: int) -> float:
    return struct.unpack_from("<e", b, at)[0]  # exact f16 -> f64


def f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def x_at(i: int) -> float:
    return (((i * 37 + 11) % 17) - 8) * 0.125


def q4k_scale_min(packed: bytes, j: int) -> tuple[int, int]:
    if j < 4:
        return packed[j] & 63, packed[j + 4] & 63
    scale = (packed[j + 4] & 0x0F) | ((packed[j - 4] >> 6) << 4)
    mn = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4)
    return scale, mn


def dequant_q4k_block(blk: bytes) -> list[float]:
    assert len(blk) == 144
    d, dmin = f16(blk, 0), f16(blk, 2)
    packed, qs = blk[4:16], blk[16:144]
    sm = [q4k_scale_min(packed, j) for j in range(8)]
    out = []
    for i in range(256):
        byte = qs[32 * (i // 64) + (i % 32)]
        u = (byte & 0x0F) if i % 64 < 32 else (byte >> 4)
        scale, mn = sm[i // 32]
        out.append(d * scale * u - dmin * mn)
    return out


def q6k_u(blk: bytes, i: int) -> int:
    half, lane, quad = i // 128, i % 32, (i % 128) // 32
    ql0 = blk[64 * half + lane]
    ql1 = blk[64 * half + 32 + lane]
    qh = blk[128 + 32 * half + lane]
    low = (ql0 & 0x0F, ql1 & 0x0F, ql0 >> 4, ql1 >> 4)[quad]
    high = (qh >> (2 * quad)) & 3
    return low | (high << 4)


def dequant_q6k_block(blk: bytes) -> list[float]:
    assert len(blk) == 210
    d = f16(blk, 208)
    scales = struct.unpack_from("<16b", blk, 192)  # signed i8
    return [d * scales[i // 16] * (q6k_u(blk, i) - 32) for i in range(256)]


def row_values(data: bytes, type_id: int, row: int, n_cols: int) -> list[float]:
    block_bytes = 144 if type_id == 12 else 210
    deq = dequant_q4k_block if type_id == 12 else dequant_q6k_block
    blocks_per_row = n_cols // 256
    base = row * blocks_per_row * block_bytes
    out: list[float] = []
    for b in range(blocks_per_row):
        out += deq(data[base + b * block_bytes: base + (b + 1) * block_bytes])
    assert len(out) == n_cols
    return out


def dot_f64(w: list[float]) -> float:
    return sum(wi * x_at(i) for i, wi in enumerate(w))


def dot_f32seq(data: bytes, type_id: int, row: int, n_cols: int) -> float:
    """Mirror the Rattle kernel op-for-op with f32 rounding each step."""
    block_bytes = 144 if type_id == 12 else 210
    acc = 0.0
    for b in range(n_cols // 256):
        base = (row * (n_cols // 256) + b) * block_bytes
        blk = data[base: base + block_bytes]
        if type_id == 12:
            d, dmin = f32(f16(blk, 0)), f32(f16(blk, 2))
            sm = [q4k_scale_min(blk[4:16], j) for j in range(8)]
            for i in range(256):
                byte = blk[16 + 32 * (i // 64) + (i % 32)]
                u = (byte & 0x0F) if i % 64 < 32 else (byte >> 4)
                scale, mn = sm[i // 32]
                w = f32(f32(f32(d * scale) * u) - f32(dmin * mn))
                acc = f32(acc + f32(w * f32(x_at(b * 256 + i))))
        else:
            d = f32(f16(blk, 208))
            scales = struct.unpack_from("<16b", blk, 192)
            for i in range(256):
                w = f32(f32(d * scales[i // 16]) * (q6k_u(blk, i) - 32))
                acc = f32(acc + f32(w * f32(x_at(b * 256 + i))))
    return acc


def main() -> None:
    g = parse_file(str(GGUF))
    counts = Counter(t.type_name for t in g.tensors)
    print(f"file data_start={g.data_start} tensors={len(g.tensors)} "
          f"types={dict(sorted(counts.items()))}")
    jobs = [("blk.0.attn_q.weight", [0, 1, 2, 3]),
            ("blk.0.attn_v.weight", [0, 1, 2, 3]),
            ("token_embd.weight", [151645, 9707])]
    for name, rows in jobs:
        t = g.by_name(name)
        data = g.tensor_bytes(t)
        print(f"tensor {name} type={t.type_name} dims={t.dims} "
              f"abs_offset={t.abs_offset} bytes={t.byte_size}")
        for r in rows:
            if r >= t.dims[1]:
                print(f"row {name} {r} MISSING rows={t.dims[1]}")
                continue
            w = row_values(data, t.type_id, r, t.dims[0])
            f32s = dot_f32seq(data, t.type_id, r, t.dims[0])
            bits = struct.unpack("<I", struct.pack("<f", f32s))[0]
            print(f"row {name} {r} f64={dot_f64(w):.9e} "
                  f"f32seq={f32s:.9e} f32seq_bits={bits:08x} "
                  f"w0={w[0]:.9e} w255={w[255]:.9e} "
                  f"wsum={sum(w):.9e}")


if __name__ == "__main__":
    main()
