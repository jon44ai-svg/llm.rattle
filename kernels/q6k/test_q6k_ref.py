#!/usr/bin/env python3
"""s31: Q6_K scalar reference exactness vs llama.cpp's gguf-py dequantizer.

Oracle: `gguf.quants.dequantize(..., Q6_K)` from llama.cpp's gguf-py
(pip `gguf`), an implementation independent of q6k_ref.{rt,py}.
With the block's f16 `d` set to 1.0 (0x3C00) the oracle's output is
exactly `scales[j] * (u[i] - 32)` as small integers in f32, so:

  1. unpack: oracle(scales=1) + 32 == unpack_block(block), all 256 lanes
  2. T: sum_i int(oracle_i) * q_i == block_t_direct == block_t_via_u6
  3. float epilogue sanity with random f16 d: sum(y*q) ~= d * T

Also regenerates `golden_q6k_ref.txt`: the exact lines q6k_ref.rt's
`main` must print (same LCG, same seed), so a Colab/Rattle run can be
diffed against it.

Run: python3 -I kernels/q6k/test_q6k_ref.py   (needs numpy + gguf)
"""
from __future__ import annotations

import os
import struct
import sys

import numpy as np
from gguf import GGMLQuantizationType
from gguf.quants import dequantize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q6k_ref as R  # noqa: E402

F16_ONE = struct.pack("<e", 1.0)


def oracle(blocks: list[bytes]) -> np.ndarray:
    data = np.frombuffer(b"".join(blocks), dtype=np.uint8)
    return dequantize(data, GGMLQuantizationType.Q6_K).reshape(len(blocks), 256)


def with_d_one(block: bytes) -> bytes:
    return block[:208] + F16_ONE


def with_scales(block: bytes, scale: int) -> bytes:
    return block[:192] + bytes([scale & 0xFF] * 16) + block[208:]


def boundary_blocks() -> list[bytes]:
    out = []
    for fill in (0x00, 0xFF, 0x55, 0xAA, 0x0F, 0xF0):
        for sc in (1, -1, 127, -128, 0):
            out.append(with_d_one(with_scales(bytes([fill] * 210), sc)))
    return out


def main() -> int:
    rng = R.Lcg(0x5136_5F4B_7333_3100)  # independent of the .rt seed
    blocks = boundary_blocks() + [with_d_one(R.random_block(rng)) for _ in range(4096)]
    qs = [R.make_data_u6(256, rng)[1] for _ in blocks]
    # boundary q vectors on the first boundary blocks too
    for k, qv in enumerate(([127] * 256, [-127] * 256, [0] * 256)):
        qs[k] = qv

    # 1. unpack vs oracle (scales forced to 1, d = 1.0)
    unit = [with_scales(b, 1) for b in blocks]
    y1 = oracle(unit)
    for b, row in zip(unit, y1):
        u = R.unpack_block(b)
        assert [int(v) + 32 for v in row] == u, "unpack mismatch vs gguf Q6_K"
        assert all(float(v).is_integer() for v in row)

    # 2. exact integer T vs oracle-derived T
    y = oracle(blocks)
    for b, q, row in zip(blocks, qs, y):
        t_oracle = sum(int(v) * qi for v, qi in zip(row, q))
        assert R.block_t_direct(b, q) == t_oracle, "block_t_direct mismatch"
        assert R.block_t_via_u6(b, q) == t_oracle, "block_t_via_u6 mismatch"
    n_blocks = len(blocks)

    # 3. float epilogue sanity with random f16 d (finite, normal range)
    frng = np.random.default_rng(31)
    worst = 0.0
    fblocks, fqs = [], []
    for b, q in zip(blocks[:512], qs[:512]):
        d = np.float16(frng.uniform(1e-4, 1e-1) * frng.choice([-1, 1]))
        fblocks.append(b[:208] + d.tobytes())
        fqs.append(q)
    yf = oracle(fblocks)
    for b, q, row in zip(fblocks, fqs, yf):
        d = float(np.frombuffer(b[208:], dtype=np.float16)[0])
        t = R.block_t_direct(b, q)
        ref = d * t
        got = float(np.dot(row.astype(np.float64), np.asarray(q, dtype=np.float64)))
        if ref != 0:
            worst = max(worst, abs(got - ref) / abs(ref))
        else:
            assert got == 0.0
    assert worst < 1e-6, worst

    # golden lines for q6k_ref.rt
    lines: list[str] = []
    R.check_correctness(log=lines.append)
    with open(os.path.join(HERE, "golden_q6k_ref.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print(f"unpack ok: {n_blocks} blocks x 256 lanes vs gguf Q6_K dequant")
    print(f"T exact ok: {n_blocks} blocks (30 boundary + 4096 random), direct and via_u6")
    print(f"float epilogue ok: 512 blocks, worst rel err {worst:.3e}")
    print("golden_q6k_ref.txt:")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
