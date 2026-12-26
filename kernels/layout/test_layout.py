#!/usr/bin/env python3
"""s35/s36: Q4_K and Q6_K layout references vs llama.cpp gguf-py dequant.

Bitwise f32 equality on boundary + random blocks with finite f16 d/dmin,
plus (Q4_K) the integer T_sc/T_m decomposition vs a float oracle dot.
Run: python3 -I kernels/layout/test_layout.py  (needs numpy + gguf)
"""
from __future__ import annotations

import os
import struct
import sys

import numpy as np
from gguf import GGMLQuantizationType as T
from gguf.quants import dequantize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q4k_layout as Q4  # noqa: E402
import q6k_layout as Q6  # noqa: E402


def finite_f16(rng) -> bytes:
    while True:
        b = rng.integers(0, 65536).item()
        if (b >> 10) & 0x1F != 0x1F:  # not inf/nan
            return struct.pack("<H", b)


def blocks(rng, nbytes, dpos, n_random):
    out = []
    for fill in (0x00, 0xFF, 0x55, 0xAA, 0x0F, 0xF0, 0x3F, 0xC0):
        for d in (1.0, -1.0, 0.5, 65504.0, 6.1e-5):
            b = bytearray([fill] * nbytes)
            for p in dpos:
                b[p:p + 2] = struct.pack("<e", d)
            out.append(bytes(b))
    for _ in range(n_random):
        b = bytearray(rng.integers(0, 256, nbytes, dtype=np.uint8).tobytes())
        for p in dpos:
            b[p:p + 2] = finite_f16(rng)
        out.append(bytes(b))
    return out


def check(name, qtype, ref, bl):
    oracle = dequantize(np.frombuffer(b"".join(bl), np.uint8), qtype).reshape(len(bl), 256)
    for k, (b, row) in enumerate(zip(bl, oracle)):
        mine = ref(b)
        ok = np.array_equal(mine.view(np.uint32), row.astype(np.float32).view(np.uint32))
        if not ok:
            nan_same = np.isnan(mine) & np.isnan(row)
            assert np.array_equal(np.where(nan_same, 0, mine), np.where(nan_same, 0, row)), (name, k)
    print(f"{name}: {len(bl)} blocks bitwise equal to gguf-py dequant")
    return oracle


def main():
    rng = np.random.default_rng(3536)
    b4 = blocks(rng, 144, (0, 2), 2048)
    o4 = check("Q4_K", T.Q4_K, Q4.dequant_block, b4)
    b6 = blocks(rng, 210, (208,), 2048)
    check("Q6_K", T.Q6_K, Q6.dequant_block, b6)

    # Q4_K integer decomposition vs float oracle dot (finite rows only)
    worst, n = 0.0, 0
    for b, row in zip(b4, o4):
        if not np.all(np.isfinite(row)):
            continue
        q = rng.integers(-127, 128, 256).tolist()
        t_sc, t_m = Q4.block_ints(b, q)
        assert abs(t_sc) <= 30723840 and abs(t_m) <= 2048256
        d = float(np.frombuffer(b[0:2], np.float16)[0])
        dmin = float(np.frombuffer(b[2:4], np.float16)[0])
        ref = d * t_sc - dmin * t_m
        got = float(np.dot(row.astype(np.float64), np.asarray(q, np.float64)))
        scale = sum(abs(float(v)) * abs(qi) for v, qi in zip(row, q)) or 1.0
        worst = max(worst, abs(got - ref) / scale)
        n += 1
    assert worst < 1e-6, worst
    print(f"Q4_K integer T_sc/T_m decomposition: {n} blocks, worst err/|terms| {worst:.2e}")


if __name__ == "__main__":
    main()
