#!/usr/bin/env python3
"""Q4_K block layout reference (s35). Scalar, per element, written from
ggml `block_q4_K` / `get_scale_min_k4` / `dequantize_row_q4_K` shape;
checked against gguf-py's vectorised dequantizer in test_layout.py.

block_q4_K, 144 bytes / 256 weights (4.5 bits/weight):
  [0:2]    d      f16  super-block scale for the 6-bit scales
  [2:4]    dmin   f16  super-block scale for the 6-bit mins
  [4:16]   scales u8[12]  8 x (6-bit scale, 6-bit min), packed
  [16:144] qs     u8[128] 4-bit weights, 2 per byte
"""
from __future__ import annotations

import numpy as np

BLOCK_BYTES = 144
QK_K = 256


def scale_min(block: bytes, j: int) -> tuple[int, int]:
    """ggml get_scale_min_k4(j, scales): 6-bit (sc, m) of subblock j in 0..8."""
    q = block[4:16]
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def q4_at(block: bytes, i: int) -> int:
    """4-bit weight of element i: 64-element chunks; low nibbles of
    qs[32c..32c+32] are elements 64c..64c+31, high nibbles 64c+32..64c+63."""
    chunk, within = divmod(i, 64)
    b = block[16 + 32 * chunk + within % 32]
    return b & 0x0F if within < 32 else b >> 4


def dequant_block(block: bytes) -> np.ndarray:
    """f32, ggml order: (d*sc)*q - (dmin*m), no FMA contraction."""
    assert len(block) == BLOCK_BYTES
    d = np.float32(np.frombuffer(block[0:2], np.float16)[0])
    dmin = np.float32(np.frombuffer(block[2:4], np.float16)[0])
    out = np.empty(QK_K, np.float32)
    for i in range(QK_K):
        sc, m = scale_min(block, i // 32)
        out[i] = np.float32(d * np.float32(sc)) * np.float32(q4_at(block, i)) - np.float32(dmin * np.float32(m))
    return out


def block_ints(block: bytes, q) -> tuple[int, int]:
    """Exact integer parts of a Q4_K x Q8_K dot:
    T_sc = sum_j sc_j * sum_{i in j} q4_i * q_i     (|T_sc| <= 8*63*32*15*127 = 30723840)
    T_m  = sum_j m_j  * sum_{i in j} q_i  (bsums)   (|T_m|  <= 8*63*32*127    = 2048256)
    vec_dot = d_q8 * (d * T_sc - dmin * T_m)        (float, outside kernel)"""
    t_sc = t_m = 0
    for j in range(8):
        sc, m = scale_min(block, j)
        idx = range(32 * j, 32 * j + 32)
        t_sc += sc * sum(q4_at(block, i) * q[i] for i in idx)
        t_m += m * sum(q[i] for i in idx)
    return t_sc, t_m
