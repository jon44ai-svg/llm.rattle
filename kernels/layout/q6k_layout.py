#!/usr/bin/env python3
"""Q6_K block layout reference (s36): float dequant on top of the exact
unpack in kernels/q6k/q6k_ref.py; checked bitwise vs gguf-py in test_layout.py.

block_q6_K, 210 bytes / 256 weights (6.5625 bits/weight):
  [0:128]   ql     u8[128] low 4 bits
  [128:192] qh     u8[64]  high 2 bits, 4 weights/byte
  [192:208] scales i8[16]  one per 16-weight subblock, sequential j = i/16
  [208:210] d      f16
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "q6k"))
import q6k_ref as R  # noqa: E402

BLOCK_BYTES = 210
QK_K = 256


def dequant_block(block: bytes) -> np.ndarray:
    """f32, ggml order: (d*sc)*(u-32), no FMA."""
    assert len(block) == BLOCK_BYTES
    d = np.float32(np.frombuffer(block[208:210], np.float16)[0])
    out = np.empty(QK_K, np.float32)
    for i in range(QK_K):
        sc = np.float32(R._i8(block[192 + i // 16]))
        out[i] = np.float32(d * sc) * np.float32(R.q6_at(block, i) - 32)
    return out
