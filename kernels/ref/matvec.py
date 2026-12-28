#!/usr/bin/env python3
"""Matvec references: Q4_K / Q6_K weights x Q8_K activations (s37, s38, s39),
embedding row dequant (s48) and LM-head tensor choice (s49).

Executable references for the Rattle kernels (not built here). The
integer layer (S, M, T per block) is exact in int64 numpy and is checked
against the scalar layout references in kernels/layout and kernels/q6k;
the float epilogue is checked to tolerance against a float64 dot of the
dequantized weights (gguf-py) and dequantized activations.
Layouts: kernels/layout/README.md. Algebra: archive/transformer/DESIGN.md §3.
"""
from __future__ import annotations

import numpy as np

QK_K = 256
Q4K_BYTES, Q6K_BYTES = 144, 210


# ---------- Q8_K activation (ggml block_q8_K: f32 d, 256 x i8, 16 x i16 bsums)

def quantize_q8k(x: np.ndarray):
    """Per 256-block: d = max|x|/127, q = round_half_even(x/d) in -127..127.
    Returns (d f32[nb], q i8[nb,256], bsums i16[nb,16]). ggml's own
    quantize_row_q8_K uses a signed iscale multiply; per DESIGN §3 the
    criterion is tolerance vs reference, so this simpler form is the spec."""
    x = np.asarray(x, np.float32)
    assert x.ndim == 1 and x.size % QK_K == 0
    xb = x.reshape(-1, QK_K)
    amax = np.abs(xb).max(axis=1)
    d = (amax / np.float32(127)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(d[:, None] > 0, np.rint(xb / d[:, None]), 0)
    q = np.clip(q, -127, 127).astype(np.int8)
    bsums = q.reshape(-1, 16, 16).astype(np.int32).sum(axis=2).astype(np.int16)
    return d, q, bsums


def dequant_q8k(d, q):
    return (d[:, None].astype(np.float64) * q.astype(np.float64)).reshape(-1)


# ---------- integer unpack (vectorised, independent of gguf-py)

def q4k_unpack(blocks: np.ndarray):
    """blocks u8[nb,144] -> d f32[nb], dmin f32[nb], sc i64[nb,8], m i64[nb,8], q i64[nb,256]."""
    d = blocks[:, 0:2].copy().view(np.float16).astype(np.float32)[:, 0]
    dmin = blocks[:, 2:4].copy().view(np.float16).astype(np.float32)[:, 0]
    s = blocks[:, 4:16].astype(np.int64)
    sc = np.empty((len(blocks), 8), np.int64)
    m = np.empty((len(blocks), 8), np.int64)
    sc[:, :4] = s[:, 0:4] & 63
    m[:, :4] = s[:, 4:8] & 63
    sc[:, 4:] = (s[:, 8:12] & 0xF) | ((s[:, 0:4] >> 6) << 4)
    m[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    qs = blocks[:, 16:144].astype(np.int64).reshape(-1, 4, 32)  # 4 chunks of 64
    q = np.stack([qs & 0xF, qs >> 4], axis=2).reshape(-1, QK_K)
    return d, dmin, sc, m, q


def q6k_unpack(blocks: np.ndarray):
    """blocks u8[nb,210] -> d f32[nb], sc i64[nb,16], u i64[nb,256] (0..63)."""
    ql = blocks[:, 0:128].astype(np.int64).reshape(-1, 2, 64)
    qh = blocks[:, 128:192].astype(np.int64).reshape(-1, 2, 32)
    sc = blocks[:, 192:208].astype(np.int8).astype(np.int64)
    d = blocks[:, 208:210].copy().view(np.float16).astype(np.float32)[:, 0]
    lo = np.stack([ql[:, :, :32] & 0xF, ql[:, :, 32:] & 0xF, ql[:, :, :32] >> 4, ql[:, :, 32:] >> 4], axis=2)
    hi = np.stack([(qh >> s) & 3 for s in (0, 2, 4, 6)], axis=2)
    u = (lo | (hi << 4)).reshape(-1, QK_K)
    return d, sc, u


# ---------- per-block integer parts (exact)

def q4k_block_ints(blocks, q8):
    """S[nb] = sum_j sc_j * sum_{i in j} q4_i*q8_i ; M[nb] = sum_j m_j * bsum32_j."""
    _, _, sc, m, q = q4k_unpack(blocks)
    prod = (q * q8.astype(np.int64)).reshape(-1, 8, 32).sum(axis=2)
    bs32 = q8.astype(np.int64).reshape(-1, 8, 32).sum(axis=2)
    return (sc * prod).sum(axis=1), (m * bs32).sum(axis=1)


def q6k_block_ints(blocks, q8):
    """T[nb] = sum_j sc_j * sum_{i in j} (u_i-32)*q8_i."""
    _, sc, u = q6k_unpack(blocks)
    prod = ((u - 32) * q8.astype(np.int64)).reshape(-1, 16, 16).sum(axis=2)
    return (sc * prod).sum(axis=1)


# ---------- row dot / matvec

def row_blocks(row_bytes: bytes, block_bytes: int) -> np.ndarray:
    a = np.frombuffer(row_bytes, np.uint8)
    assert a.size % block_bytes == 0
    return a.reshape(-1, block_bytes)


def vec_dot_q4k(row_bytes: bytes, act) -> float:
    """s37: one Q4_K row (nb blocks) . Q8_K activation (nb blocks), f64 epilogue.
    sum_b d_a[b] * (d_w[b]*S[b] - dmin_w[b]*M[b])."""
    da, q8, _ = act
    b = row_blocks(row_bytes, Q4K_BYTES)
    assert len(b) == len(da)
    d, dmin, *_ = q4k_unpack(b)
    S, M = q4k_block_ints(b, q8)
    return float(np.sum(da.astype(np.float64) * (d.astype(np.float64) * S - dmin.astype(np.float64) * M)))


def vec_dot_q6k(row_bytes: bytes, act) -> float:
    da, q8, _ = act
    b = row_blocks(row_bytes, Q6K_BYTES)
    assert len(b) == len(da)
    d, _, _ = q6k_unpack(b)
    T = q6k_block_ints(b, q8)
    return float(np.sum(da.astype(np.float64) * d.astype(np.float64) * T))


def matvec(weight: bytes, rows: int, cols: int, qtype: str, x: np.ndarray, row_tile: int = 1) -> np.ndarray:
    """s38/s39: y = W x for a row-major [rows, cols] Q4_K or Q6_K tensor.
    x is f32[cols], quantized to Q8_K once and shared across rows.
    row_tile groups rows per pass (the interleaving knob of DESIGN §3);
    results must not depend on it, which the tests assert."""
    assert cols % QK_K == 0
    bb = {"Q4_K": Q4K_BYTES, "Q6_K": Q6K_BYTES}[qtype]
    row_len = cols // QK_K * bb
    assert len(weight) == rows * row_len
    act = quantize_q8k(x)
    dot = vec_dot_q4k if qtype == "Q4_K" else vec_dot_q6k
    y = np.empty(rows, np.float64)
    for r0 in range(0, rows, row_tile):
        for r in range(r0, min(rows, r0 + row_tile)):
            y[r] = dot(weight[r * row_len:(r + 1) * row_len], act)
    return y.astype(np.float32)


# ---------- s48 embedding row, s49 LM head

def embed_row(weight: bytes, n_embd: int, qtype: str, token: int) -> np.ndarray:
    """Dequantize one row of token_embd [vocab, n_embd] to f32. No sqrt(H)
    scaling (Qwen3). Q6_K/Q4_K via the layout dequant; F32/F16 direct."""
    if qtype in ("F32", "F16"):
        dt = np.float32 if qtype == "F32" else np.float16
        a = np.frombuffer(weight, dt).reshape(-1, n_embd)
        return a[token].astype(np.float32)
    bb = {"Q4_K": Q4K_BYTES, "Q6_K": Q6K_BYTES}[qtype]
    row_len = n_embd // QK_K * bb
    b = row_blocks(weight[token * row_len:(token + 1) * row_len], bb)
    if qtype == "Q6_K":
        d, sc, u = q6k_unpack(b)
        w = (d[:, None] * np.repeat(sc, 16, axis=1).astype(np.float32)) * (u - 32).astype(np.float32)
    else:
        d, dmin, sc, m, q = q4k_unpack(b)
        w = (d[:, None] * np.repeat(sc, 32, axis=1).astype(np.float32)) * q.astype(np.float32) \
            - (dmin[:, None] * np.repeat(m, 32, axis=1).astype(np.float32))
    return w.astype(np.float32).reshape(-1)


def lm_head_tensor(tensor_names) -> tuple[str, bool]:
    """s49: GGUF tensor used for logits and whether it is tied.
    'output.weight' if present (untied), else 'token_embd.weight' (tied).
    Raises if neither exists."""
    names = set(tensor_names)
    if "output.weight" in names:
        return "output.weight", False
    if "token_embd.weight" in names:
        return "token_embd.weight", True
    raise KeyError("no output.weight or token_embd.weight in GGUF")
