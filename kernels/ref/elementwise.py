#!/usr/bin/env python3
"""f32 elementwise / vector kernel references (s40-s47, s50).

Each function computes in float32 in the order a scalar Rattle kernel
would (sequential f32 accumulation) so a Rattle port can be compared
element by element; test_elementwise.py checks each against float64
oracles and the algebraic properties the transformer relies on.
Semantics follow archive/transformer/DESIGN.md §2 (Qwen3, NeoX RoPE, eps 1e-6).
"""
from __future__ import annotations

import numpy as np

f32 = np.float32


# s40 ---------------------------------------------------------------
def dot_f32(a, b) -> np.float32:
    """Sequential f32 accumulation, left to right."""
    a = np.asarray(a, f32); b = np.asarray(b, f32)
    assert a.shape == b.shape and a.ndim == 1
    acc = f32(0)
    for x, y in zip(a, b):
        acc = f32(acc + f32(x * y))
    return acc


def axpy_f32(alpha, x, y) -> np.ndarray:
    """y + alpha*x, unfused: f32(y + f32(alpha*x)). Returns a new array."""
    x = np.asarray(x, f32); y = np.asarray(y, f32)
    assert x.shape == y.shape
    return (y + (f32(alpha) * x).astype(f32)).astype(f32)


# s41 ---------------------------------------------------------------
def rmsnorm_f32(x, w, eps=1e-6) -> np.ndarray:
    """y_i = x_i * (1/sqrt(mean(x^2) + eps)) * w_i. Sum of squares in f32,
    sequential; scale computed once in f32, then two f32 multiplies."""
    x = np.asarray(x, f32); w = np.asarray(w, f32)
    assert x.shape == w.shape and x.size > 0 and eps > 0
    ss = f32(0)
    for v in x:
        ss = f32(ss + f32(v * v))
    mean = f32(ss / f32(x.size))
    scale = f32(f32(1) / np.sqrt(f32(mean + f32(eps)), dtype=f32))
    return ((x * scale).astype(f32) * w).astype(f32)


def rmsnorm_heads_f32(x, w, n_heads, eps=1e-6):
    """QK-norm: per-head RMSNorm over head_dim, same weight for every head."""
    x = np.asarray(x, f32).reshape(n_heads, -1)
    return np.concatenate([rmsnorm_f32(h, w, eps) for h in x])


# s43 ---------------------------------------------------------------
def rope_table(max_ctx: int, head_dim: int, theta: float = 1_000_000.0):
    """cos/sin [max_ctx][head_dim/2], freq_i = theta^(-2i/D), angle = pos*freq_i,
    computed in f64 and stored f32 (DESIGN §2.3)."""
    assert head_dim % 2 == 0
    half = head_dim // 2
    freq = theta ** (-2.0 * np.arange(half, dtype=np.float64) / head_dim)
    ang = np.arange(max_ctx, dtype=np.float64)[:, None] * freq[None, :]
    return np.cos(ang).astype(f32), np.sin(ang).astype(f32)


# s44 ---------------------------------------------------------------
def rope_apply_f32(x, n_heads, pos, cos, sin):
    """NeoX rotate-half on each head: pairs (i, i+D/2).
    y[i] = x[i]c - x[i+h]s ; y[i+h] = x[i+h]c + x[i]s  (f32, unfused)."""
    x = np.asarray(x, f32).reshape(n_heads, -1)
    h = x.shape[1] // 2
    c, s = cos[pos], sin[pos]
    a, b = x[:, :h], x[:, h:]
    y0 = ((a * c).astype(f32) - (b * s).astype(f32)).astype(f32)
    y1 = ((b * c).astype(f32) + (a * s).astype(f32)).astype(f32)
    return np.concatenate([y0, y1], axis=1).reshape(-1)


# s45 ---------------------------------------------------------------
def softmax_f32(z) -> np.ndarray:
    """Max-subtracted softmax. -inf entries (masked) give 0; all -inf is rejected."""
    z = np.asarray(z, f32)
    assert z.ndim == 1 and z.size > 0 and not np.isnan(z).any()
    m = z.max()
    assert np.isfinite(m), "all entries masked or +inf"
    e = np.exp((z - m).astype(f32)).astype(f32)
    s = f32(0)
    for v in e:
        s = f32(s + v)
    return (e / s).astype(f32)


# s46 ---------------------------------------------------------------
def silu_f32(z) -> np.ndarray:
    """z / (1 + exp(-z)) in f32 (ggml_silu_f32 form). exp overflow to +inf
    for z < ~-88.7 yields -0.0, never NaN."""
    z = np.asarray(z, f32)
    with np.errstate(over="ignore"):
        return (z / (f32(1) + np.exp(-z).astype(f32))).astype(f32)


def swiglu_f32(gate, up) -> np.ndarray:
    return (silu_f32(gate) * np.asarray(up, f32)).astype(f32)


# s47 ---------------------------------------------------------------
def residual_add_f32(x, r) -> np.ndarray:
    x = np.asarray(x, f32); r = np.asarray(r, f32)
    assert x.shape == r.shape
    return (x + r).astype(f32)


# s50 ---------------------------------------------------------------
def argmax_greedy(logits) -> int:
    """Lowest index of the maximum. NaN logits are an error (a NaN means a
    broken forward pass; picking around it would hide the bug)."""
    z = np.asarray(logits, f32)
    assert z.ndim == 1 and z.size > 0
    if np.isnan(z).any():
        raise ValueError("NaN in logits")
    best, bi = z[0], 0
    for i in range(1, z.size):
        if z[i] > best:
            best, bi = z[i], i
    return bi
