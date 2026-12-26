#!/usr/bin/env python3
"""Tests for elementwise.py (s40-s47, s50). Run: python3 -I kernels/ref/test_elementwise.py"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import elementwise as E  # noqa: E402

rng = np.random.default_rng(40)
f32, f64 = np.float32, np.float64
U = 2.0 ** -24  # f32 unit roundoff


def gamma(n):
    return n * U / (1 - n * U)


def ulps(a, b):
    """ulp distance between f32 arrays (sign-aware, ordered int mapping)."""
    def key(x):
        i = np.asarray(x, f32).view(np.int32).astype(np.int64)
        return np.where(i < 0, -(i & 0x7FFFFFFF), i)
    return np.abs(key(a) - key(b))


def t_dot_axpy():
    worst = 0.0
    for n in (1, 128, 1024, 2048, 3072, 6144):
        a = rng.standard_normal(n).astype(f32); b = rng.standard_normal(n).astype(f32)
        got = f64(E.dot_f32(a, b))
        ref = float(np.dot(a.astype(f64), b.astype(f64)))
        bound = gamma(n) * float(np.abs(a.astype(f64)) @ np.abs(b.astype(f64)))
        assert abs(got - ref) <= bound, (n, got, ref, bound)
        worst = max(worst, abs(got - ref) / bound)
    x = rng.standard_normal(4096).astype(f32); y = rng.standard_normal(4096).astype(f32)
    z = E.axpy_f32(0.37, x, y)
    ax = f64(f32(0.37)) * x.astype(f64)
    exact = y.astype(f64) + ax
    assert np.all(np.abs(z - exact) <= U * (np.abs(ax) + np.abs(exact)) * (1 + 1e-12))  # two roundings
    assert np.array_equal(z, (y + (f32(0.37) * x).astype(f32)).astype(f32))
    return f"s40 dot within gamma_n bound on n<=6144 (worst {worst:.3f} of bound); axpy within u(|ax|+|y+ax|), unfused"


def t_rmsnorm():
    worst_rel = 0.0
    for n in (128, 1024, 2048):
        for scale in (1e-3, 1.0, 1e3):
            x = (rng.standard_normal(n) * scale).astype(f32)
            w = rng.uniform(0.5, 1.5, n).astype(f32)
            y = E.rmsnorm_f32(x, w)
            xd = x.astype(f64)
            ref = xd / np.sqrt(np.mean(xd * xd) + 1e-6) * w.astype(f64)
            rel = np.abs(y - ref) / np.maximum(np.abs(ref), 1e-30)
            bound = 0.5 * gamma(n) + 6 * U
            assert rel.max() <= bound, (n, scale, rel.max(), bound)
            worst_rel = max(worst_rel, rel.max())
    # contract properties (s42)
    x = rng.standard_normal(1024).astype(f32); w = np.ones(1024, f32)
    y = E.rmsnorm_f32(x, w).astype(f64)
    assert abs(np.mean(y * y) - 1) < 1e-5                     # unit RMS when eps << mean(x^2)
    assert np.all(np.sign(y) == np.sign(x))                     # sign preserving (w > 0)
    y2 = E.rmsnorm_f32((x * f32(4)).astype(f32), w).astype(f64)  # scale invariance (power of 2)
    assert np.max(np.abs(y2 - y)) < 1e-5
    z = E.rmsnorm_f32(np.zeros(16, f32), np.ones(16, f32))        # zero input -> zero, no NaN
    assert not np.isnan(z).any() and not z.any()
    qk = E.rmsnorm_heads_f32(rng.standard_normal(16 * 128), np.ones(128, f32), 16).reshape(16, 128).astype(f64)
    assert np.allclose(np.mean(qk * qk, axis=1), 1, atol=1e-5)  # QK-norm per head
    return f"s41 rmsnorm rel err {worst_rel:.2e} <= 0.5*gamma_n + 6u; s42 properties ok (unit RMS, sign, scale invariance, zero input, per-head)"


def t_rope():
    D, ctx, theta = 128, 4096, 1_000_000.0
    cos, sin = E.rope_table(ctx, D, theta)
    assert cos.shape == (ctx, D // 2)
    assert np.all(cos[0] == 1) and np.all(sin[0] == 0)
    i, p = 7, 3001
    exp = p * theta ** (-2 * i / D)
    assert cos[p, i] == f32(np.cos(exp)) and sin[p, i] == f32(np.sin(exp))
    assert np.allclose(cos.astype(f64) ** 2 + sin.astype(f64) ** 2, 1, atol=2e-7)
    t1 = "s43 table f64->f32, pos 0 identity, spot values exact, cos^2+sin^2=1"

    nh = 16
    q = rng.standard_normal(nh * D).astype(f32)
    for pos in (0, 1, 17, 4095):
        y = E.rope_apply_f32(q, nh, pos, cos, sin)
        # independent HF-style rotate_half formulation in f64
        qh = q.reshape(nh, D).astype(f64)
        c = np.concatenate([cos[pos], cos[pos]]).astype(f64)
        s = np.concatenate([sin[pos], sin[pos]]).astype(f64)
        rot = np.concatenate([-qh[:, D // 2:], qh[:, :D // 2]], axis=1)
        ref = qh * c + rot * s
        assert np.max(np.abs(y.reshape(nh, D) - ref)) < 1e-5, pos
        assert np.allclose(np.linalg.norm(y.reshape(nh, D), axis=1), np.linalg.norm(qh, axis=1), rtol=1e-5)
    assert np.array_equal(E.rope_apply_f32(q, nh, 0, cos, sin), q)
    # relative position: <rope(q,m), rope(k,n)> depends only on m-n
    k = rng.standard_normal(D).astype(f32); q1 = q[:D]
    vals = [float(np.dot(E.rope_apply_f32(q1, 1, m, cos, sin).astype(f64),
                         E.rope_apply_f32(k, 1, m - 5, cos, sin).astype(f64))) for m in (5, 100, 2000, 4000)]
    assert max(vals) - min(vals) < 1e-3 * (abs(vals[0]) + 1)
    # NeoX vs interleaved must differ (guards against the wrong convention)
    inter = q1.reshape(-1, 2).astype(f64)
    freq = theta ** (-2.0 * np.arange(D // 2) / D) * 17
    alt = np.stack([inter[:, 0] * np.cos(freq) - inter[:, 1] * np.sin(freq),
                    inter[:, 1] * np.cos(freq) + inter[:, 0] * np.sin(freq)], axis=1).reshape(-1)
    assert np.max(np.abs(alt - E.rope_apply_f32(q1, 1, 17, cos, sin))) > 1e-2
    return t1, "s44 NeoX apply matches rotate_half oracle (<1e-5), norm preserved, pos 0 identity, relative-position invariant, differs from interleaved"


def t_softmax():
    worst = 0.0
    for n in (1, 2, 17, 512, 4096):
        for sc in (1.0, 30.0, 1e4):
            z = (rng.standard_normal(n) * sc).astype(f32)
            p = E.softmax_f32(z)
            zd = z.astype(f64); e = np.exp(zd - zd.max()); ref = e / e.sum()
            assert np.all(np.isfinite(p)) and abs(float(p.astype(f64).sum()) - 1) < 1e-5
            worst = max(worst, float(np.max(np.abs(p - ref))))
    assert worst < 1e-6
    z = np.array([1.0, -np.inf, 2.0, -np.inf], f32)  # causal-mask entries
    p = E.softmax_f32(z)
    assert p[1] == 0 and p[3] == 0 and abs(p[0] + p[2] - 1) < 1e-7
    for bad in (np.array([-np.inf, -np.inf], f32), np.array([np.nan, 1], f32)):
        try:
            E.softmax_f32(bad); raise AssertionError("expected rejection")
        except AssertionError as e:
            if str(e) == "expected rejection":
                raise
    return f"s45 softmax abs err {worst:.1e} vs f64 up to |z|~1e4, masked -inf -> 0, all-masked/NaN rejected"


def t_silu():
    z = np.linspace(-100, 100, 2_000_001).astype(f32)
    extra = np.array([0.0, -0.0, 1e-30, -1e-30, 88.0, -88.0, 88.8, -88.8, 3.4e38, -3.4e38], f32)
    z = np.concatenate([z, extra])
    got = E.silu_f32(z)
    assert not np.isnan(got).any()
    zd = z.astype(f64)
    with np.errstate(over="ignore"):
        ref = (zd / (1 + np.exp(-zd))).astype(f32)
    u = ulps(got, ref)
    big = np.abs(z) < 80  # where results are normal numbers
    g = E.swiglu_f32(z[:1000], np.full(1000, 2, f32))
    assert np.array_equal(g, (got[:1000] * f32(2)).astype(f32))
    assert u[big].max() <= 4
    absmax = float(np.max(np.abs(got[~big].astype(f64) - ref[~big].astype(f64))[np.isfinite(ref[~big])]))
    assert absmax < 1e-35  # z < -88.7: exp(-z) overflows, result flushes to -0.0
    return f"s46 silu max {int(u[big].max())} ulp for |z|<80; beyond, abs err {absmax:.1e} (flush to -0.0 for z<-88.7), no NaN on 2M+10 points; swiglu = silu(gate)*up"


def t_residual_argmax():
    x = rng.standard_normal(2048).astype(f32); r = rng.standard_normal(2048).astype(f32)
    assert np.array_equal(E.residual_add_f32(x, r), (x + r).astype(f32))
    assert np.array_equal(E.residual_add_f32(x, r), E.residual_add_f32(r, x))  # commutative, bitwise
    s47 = "s47 residual add bitwise IEEE f32, commutative"
    v = rng.standard_normal(151936).astype(f32)
    assert E.argmax_greedy(v) == int(np.argmax(v))
    v[10] = v[99] = f32(100)
    assert E.argmax_greedy(v) == 10                                  # tie -> lowest index
    assert E.argmax_greedy(np.full(5, -np.inf, f32)) == 0
    v[5] = np.nan
    try:
        E.argmax_greedy(v); raise AssertionError("NaN accepted")
    except ValueError:
        pass
    return s47, "s50 argmax over 151936 logits = numpy argmax, ties -> lowest index, NaN rejected"


if __name__ == "__main__":
    for line in (t_dot_axpy(), t_rmsnorm(), *t_rope(), t_softmax(), t_silu(), *t_residual_argmax()):
        print(line)
    print("all elementwise tests ok")
