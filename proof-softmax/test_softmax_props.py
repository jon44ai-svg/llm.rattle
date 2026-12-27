#!/usr/bin/env python3
"""s176 property tests for softmax bounds/monotonicity/stability.

Mirrors engine-v17 attention softmax in f32 (sentinel mx=-1e6,
e=expf(z-mx) via libm expf, sequential denom, p=e/denom) and the
s45 reference contract. The Rattle-core exp itself is exercised by
softmax_check.rt / run.sh; libm expf here is a second, independent
exp implementation, so properties that hold in both are not an
artefact of one exp. Run: python3 -I proof-softmax/test_softmax_props.py
"""
import ctypes
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "kernels", "ref"))
import elementwise as E  # noqa: E402

f32, f64 = np.float32, np.float64
U = 2.0 ** -24
_libm = ctypes.CDLL("libm.so.6")
_libm.expf.restype = ctypes.c_float
_libm.expf.argtypes = [ctypes.c_float]


def expf(x):
    return f32(_libm.expf(ctypes.c_float(float(x))))


def engine_softmax(z):
    """engine-v17 attention softmax, exactly: sentinel max, seq denom."""
    z = [f32(v) for v in z]
    mx = f32(-1000000.0)
    for v in z:
        if v > mx:
            mx = v
    with np.errstate(all="ignore"):
        e = [expf(f32(v - mx)) for v in z]
        denom = f32(0.0)
        for v in e:
            denom = f32(denom + v)
        return np.array([f32(v / denom) for v in e], f32)


def exact_softmax(z):
    zd = np.asarray(z, f64)
    e = np.exp(zd - zd.max())
    return e / e.sum()


def gamma(n):
    return n * U / (1 - n * U)


def sum_bound(n):
    g = gamma(n - 1)
    return g / (1 - g) + U


rng = np.random.default_rng(176)


def t_bounds_sum_order():
    worst_sum = worst_abs = 0.0
    for n in (1, 2, 3, 17, 128, 512, 2048, 4096):
        for sc in (0.01, 1.0, 30.0, 1e3, 1e5):
            for _ in range(30):
                z = (rng.standard_normal(n) * sc).astype(f32)
                if n >= 3:
                    z[2] = z[0]
                p = engine_softmax(z)
                assert np.all(p >= 0) and np.all(p <= 1), (n, sc)
                err = abs(float(p.astype(f64).sum()) - 1)
                assert err <= sum_bound(n), (n, sc, err, sum_bound(n))
                worst_sum = max(worst_sum, err / sum_bound(n))
                ref = exact_softmax(z)
                worst_abs = max(worst_abs, float(np.max(np.abs(p - ref))))
                if n >= 3:
                    assert p[2] == p[0]  # equal logits, bitwise equal p
                order = np.argsort(z, kind="stable")
                assert np.all(np.diff(p[order].astype(f64)) >= 0)
                assert p[np.argmax(z)] == p.max()
    return (f"bounds/sum/order/equal-bitwise ok; worst sum err "
            f"{worst_sum:.3f} of gamma bound, worst |p-exact| {worst_abs:.2e}")


def t_monotonicity_own_logit():
    """Exact softmax: p_i strictly increasing in z_i, decreasing in z_j.
    f32: check non-decreasing/non-increasing on a grid (rounding may
    flatten, must not invert in these samples)."""
    base = np.array([0.3, -1.2, 2.0, 0.3, -5.0], f32)
    prev = -1.0
    for t in np.linspace(-30, 30, 4001).astype(f32):
        z = base.copy(); z[0] = t
        p = float(engine_softmax(z)[0])
        assert p >= prev, (t, p, prev)
        prev = p
    prev = 2.0
    for t in np.linspace(-30, 30, 4001).astype(f32):
        z = base.copy(); z[2] = t
        p = float(engine_softmax(z)[0])
        assert p <= prev, (t, p, prev)
        prev = p
    return "own-logit non-decreasing, cross-logit non-increasing (f32 grid)"


def t_translation():
    """Exact invariance; f32 invariance only up to rounding. Large
    shifts destroy it in f32 (z+c rounds), which max-subtraction
    inside the kernel cannot undo."""
    z = np.array([0.1, 1.7, -2.3, 0.9], f32)
    p0 = engine_softmax(z)
    for c, tol in ((1.0, 1e-6), (-7.0, 1e-6), (100.0, 1e-5), (10000.0, 2e-3)):
        p = engine_softmax((z.astype(f64) + c).astype(f32))
        assert np.max(np.abs(p - p0)) < tol, (c, float(np.max(np.abs(p - p0))))
    p_big = engine_softmax((z.astype(f64) + 1e8).astype(f32))
    dev = float(np.max(np.abs(p_big - p0)))
    assert dev > 0.01  # logits themselves collapsed at 1e8 (ulp=8)
    return f"translation invariant within input-ulp scale for |c|<=1e4; at c=1e8 dev {dev:.3f} (input rounding)"


def t_extremes_engine():
    nan, inf = float("nan"), float("inf")
    cases = [
        ([1.0, -inf, 2.0], lambda p: p[1] == 0 and 0 < p[0] < p[2] < 1),
        ([-inf] * 3, lambda p: np.all(np.isnan(p))),
        ([1.0, inf, 2.0], lambda p: np.all(np.isnan(p))),
        ([1.0, nan, 2.0], lambda p: np.all(np.isnan(p))),
        ([-2e6, -2e6 - 1, -2e6 - 2], lambda p: np.all(np.isnan(p))),
        ([-1000050.0, -1000051.0, -1000052.0],
         lambda p: abs(float(p.sum()) - 1) < 1e-6 and p[0] > p[1] > p[2] > 0),
        ([3e38, -3e38, 0.0], lambda p: list(p) == [1.0, 0.0, 0.0]),
        ([3e38, 3e38, 3e38], lambda p: np.allclose(p, 1 / 3, atol=1e-7)),
        ([0.0, -200.0, -200.0], lambda p: list(p) == [1.0, 0.0, 0.0]),
        ([-1000000.0, -1000001.0], lambda p: p[0] > 0.73 and p[1] > 0.26),
    ]
    for z, ok in cases:
        p = engine_softmax(z)
        assert ok(p), (z, p)
    return "engine extremes policy table holds (NaN rows are unguarded, see PROOF.md)"


def t_reference_policy():
    # s45 reference rejects what the engine silently NaNs on.
    for bad in ([-np.inf, -np.inf], [np.nan, 1.0], [np.inf, 1.0]):
        try:
            E.softmax_f32(np.array(bad, f32))
            raise AssertionError(f"expected rejection {bad}")
        except AssertionError as e:
            assert "expected rejection" not in str(e)
    p = E.softmax_f32(np.array([1.0, -np.inf, 2.0], f32))
    assert p[1] == 0 and abs(float(p.sum()) - 1) < 1e-7
    return "s45 reference rejects all--inf/NaN/+inf; masked -inf -> 0"


def t_sampler_temp():
    """Engine sampler softmax: ((z-mx)/temp).exp(), mx = top candidate,
    temp > 0. Tiny temp -> one-hot; huge temp -> uniform; temp<=0 is
    the greedy branch, never reaches here."""
    def sampler_probs(z, temp):
        mx = f32(max(z))
        e = [expf(f32(f32(v - mx) / f32(temp))) for v in z]
        d = f32(0.0)
        for v in e:
            d = f32(d + v)
        return np.array([f32(v / d) for v in e], f32)

    z = [2.0, 1.0, 0.0]
    assert list(sampler_probs(z, 1e-30)) == [1.0, 0.0, 0.0]
    assert np.allclose(sampler_probs(z, 1e30), 1 / 3, atol=1e-7)
    assert np.allclose(sampler_probs(z, float("inf")), 1 / 3, atol=1e-7)
    assert np.all(np.isnan(sampler_probs(z, float("nan"))))
    p = sampler_probs(z, 0.7)
    assert np.all((p >= 0) & (p <= 1)) and abs(float(p.sum()) - 1) < 1e-6
    return "sampler temp extremes: tiny->one-hot, huge/inf->uniform, NaN temp->NaN"


def t_exp_thresholds():
    # expf underflow: last positive / first zero around ln(2^-150).
    lo, hi = -104.5, -103.5
    for _ in range(60):
        mid = (lo + hi) / 2
        if expf(f32(mid)) > 0:
            hi = mid
        else:
            lo = mid
    assert abs(hi - math.log(2 ** -150)) < 0.01, hi
    assert expf(f32(88.0)) < np.finfo(f32).max
    assert np.isinf(expf(f32(89.0)))
    return f"expf first positive x~{hi:.4f} (ln 2^-150={math.log(2**-150):.4f}); overflow >~88.72"


if __name__ == "__main__":
    for t in (t_bounds_sum_order, t_monotonicity_own_logit, t_translation,
              t_extremes_engine, t_reference_policy, t_sampler_temp,
              t_exp_thresholds):
        print("ok:", t())
    print("ALL OK")
