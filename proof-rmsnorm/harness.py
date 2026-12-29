#!/usr/bin/env python3
"""s330 harness, s705 update: fast CI harness for RMSNorm properties.
TESTED, not machine-proved (paper proof: PROOF.md). Stdlib-only
replica of shipped engine-v20-residue rmsnorm_into / head_norm_fast /
rmsnorm_quant_fused / qk_norm_rope_kv ss order (sequential f32 ss,
guard_finite(ss), inv = 1/sqrt(ss/n + eps), y = x*w*inv) + source
needles pinning all five shipped norm sites and their ss guards, the
CONTRACTS.md error bound vs f64 exact, and unguarded-replica extremes
(shipped engine fails loud via guard instead; PROOF.md section 4).
"""
import math
import os
import random
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEEDLES = {
    "engine-v20-residue/engine.rt": [
        "let inv = 1.0 / (ss / (n as f32) + eps).sqrt();",
        "y[i] = x[i] * w[i] * inv;",
        "let inv = 1.0 / (ss / (d as f32) + eps).sqrt();",
        "v[j * d + i] = v[j * d + i] * w[i] * inv;",
        # s705 / obligation 3: every norm site guards ss finite
        # before inv (5 sites: rmsnorm_into, head_norm_fast,
        # qk_norm_rope_kv q+k, rmsnorm_quant_fused).
        'guard_finite(ss, "rmsnorm_into ss");',
        'guard_finite(ss, "head_norm_fast ss");',
        'guard_finite(ss, "qk_norm_rope_kv ss");',
        'guard_finite(ss, "rmsnorm_quant_fused ss");',
    ],
}
# qk_norm_rope_kv appears twice (q and k loops); count, not just presence.
NEEDLE_COUNTS = {"engine-v20-residue/engine.rt":
                 {'guard_finite(ss, "qk_norm_rope_kv ss");': 2,
                  "ss / (": 5, "guard_finite(ss": 5}}


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def rmsnorm(x, w, eps):
    x = [f32(v) for v in x]
    w = [f32(v) for v in w]
    ss = f32(0.0)
    for v in x:
        ss = f32(ss + f32(v * v))
    inv = f32(1.0 / f32(math.sqrt(f32(f32(ss / len(x)) + f32(eps)))))
    return [f32(f32(x[i] * w[i]) * inv) for i in range(len(x))], ss, inv


def main():
    for rel, needles in NEEDLES.items():
        src = open(os.path.join(ROOT, rel)).read()
        for n in needles:
            assert n in src, f"needle missing in {rel}: {n}"
    for rel, counts in NEEDLE_COUNTS.items():
        src = open(os.path.join(ROOT, rel)).read()
        for n, want in counts.items():
            assert src.count(n) == want, (rel, n, src.count(n), want)
    rng = random.Random(175)
    cases = 0
    # finite grid: bound |y_i| <= sqrt(n)|w_i| (eps>0, rounding slack),
    # sign, zero, w=0, scale invariance approx (eps negligible)
    for n in (1, 2, 17, 128, 1024):
        for sc in (1e-3, 1.0, 30.0, 1e6):
            for _ in range(20):
                x = [rng.gauss(0, sc) for _ in range(n)]
                w = [rng.gauss(1, 0.5) for _ in range(n)]
                y, ss, inv = rmsnorm(x, w, 1e-6)
                assert math.isfinite(ss) and inv > 0
                for i in range(n):
                    assert abs(y[i]) <= math.sqrt(n) * abs(w[i]) * 1.001 + 1e-30
                    if x[i] and w[i]:
                        assert (y[i] > 0) == ((x[i] > 0) == (w[i] > 0))
                y2, _, _ = rmsnorm([8.0 * v for v in x], w, 1e-6)
                if ss / n > 1e-2:  # eps negligible vs mean square
                    for a, b in zip(y, y2):
                        assert abs(a - b) <= 1e-4 * (1 + abs(a)), (n, sc)
                cases += 1
    y, ss, inv = rmsnorm([0.0] * 128, [1.0] * 128, 1e-6)
    assert all(v == 0.0 for v in y) and ss == 0.0
    assert abs(inv - 1000.0) < 0.01  # 1/sqrt(eps)
    y, _, _ = rmsnorm([3.0, -4.0], [0.0, 0.0], 1e-6)
    assert all(v == 0.0 for v in y)
    cases += 2
    # s705: CONTRACTS.md bound |y-y*| <= (gamma_n/2+6u)|y*| vs f64
    # exact, under PROOF.md requires (normal intermediates, ss finite)
    u = 2.0 ** -24
    worst = 0.0
    for n in (1, 2, 17, 128, 1024, 2048):
        gamma = n * u / (1 - n * u)
        bound = gamma / 2 + 6 * u
        for sc in (1e-3, 1.0, 30.0, 1e3):
            for _ in range(20):
                x = [rng.gauss(0, sc) for _ in range(n)]
                w = [rng.gauss(1, 0.5) for _ in range(n)]
                y, ss, inv = rmsnorm(x, w, 1e-6)
                assert math.isfinite(ss)
                mean = sum(f32(v) ** 2 for v in x) / n
                for i in range(n):
                    ystar = f32(x[i]) * f32(w[i]) / math.sqrt(mean + 1e-6)
                    if ystar:
                        rel = abs(y[i] - ystar) / abs(ystar)
                        worst = max(worst, rel / bound)
                        assert rel <= bound, (n, sc, rel, bound)
                cases += 1
    # draft-contract gap (PROOF.md 3.3): x*w association overflows
    # though y* is finite; added requires excludes it, ensures kept.
    y, ss, inv = rmsnorm([2.0], [2e38], 1e-6)
    assert math.isinf(y[0]) and math.isfinite(2.0 * 2e38 / math.sqrt(4.0))
    cases += 1
    # extremes (s175 s4): ss overflow silently zeroes norm; NaN/inf
    # poison all; denormals safe (ss underflows to 0, inv=1/sqrt(eps),
    # y ~ x*w/sqrt(eps) tiny, finite)
    y, ss, inv = rmsnorm([1e19] * 1024, [1.0] * 1024, 1e-6)
    assert math.isinf(ss) and inv == 0.0 and all(v == 0.0 for v in y), (ss, inv)
    y, ss, inv = rmsnorm([1e18] * 1024, [1.0] * 1024, 1e-6)
    assert math.isinf(ss) and all(v == 0.0 for v in y)  # RMS 1e18 > ~5.7e17
    y, ss, inv = rmsnorm([float("nan")] + [1.0] * 127, [1.0] * 128, 1e-6)
    assert math.isnan(ss) and all(math.isnan(v) for v in y)
    y, ss, inv = rmsnorm([float("inf")] + [1.0] * 127, [1.0] * 128, 1e-6)
    assert math.isinf(ss) and math.isnan(y[0]) and all(v == 0.0 for v in y[1:])
    y, ss, inv = rmsnorm([1e-42] * 128, [1.0] * 128, 1e-6)
    assert ss == 0.0 and all(math.isfinite(v) for v in y)
    cases += 5
    print(f"proof-rmsnorm harness PASS cases={cases} "
          f"worst_bound_fraction={worst:.4f} (tested, not machine-proved)")


if __name__ == "__main__":
    main()
