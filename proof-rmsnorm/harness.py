#!/usr/bin/env python3
"""s330: fast CI harness for RMSNorm properties (s175 findings).
TESTED, not proved. Stdlib-only replica of engine-v17 rmsnorm_into /
head_norm_fast / rmsnorm_quant_fused ss order (sequential f32 ss,
inv = 1/sqrt(ss/n + eps), y = x*w*inv) + source needles so the
engine norm cannot silently drift from the replicated semantics.
s175 full proof is authored in its worktree, not merged/verified;
this harness pins its quoted extremes behaviour, nothing more.
"""
import math
import os
import random
import struct

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEEDLES = {
    "engine-v17/engine.rt": [
        "let inv = 1.0 / (ss / (n as f32) + eps).sqrt();",
        "y[i] = x[i] * w[i] * inv;",
        "let inv = 1.0 / (ss / (d as f32) + eps).sqrt();",
        "v[j * d + i] = v[j * d + i] * w[i] * inv;",
    ],
}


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
    print(f"proof-rmsnorm harness PASS cases={cases} (tested, not proved)")


if __name__ == "__main__":
    main()
