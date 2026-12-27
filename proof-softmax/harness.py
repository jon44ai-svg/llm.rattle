#!/usr/bin/env python3
"""s318: fast CI harness for proof-softmax (s176). TESTED, not proved.

Stdlib-only reduced subset of test_softmax_props.py (which needs
numpy and stays the full local run): f32 via struct, libm expf via
ctypes (independent exp, as s176), engine-v17 softmax replica
(sentinel mx=-1e6, sequential denom), plus source needles so the
engine softmax cannot silently drift from the replicated semantics.
"""
import ctypes
import math
import os
import random
import struct
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEEDLES = {
    "engine-v17/engine.rt": [
        "let mut mx = -1000000.0f32;",
        "probs[s] = (scores[s] - mx).exp();",
    ],
}
_libm = ctypes.CDLL("libm.so.6")
_libm.expf.restype = ctypes.c_float
_libm.expf.argtypes = [ctypes.c_float]


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def expf(x):
    return _libm.expf(ctypes.c_float(f32(x)))


def engine_softmax(z):
    z = [f32(v) for v in z]
    mx = -1000000.0
    for v in z:
        if v > mx:
            mx = v
    e = [expf(f32(v - mx)) for v in z]
    denom = f32(0.0)
    for v in e:
        denom = f32(denom + v)
    return [f32(v / denom) if denom else f32(float("nan")) for v in e]


def main():
    for rel, needles in NEEDLES.items():
        src = open(os.path.join(ROOT, rel)).read()
        for n in needles:
            assert n in src, f"needle missing in {rel}: {n}"
    rng = random.Random(176)
    cases = 0
    # bounds / sum / order / equal-bitwise (reduced s176 grid)
    for n in (1, 2, 3, 17, 128, 512):
        for sc in (0.01, 1.0, 30.0, 1e3):
            for _ in range(10):
                z = [f32(rng.gauss(0, sc)) for _ in range(n)]
                if n >= 3:
                    z[2] = z[0]
                p = engine_softmax(z)
                assert all(0 <= v <= 1 for v in p), (n, sc)
                u = 2.0 ** -24
                bound = (n - 1) * u / (1 - (n - 1) * u)
                bound = bound / (1 - bound) + u
                assert abs(sum(p) - 1) <= bound, (n, sc, sum(p))
                if n >= 3:
                    assert p[2] == p[0]
                order = sorted(range(n), key=lambda i: z[i])
                assert all(p[order[i]] <= p[order[i + 1]]
                           for i in range(n - 1))
                cases += 1
    # monotonicity in own / cross logit (reduced grid)
    base = [0.3, -1.2, 2.0, 0.3, -5.0]
    for idx, sign in ((0, 1), (2, -1)):
        prev = -1.0 if sign > 0 else 2.0
        for i in range(401):
            z = list(base)
            z[idx] = f32(-30 + 60 * i / 400)
            p = engine_softmax(z)[0]
            assert (p >= prev) if sign > 0 else (p <= prev), (idx, i)
            prev = p
            cases += 1
    # translation invariance within input-ulp scale
    z = [0.1, 1.7, -2.3, 0.9]
    p0 = engine_softmax(z)
    for c, tol in ((1.0, 1e-6), (-7.0, 1e-6), (100.0, 1e-5)):
        p = engine_softmax([f32(v + c) for v in z])
        assert max(abs(a - b) for a, b in zip(p, p0)) < tol, c
        cases += 1
    # extremes policy table (engine silently NaNs; s176 PROOF.md)
    nan, inf = float("nan"), float("inf")
    checks = [
        ([1.0, -inf, 2.0], lambda p: p[1] == 0 and 0 < p[0] < p[2] < 1),
        ([-inf] * 3, lambda p: all(math.isnan(v) for v in p)),
        ([1.0, inf, 2.0], lambda p: all(math.isnan(v) for v in p)),
        ([1.0, nan, 2.0], lambda p: all(math.isnan(v) for v in p)),
        ([-2e6, -2e6 - 1, -2e6 - 2],
         lambda p: all(math.isnan(v) for v in p)),
        ([3e38, -3e38, 0.0], lambda p: p == [1.0, 0.0, 0.0]),
        ([0.0, -200.0, -200.0], lambda p: p == [1.0, 0.0, 0.0]),
    ]
    for zc, ok in checks:
        assert ok(engine_softmax(zc)), zc
        cases += 1
    # expf thresholds
    assert expf(-103.9) > 0 and expf(-104.0) == 0  # ln(2^-150)=-103.97
    assert math.isfinite(expf(88.0)) and math.isinf(expf(89.0))
    cases += 2
    print(f"proof-softmax harness: {cases} cases PASS "
          f"(tested, not proved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
