#!/usr/bin/env python3
"""s238 grid/property tests for the f32 spec lemmas in LEMMAS.md.

Tests the IEEE-754 binary32 model on this VM's hardware f32 (NumPy);
exact-rational (Fraction) oracles for rounding claims. This is
evidence for the lemma statements, not a Rattle machine check, and
exp monotonicity here is libm expf (real Rattle exp grid: s176).
Run: python3 -I proof-f32/test_f32_lemmas.py
"""
import math
import os
import struct
from fractions import Fraction

import numpy as np

f32 = np.float32
rng = np.random.default_rng(238)
MAGIC = f32(12582912.0)


def bits(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def from_bits(b):
    return f32(struct.unpack("<f", struct.pack("<I", b))[0])


def nearest_int(p):
    """Engine-v17 nearest_int mirror (source-guarded below)."""
    with np.errstate(all="ignore"):
        val = f32(p + MAGIC)
    return (bits(val) & 0x007FFFFF) - 0x00400000


def round_half_even(fr):
    """Exact round-half-even of a Fraction to int."""
    fl = fr.numerator // fr.denominator
    rem = fr - fl
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2 == 1):
        fl += 1
    return fl


def exact(x):
    return Fraction(float(x))  # f32 -> f64 -> Fraction is exact


def t_source_guard():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "engine-v17", "engine.rt")
    src = open(path).read()
    for needle in ("let val = fval + 12582912.0f32;",
                   "((val.to_bits() & 0x007f_ffff) as i32) - 0x0040_0000"):
        assert needle in src, needle
    print("source guard: engine-v17 nearest_int lines present")


def t_to_bits_decomposition():
    # L1: field decomposition reconstructs the exact value; every
    # exponent field x sampled mantissas, both signs, plus random bits.
    cases = []
    for e in range(255):  # e=255 is inf/NaN: excluded from value claim
        for m in (0, 1, 2, 0x400000, 0x7FFFFE, 0x7FFFFF):
            for s in (0, 1):
                cases.append((s << 31) | (e << 23) | m)
    cases += [int(b) for b in rng.integers(0, 2**32, 50_000)
              if ((int(b) >> 23) & 0xFF) != 255]
    for b in cases:
        x = from_bits(b)
        s, e, m = b >> 31, (b >> 23) & 0xFF, b & 0x7FFFFF
        if e == 0:
            want = Fraction(m) * Fraction(2) ** -149
        else:
            want = (1 + Fraction(m, 2**23)) * Fraction(2) ** (e - 127)
        if s:
            want = -want
        assert exact(x) == want, (hex(b), x)
        assert bits(x) == b  # to_bits/from_bits roundtrip, non-NaN
    # L1.1 integer window: mantissa extraction, sharp at both ends.
    for y in (2**23, 2**23 + 1, 12582912, 2**24 - 2, 2**24 - 1):
        assert (bits(f32(y)) & 0x7FFFFF) == y - 2**23, y
    assert (bits(f32(2**24)) & 0x7FFFFF) == 0  # wraps above window
    print(f"to_bits decomposition: {len(cases)} cases exact; "
          "L1.1 integer window + wrap at 2^24")


def t_nearest_int():
    # L3.1: exhaustive half-integers + neighbours and dense grid on
    # the load-bearing range; L3.2 sharp domain endpoints.
    n = 0
    for k in range(-256, 257):
        for v in (f32(k / 2), np.nextafter(f32(k / 2), f32(-np.inf)),
                  np.nextafter(f32(k / 2), f32(np.inf))):
            assert nearest_int(v) == round_half_even(exact(v)), v
            n += 1
    grid = (np.arange(-128 * 1024, 128 * 1024 + 1) / 1024).astype(f32)
    for v in grid:
        assert nearest_int(v) == round_half_even(exact(v)), v
    n += len(grid)
    vals = rng.uniform(-128, 128, 100_000).astype(f32)
    for v in vals:
        assert nearest_int(v) == round_half_even(exact(v)), v
    n += len(vals)
    # L3.3 asymmetry.
    assert nearest_int(f32(127.5)) == 128
    assert nearest_int(f32(-127.5)) == -128
    # L3.2 endpoints: inside works, endpoints fail as stated.
    assert nearest_int(f32(-2**22)) == -2**22
    assert nearest_int(f32(2**22 - 1)) == 2**22 - 1
    assert nearest_int(f32(2**22 - 0.5)) == -2**22       # wrap
    assert nearest_int(f32(-2**22 - 0.5)) == 2**22 - 1   # below window
    # L3.4 artefact, documented not claimed: inf extraction.
    assert nearest_int(f32(np.inf)) == -2**22
    assert nearest_int(f32(-np.inf)) == -2**22
    print(f"nearest_int: {n} cases = round-half-even on [-128,128]; "
          "sharp domain endpoints + asymmetry as stated")


def check_op(a, b, op):
    """L4.1/L4.2/L4.3 for one finite pair; returns regime tag."""
    with np.errstate(all="ignore"):
        r = {"mul": lambda: f32(a * b), "div": lambda: f32(a / b),
             "add": lambda: f32(a + b), "sub": lambda: f32(a - b)}[op]()
    exact_r = {"mul": exact(a) * exact(b), "div": exact(a) / exact(b),
               "add": exact(a) + exact(b), "sub": exact(a) - exact(b)}[op]
    if not np.isfinite(r):
        # L4.4: overflow only above the RN threshold.
        assert abs(exact_r) >= (2 - Fraction(1, 2**24)) * Fraction(2)**127
        return "overflow"
    err = abs(exact(r) - exact_r)
    if abs(exact_r) >= Fraction(2)**-126:
        assert err <= abs(exact_r) * Fraction(1, 2**24), (a, b, op)
        regime = "normal"
    else:
        assert err <= Fraction(1, 2**150), (a, b, op)
        regime = "subnormal"
    if r != 0:
        assert (r > 0) == (exact_r > 0), (a, b, op)  # L4.3 sign
    return regime


def t_div_mul_rounding():
    counts = {"normal": 0, "subnormal": 0, "overflow": 0}
    # Exponent-swept pairs so all three regimes actually occur,
    # including the quantizer shapes fl(-127/max), fl(iscale*x).
    for _ in range(30_000):
        ea, eb = rng.integers(-140, 128, 2)
        a = f32(rng.uniform(-2, 2) * 2.0**int(ea))
        b = f32(rng.uniform(-2, 2) * 2.0**int(eb))
        if a == 0 or b == 0 or not (np.isfinite(a) and np.isfinite(b)):
            continue
        for op in ("mul", "div"):
            counts[check_op(a, b, op)] += 1
    for _ in range(20_000):  # add/sub near-cancellation -> subnormal
        a = f32(rng.uniform(-1, 1))
        b = f32(-float(a) + rng.uniform(-1, 1) * 2.0**-130)
        for op in ("add", "sub"):
            counts[check_op(a, b, op)] += 1
    # Quantizer-shaped: H range amax, iscale and product bounds (s174).
    for _ in range(20_000):
        mx = f32(rng.uniform(1, 2) * 2.0**int(rng.integers(-121, 127)))
        if rng.random() < 0.5:
            mx = f32(-mx)
        with np.errstate(all="ignore"):
            iscale = f32(f32(-127.0) / mx)
        assert np.isfinite(iscale) and iscale != 0
        assert (iscale > 0) != (mx > 0)  # sign(iscale) = -sign(max)
        x = f32(rng.uniform(-1, 1) * abs(float(mx)))
        counts[check_op(iscale, x, "mul")] += 1
    assert all(v > 0 for v in counts.values()), counts
    print(f"div/mul/add/sub rounding L4: {counts} "
          "(relative 2^-24 normal, absolute 2^-150 subnormal)")


def t_exp_monotonicity():
    # L5.1 on libm expf (NumPy float32 exp): dense grid, adjacent
    # bit-pattern walk near 0 (where Near32 cannot imply order),
    # range/specials A1. Evidence only -- see LEMMAS.md §5.
    xs = (-120 + np.arange(120 * 4096 + 1) / 4096).astype(f32)
    es = np.exp(xs)
    assert np.all(np.diff(es.astype(np.float64)) >= 0)
    assert es.min() >= 0 and es.max() <= 1
    # Adjacent f32s: 200k consecutive bit patterns up from -1.0, and
    # sampled adjacent subnormal pairs (full subnormal walk is 2^23).
    prev = None
    n_adj = 0
    for i in range(200_000):  # negative floats: bits decrease as x grows
        x = from_bits(bits(f32(-1.0)) - i)
        e = float(np.exp(x))
        if prev is not None:
            assert e >= prev, (x, e, prev)
        prev = e
        n_adj += 1
    for m in rng.integers(1, 2**23, 20_000):
        x0 = from_bits(0x80000000 | int(m))       # -m·2^-149
        x1 = from_bits(0x80000000 | (int(m) - 1))  # next toward 0
        assert float(np.exp(x0)) <= float(np.exp(x1))
        n_adj += 1
    assert float(np.exp(f32(0.0))) == 1.0
    assert float(np.exp(f32(-0.0))) == 1.0
    assert float(np.exp(f32(-np.inf))) == 0.0
    assert math.isnan(float(np.exp(f32(np.nan))))
    # Strict monotonicity is false (collapse near 0): do not claim it.
    assert float(np.exp(f32(-2.0**-30))) == float(np.exp(f32(0.0)))
    print(f"exp monotonicity A2 (libm expf): grid {len(xs)} pts + "
          f"{n_adj} adjacent patterns near 0, 0 violations; "
          "range [0,1], specials ok, strict form false as stated")


if __name__ == "__main__":
    t_source_guard()
    t_to_bits_decomposition()
    t_nearest_int()
    t_div_mul_rounding()
    t_exp_monotonicity()
    print("ALL OK")
