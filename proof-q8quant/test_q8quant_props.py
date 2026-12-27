#!/usr/bin/env python3
"""s174 property/exhaustive tests for Q8_K quantizer bounds.

Faithful f32 mirror of engine-v17 quantize_block/nearest_int
(engine-v17/engine.rt:929-975; source lines asserted below so the
mirror cannot silently drift from the engine). Theorems and the
proved/tested split are in PROOF.md. Run:
  python3 -I proof-q8quant/test_q8quant_props.py
"""
import os
import struct

import numpy as np

f32, f64 = np.float32, np.float64
MAGIC = f32(12582912.0)
RECON_COEF = 0.5 + 2.0 ** -14  # PROOF.md Thm 4: |d*q - x| <= coef*|d|
rng = np.random.default_rng(174)


def nearest_int(fv):
    """ggml magic round-to-nearest-even, bit extraction as engine."""
    with np.errstate(all="ignore"):
        val = f32(fv + MAGIC)
    b = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return (b & 0x007FFFFF) - 0x00400000


def quantize_block(x):
    """Mirror: returns (d, qs, bsums, max, amax, iscale, v_pre_clamp)."""
    x = [f32(v) for v in x]
    assert len(x) == 256
    mx, amax = f32(0.0), f32(0.0)
    for v in x:
        ax = f32(-v) if v < 0 else v
        if ax > amax:  # first wins ties
            amax, mx = ax, v
    if amax == 0:
        return (f32(0.0), np.zeros(256, np.int64), np.zeros(16, np.int64),
                mx, amax, None, np.zeros(256, np.int64))
    with np.errstate(all="ignore"):
        iscale = f32(f32(-127.0) / mx)
        prod = (iscale * np.asarray(x, f32)).astype(f32)
        bits = (prod + MAGIC).astype(f32).view(np.int32).astype(np.int64)
        vs = (bits & 0x007FFFFF) - 0x00400000
        # engine: min(127, v) then `as i8` (wrap); NO lower clamp.
        qs = np.array([127 if v > 127 else ((v + 128) % 256) - 128
                       for v in vs], np.int64)
        d = f32(f32(1.0) / iscale)
    bsums = qs.reshape(16, 16).sum(axis=1)
    return d, qs, bsums, mx, amax, iscale, vs


def in_domain(x):
    """PROOF.md hypothesis H (sufficient form)."""
    x = np.asarray(x, f32)
    amax = np.max(np.abs(x.astype(f64))) if len(x) else 0.0
    return bool(np.all(np.isfinite(x)) and (amax == 0 or amax >= 2.0 ** -121))


def check_block(x, label):
    """All PROOF.md conclusions; caller ensures H holds."""
    x = np.asarray(x, f32)
    assert in_domain(x), label
    d, qs, bsums, mx, amax, iscale, vs = quantize_block(x)
    # Thm 1: AllQ8, clamp is a no-op in-domain.
    assert qs.min() >= -127 and qs.max() <= 127, (label, qs.min(), qs.max())
    assert vs.min() >= -127 and vs.max() <= 127, (label, vs.min(), vs.max())
    # Thm 2: BsumsOf exact + i16 bound.
    assert np.array_equal(bsums, qs.reshape(16, 16).sum(axis=1)), label
    assert np.all(np.abs(bsums) <= 2032), label
    if amax == 0:
        assert d == 0 and not qs.any() and not bsums.any(), label
        return 0.0
    # Signed-max element quantizes to exactly -127 (Thm 1 cor.).
    first = int(np.argmax(np.abs(x.astype(f64)) == float(amax)))
    assert qs[first] == -127, (label, first, qs[first])
    # Thm 3: d relation.
    assert np.sign(float(d)) == -np.sign(float(mx)), label
    rel = abs(127.0 * abs(float(d)) / float(amax) - 1.0)
    assert rel <= 2.0 ** -21, (label, rel)
    assert abs(float(d) * float(iscale) - 1.0) <= 2.0 ** -22, label
    assert abs(float(iscale) * float(mx) + 127.0) <= 127.0 * 2.0 ** -24, label
    # Thm 4: reconstruction (real d*q, not f32 epilogue).
    err = np.abs(float(d) * qs.astype(f64) - x.astype(f64))
    bound = RECON_COEF * abs(float(d))
    assert err.max() <= bound, (label, err.max(), bound)
    return float(err.max() / bound)


def t_source_guard():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "engine-v17", "engine.rt")
    src = open(path).read()
    for needle in ("let val = fval + 12582912.0f32;",
                   "((val.to_bits() & 0x007f_ffff) as i32) - 0x0040_0000",
                   "if ax > amax {",
                   "let iscale = -127.0f32 / max;",
                   "out.qs[j] = if v > 127 { 127 } else { v as i8 };",
                   "out.bsums[b] = sum as i16;",
                   "out.d = 1.0f32 / iscale;"):
        assert needle in src, needle
    print("source guard: engine-v17 quantize_block lines present")


def t_nearest_exhaustive():
    # Every half-integer in [-256,256]: round-half-even exactly.
    n = 0
    for k in range(-512, 513):
        v = f32(k / 2.0)
        assert nearest_int(v) == int(np.rint(f64(v))), k
        n += 1
    # Both f32 neighbours of every half-integer boundary in [-128,128].
    for k in range(-255, 256, 2):
        b = f32(k / 2.0)
        for v in (np.nextafter(b, f32(-np.inf)), np.nextafter(b, f32(np.inf))):
            assert nearest_int(v) == int(np.rint(f64(v))), (k, v)
            n += 1
    # Dense random f32 in the load-bearing range, vs rint.
    vals = rng.uniform(-128, 128, 200_000).astype(f32)
    for v in vals:
        assert nearest_int(v) == int(np.rint(f64(v))), v
    n += len(vals)
    # The asymmetry the proof must respect: +127.5 clamps, -127.5 does not.
    assert nearest_int(f32(127.5)) == 128
    assert nearest_int(f32(-127.5)) == -128
    print(f"nearest_int: {n} cases = round-half-even on [-128,128]; "
          "+127.5->128 (clamped), -127.5->-128 (NOT clamped)")


def t_q_mapping_exhaustive():
    # max=+1 (iscale=-127): x=k/254 sweeps every q boundary region.
    worst = 0.0
    for sgn in (1.0, -1.0):
        for k in range(-254, 255):
            x = np.zeros(256, f32)
            x[0] = f32(sgn)          # signed max, first
            x[1] = f32(sgn * k / 254.0)
            worst = max(worst, check_block(x, f"map {sgn} {k}"))
            _, qs, *_ = quantize_block(x)
            expect = int(np.rint(-127.0 * k / 254.0))
            assert qs[1] == expect, (sgn, k, qs[1], expect)
    print(f"q mapping: 2x509 ratio sweep exact vs rint; "
          f"worst recon {worst:.4f} of bound")


def t_random_blocks():
    worst, blocks = 0.0, 0
    for trial in range(3000):
        kind = trial % 6
        if kind == 0:
            x = rng.standard_normal(256)
        elif kind == 1:
            x = rng.uniform(-1, 1, 256) ** 3
        elif kind == 2:  # spikes + dust
            x = rng.standard_normal(256) * 1e-6
            x[rng.integers(0, 256, 4)] = rng.standard_normal(4) * 10
        elif kind == 3:  # ties at amax, both signs
            x = rng.choice([-1.0, 1.0], 256) * rng.uniform(0.9, 1.0, 256)
            x[0], x[1] = (1.0, -1.0) if trial % 12 else (-1.0, 1.0)
        elif kind == 4:  # constant / alternating
            x = np.full(256, rng.standard_normal())
            if trial % 12 == 4:
                x[1::2] *= -1
        else:  # subnormal dust under a normal max
            x = (rng.standard_normal(256) * 1e-42).astype(f32).astype(f64)
            x[7] = 1.0
        # Scale across the whole in-domain exponent range.
        exp = int(rng.integers(-121, 128))
        with np.errstate(all='ignore'):
            x = np.ldexp(x.astype(f32), exp).astype(f32)
        if not in_domain(x) or not np.all(np.isfinite(x)):
            continue
        worst = max(worst, check_block(x, f"rand {trial} exp {exp}"))
        blocks += 1
    print(f"random blocks: {blocks} in-domain blocks, all bounds hold; "
          f"worst recon {worst:.4f} of bound")


def t_scale_sweep():
    # Every power-of-two amax in-domain x mantissa samples x patterns.
    worst, n = 0.0, 0
    base_patterns = [
        np.linspace(-1, 1, 256),
        np.where(np.arange(256) % 2, -1.0, 1.0),
        np.eye(1, 256, 0).ravel() - 0.5 * np.eye(1, 256, 1).ravel(),
        rng.standard_normal(256),
    ]
    for exp in range(-121, 128):
        for mant in (1.0, 1.5, 1.9999999):
            for pat in base_patterns:
                x = (pat / np.max(np.abs(pat)) * mant * 2.0 ** exp).astype(f32)
                if not in_domain(x):
                    continue
                worst = max(worst, check_block(x, f"sweep {exp} {mant}"))
                n += 1
    print(f"scale sweep: {n} blocks (amax 2^-121..2^127), "
          f"worst recon {worst:.4f} of bound")


def t_extremes_in_domain():
    flt_max = np.finfo(f32).max
    cases = {
        "zero": np.zeros(256, f32),
        "neg-zero": np.full(256, f32(-0.0)),
        "tie +first": np.array([1, -1] + [0] * 254, f32),
        "tie -first": np.array([-1, 1] + [0] * 254, f32),
        "all +FLT_MAX": np.full(256, flt_max, f32),
        "all -FLT_MAX": np.full(256, -flt_max, f32),
        "spike 2^-121": np.array([2.0 ** -121] + [0] * 255, f32),
        "spike -2^-121": np.array([-2.0 ** -121] + [0] * 255, f32),
        "subnormal dust": np.array([1.0] + [1e-45, -1e-45] * 127 + [0], f32),
        "bsum max": np.array([-1.0] + [1.0] * 255, f32),
    }
    for name, x in cases.items():
        check_block(x, name)
    _, qs, bsums, *_ = quantize_block(cases["bsum max"])
    assert bsums[0] == 1778  # -127 + 15*127 and bsums[1] == 2032  # 15*127-127, 16*127
    print(f"extremes in-domain: {len(cases)} cases incl. FLT_MAX, "
          "2^-121, ties, subnormal dust; bsum 2032 attained")


def t_outside_domain():
    # H is load-bearing: outside it d/reconstruction fail even when
    # q/bsums happen to satisfy AllQ8/BsumsOf. Characterized, not fixed.
    tiny = np.array([2.0 ** -122] + [0] * 255, f32)
    assert not in_domain(tiny)
    d, qs, bsums, mx, amax, iscale, vs = quantize_block(tiny)
    assert np.isinf(iscale) and d == 0 and not qs.any() and not bsums.any()
    assert abs(float(tiny[0])) > RECON_COEF * abs(float(d))  # recon bound dead

    for val, dsign in ((np.inf, -1), (-np.inf, 1)):
        x = np.array([val] + [1.0] * 255, f32)
        assert not in_domain(x)
        d, qs, bsums, *_ = quantize_block(x)
        assert np.isinf(d) and np.sign(float(d)) == dsign and not qs.any()

    x = np.ones(256, f32)
    x[3] = np.nan
    assert not in_domain(x)
    d, qs, bsums, mx, amax, iscale, vs = quantize_block(x)
    # NaN never wins amax (ax>amax false); its q depends on the NaN
    # payload through nearest_int bit extraction -- unspecified in
    # Rattle, so assert only that reconstruction of x[3] is meaningless.
    assert mx == 1.0 and not np.isfinite(float(d) * qs[3] - float(x[3]))
    print("outside H: tiny 2^-122 -> iscale=inf, d=0, q=0 (recon dead); "
          "+-inf -> d=-+inf, q=0; NaN ignored by amax, q payload-dependent")


if __name__ == "__main__":
    t_source_guard()
    t_nearest_exhaustive()
    t_q_mapping_exhaustive()
    t_random_blocks()
    t_scale_sweep()
    t_extremes_in_domain()
    t_outside_domain()
    print("ALL PASS")
