#!/usr/bin/env python3
"""s281: known-vector harness for the q8k-quantize extraction.

External oracle for the future proved crate (README "Harness" +
PROOF-GOALS goal 6): deterministic vectors, AllQ8/BsumsOf checked
exactly, checksum printed and pinned below. This is NOT a proof and
does not compile the crate; it pins the concrete behaviour the
proved `check_correctness` must reproduce, so extraction cannot
drift silently. Faithful f32 mirror of engine-v17 quantize_block /
nearest_int; source needles asserted so the mirror cannot drift
from the engine. Pure stdlib (struct f32 rounding), no numpy.

Run: python3 -I crates/q8k-quantize/harness.py
Oracle: <q8k_quantize binary> | python3 -I crates/q8k-quantize/harness.py --check
(s445: exact d-bits/qs/bsums diff of src/main.rt output vs this mirror;
still tested, not proved -- see S445.md.)
"""
import hashlib
import math
import os
import struct
import sys

MAGIC = 12582912.0


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def nearest_int(p):
    val = f32(f32(p) + MAGIC)
    bits = struct.unpack("<I", struct.pack("<f", val))[0]
    return (bits & 0x007FFFFF) - 0x00400000


def quantize_block(x):
    """Mirror engine-v17: returns (d, qs[256], bsums[16])."""
    assert len(x) == 256
    x = [f32(v) for v in x]
    mx = amax = 0.0
    for v in x:
        ax = -v if v < 0 else v
        if ax > amax:  # first attainer wins ties
            amax, mx = ax, v
    if amax == 0:
        return 0.0, [0] * 256, [0] * 16
    iscale = f32(f32(-127.0) / mx)
    qs = []
    for v in x:
        q = nearest_int(f32(iscale * v))
        qs.append(127 if q > 127 else q)  # min(127, .) only, no lower clamp
    d = f32(1.0 / iscale)
    bsums = [sum(qs[16 * b:16 * b + 16]) for b in range(16)]
    return d, qs, bsums


def in_h(x):
    amax = max(abs(f32(v)) for v in x)
    return all(math.isfinite(f32(v)) for v in x) and (
        amax == 0 or amax >= 2.0 ** -121)


def checksum(d, qs, bsums):
    h = hashlib.sha256()
    h.update(struct.pack("<f", d))
    h.update(struct.pack("<256b", *qs))
    h.update(struct.pack("<16h", *bsums))
    return h.hexdigest()[:16]


def block(fill, overrides):
    x = [fill] * 256
    for i, v in overrides.items():
        x[i] = v
    return x


# Known vectors (PROOF-GOALS goal 6): zero, amax ties both signs,
# 2^-121 boundary, FLT_MAX, all-+127 bsum 2032 attained, plus a
# deterministic ramp. Expected checksums pinned from first run;
# any change is a numerics change and reopens s174 + memcmp gates.
VECTORS = {
    "zero": block(0.0, {}),
    "tie_pos_neg": block(0.0, {0: 1.0, 1: -1.0, 2: 0.5, 3: -0.5}),
    "tie_neg_first": block(0.0, {0: -2.0, 1: 2.0, 2: 1.0}),
    "boundary_2-121": block(0.0, {0: 2.0 ** -121, 1: -(2.0 ** -122)}),
    "flt_max": block(0.0, {0: 3.4028235e38, 1: -1.0, 2: 1.0}),
    "bsum_2032": block(-1.0, {i: 1.0 for i in range(16, 256)}),
    "ramp": [f32((i - 128) / 64.0) for i in range(256)],
}
EXPECTED = {  # pinned s281, cross-checked vs s174 numpy oracle 7/7
    "zero": "3453f578e4f10a1c",
    "tie_pos_neg": "07aa904e355cdefc",
    "tie_neg_first": "f86fc472ec261a5a",
    "boundary_2-121": "dcde41a7ab3b20ff",
    "flt_max": "879ee3b5a869354f",
    "bsum_2032": "9d74cb5ab4e9af7a",
    "ramp": "e8bdd83facd12d89",
}


def source_guard():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "..", "..", "engine-v17", "engine.rt")
    src = open(path).read()
    # s445: the extracted crate body must carry the same needles,
    # so extraction cannot drift from the engine silently.
    crate = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "src", "main.rt")).read()
    for needle in ("let val = fval + 12582912.0f32;",
                   "((val.to_bits() & 0x007f_ffff) as i32) - 0x0040_0000",
                   "if ax > amax {",
                   "let iscale = -127.0f32 / max;",
                   "out.qs[j] = if v > 127 { 127 } else { v as i8 };",
                   "out.bsums[b] = sum as i16;"):
        assert needle in src, needle
        assert needle in crate, needle


def check_stdin():
    """s445 oracle mode: diff src/main.rt `vector ...` lines exactly."""
    seen = {}
    for line in sys.stdin:
        parts = line.split()
        if not parts or parts[0] != "vector":
            continue
        name = parts[1]
        fields = dict(p.split("=", 1) for p in parts[2:])
        seen[name] = (int(fields["d_bits"]),
                      [int(v) for v in fields["qs"].split(",")],
                      [int(v) for v in fields["bsums"].split(",")])
    assert set(seen) == set(VECTORS), (sorted(seen), sorted(VECTORS))
    for name, x in VECTORS.items():
        d, qs, bsums = quantize_block(x)
        want = (struct.unpack("<I", struct.pack("<f", d))[0], qs, bsums)
        assert seen[name] == want, name
        assert checksum(d, qs, bsums) == EXPECTED[name], name
    print(f"PASS {len(VECTORS)} vectors exact vs src/main.rt (tested, not proved)")
    return 0


def main():
    if "--check" in sys.argv[1:]:
        source_guard()
        return check_stdin()
    source_guard()
    # nearest_int asymmetry the contract rests on (s238 L3.3).
    assert nearest_int(127.5) == 128 and nearest_int(-127.5) == -128
    for name, x in VECTORS.items():
        assert in_h(x), name
        d, qs, bsums = quantize_block(x)
        assert len(qs) == 256 and all(-127 <= q <= 127 for q in qs), name
        assert len(bsums) == 16 and all(
            bsums[b] == sum(qs[16 * b:16 * b + 16]) for b in range(16)), name
        assert all(abs(s) <= 2032 for s in bsums), name
        if any(x):
            first = max(range(256), key=lambda i: (abs(f32(x[i])), -i))
            assert qs[first] == -127, (name, first, qs[first])
        got = checksum(d, qs, bsums)
        if name in EXPECTED:
            assert got == EXPECTED[name], (name, got, EXPECTED[name])
        print(f"{name}: d={d!r} checksum={got}")
    assert quantize_block(VECTORS["bsum_2032"])[2][1] == 2032
    print(f"PASS {len(VECTORS)} vectors AllQ8+BsumsOf exact")
    return 0


if __name__ == "__main__":
    sys.exit(main())
