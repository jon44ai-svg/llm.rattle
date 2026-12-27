#!/usr/bin/env python3
"""s306: fast CI harness for proof-repack (s173). TESTED, not proved.

Runs a reduced deterministic subset of equiv_test.py (exhaustive
components + 2 property tensors per format, seed 173) and asserts
source needles so engine-v17 repack entry points cannot silently
drift from the emulated lane semantics. Full run stays
`python3 proof-repack/equiv_test.py` (~40 s [VM t1]).
"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import equiv_test as eq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEEDLES = {
    "engine-v17/engine.rt": [
        "fn convert_q4_nib64(data: &[u8], rows: usize, cols: usize) -> RepQ4Nib64",
        "fn q4_sm_nib64(rep: &RepQ4Nib64, rg: usize, b: usize, act: &Q8K)",
        "fn convert_q6(data: &[u8], rows: usize, cols: usize, r: usize) -> RepQ6",
        "fn q6_t_r32(rep: &RepQ6, rg: usize, b: usize, act: &Q8K) -> Simd<i32, 32>",
    ],
}


def main():
    for rel, needles in NEEDLES.items():
        src = open(os.path.join(ROOT, rel)).read()
        for n in needles:
            assert n in src, f"needle missing in {rel}: {n}"
    rng = random.Random(173)
    n_ex = eq.exhaustive()
    n4 = eq.property_q4(rng, tensors=2)
    n6 = eq.property_q6(rng, tensors=2)
    print(f"proof-repack harness: exhaustive {n_ex}, Q4 {n4}, Q6 {n6} cases PASS "
          f"(tested, not proved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
