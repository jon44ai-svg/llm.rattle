#!/usr/bin/env python3
"""s853 oracle for crates/q8-dot-proved: exact Q8_0 block dot
known vectors + tight-bound check. --check reads binary stdout."""
import sys

def dot(qs, act):
    return sum(q * a for q, a in zip(qs, act))

VECTORS = {
    "zero": ([0] * 32, [0] * 32),
    "bound_pos": ([-128] * 32, [-128] * 32),
    "bound_neg": ([-128] * 32, [127] * 32),
    "ramp": ([i - 16 for i in range(32)], [16 - i for i in range(32)]),
}
BOUND = 32 * 128 * 128

def main():
    if "--check" in sys.argv:
        seen = {}
        for line in sys.stdin:
            parts = line.split()
            if len(parts) == 2 and parts[0] in VECTORS:
                seen[parts[0]] = int(parts[1])
            if line.strip() == "correctness ok":
                seen["ok"] = True
        bad = [k for k, (q, a) in VECTORS.items() if seen.get(k) != dot(q, a)]
        if bad or not seen.get("ok"):
            print(f"FAIL oracle check: {bad} ok={seen.get('ok')}"); return 1
        print("oracle check PASS: 4 vectors exact")
        return 0
    for k, (q, a) in VECTORS.items():
        print(k, dot(q, a))
    assert dot(*VECTORS["bound_pos"]) == BOUND == 524288
    print("bound tight:", BOUND)
    return 0

if __name__ == "__main__":
    sys.exit(main())
