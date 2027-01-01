#!/usr/bin/env python3
"""s622 oracle: independent Python mirror of quantize_tail.

clamp127(v) = min(127, v) (no lower clamp; requires v >= -127),
bsums = 16-wide sums. --check diffs stdin (the crate binary's
stdout) against the exact expected lines; no args = self-test.
"""
import sys

MASK = (1 << 64) - 1


def tail(v):
    assert len(v) == 256 and all(x >= -127 for x in v)
    qs = [min(127, x) for x in v]
    bsums = [sum(qs[16 * b:16 * b + 16]) for b in range(16)]
    assert all(-127 <= q <= 127 for q in qs)
    assert all(abs(s) <= 2032 for s in bsums)
    return qs, bsums


def vector_line(name, v):
    qs, bsums = tail(v)
    return (f"vector {name} qs=" + ",".join(map(str, qs))
            + " bsums=" + ",".join(map(str, bsums)))


def expected():
    lines = [
        vector_line("clamp_128", [128] * 256),
        vector_line("clamp_huge", [100000] * 256),
        vector_line("neg127", [-127] * 256),
        vector_line("pos127", [127] * 256),
        vector_line("zero", [0] * 256),
        vector_line("ramp", [j - 127 for j in range(256)]),
    ]
    seed = 0x123456789ABCDEF0
    checksum = 0
    for b in range(257):
        v = []
        for _ in range(256):
            seed = (seed * 6364136223846793005
                    + 1442695040888963407) & MASK
            v.append((seed ^ (seed >> 33)) % 400 - 127)
        qs, bsums = tail(v)
        if b < 8:
            lines.append(f"block {b} qs_sum={sum(qs)} "
                         f"bsums_sum={sum(bsums)}")
        checksum += sum(qs) + 3 * sum(bsums)
    lines.append(f"checksum={checksum}")
    lines.append("correctness ok")
    return lines


def main():
    exp = expected()
    if "--check" in sys.argv:
        got = sys.stdin.read().splitlines()
        if got != exp:
            for i, (g, e) in enumerate(zip(got, exp)):
                if g != e:
                    print(f"FAIL line {i}:\n got {g[:160]}\n exp {e[:160]}")
                    return 1
            print(f"FAIL line count got={len(got)} exp={len(exp)}")
            return 1
        print(f"oracle PASS: {len(exp)} lines exact "
              f"(6 vectors + 257 blocks, checksum line pinned)")
        return 0
    print("\n".join(exp[-3:]))
    print("oracle self-test ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
