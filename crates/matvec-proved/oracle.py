#!/usr/bin/env python3
"""Independent oracle for matvec-proved (Q4_K row, Stage C).

S/M per block via ggml's mask/shift forms (get_scale_min_k4, low-then-
high nibbles) -- deliberately not the branchless arithmetic the specs
use, so agreement cross-checks the unpack. Generation mirrors the
harness LCG (make_block_q stream: 144 block bytes, then 256 q values,
per block). The epilogue reference implements DESIGN.md's trusted f32
spec op by op with round-to-nearest-even after every operation.

Usage: oracle.py --selftest | oracle.py --check < stdout.txt
"""
import struct
import sys

MASK64 = (1 << 64) - 1


def next_u64(state):
    state = (state * 6364136223846793005 + 1442695040888963407) & MASK64
    return state, state ^ (state >> 33)


def make_block_q(state):
    block = []
    for _ in range(144):
        state, v = next_u64(state)
        block.append(v % 256)
    q = []
    for _ in range(256):
        state, v = next_u64(state)
        q.append(v % 255 - 127)
    return state, block, q


def scale_min(block, j):
    scales = block[4:16]
    if j < 4:
        return scales[j] & 63, scales[j + 4] & 63
    d = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4)
    m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
    return d, m


def nibble(block, i):
    byte = block[16 + 32 * (i // 64) + i % 32]
    return (byte & 0xF) if (i // 32) % 2 == 0 else (byte >> 4)


def block_sm(block, q):
    s = m = 0
    for j in range(8):
        scale, mn = scale_min(block, j)
        d_j = sum(nibble(block, 32 * j + lane) * q[32 * j + lane]
                  for lane in range(32))
        b_j = sum(q[32 * j:32 * j + 32])
        s += scale * d_j
        m += mn * b_j
    return s, m


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def epilogue(sm, d, dmin, d8):
    """DESIGN.md trusted epilogue: sequential f32, RN after each op,
    no FMA, no reassociation. sm = [(S, M), ...]."""
    acc = f32(0.0)
    for (s, m), db, dmb, d8b in zip(sm, d, dmin, d8):
        term = f32(f32(d8b) * f32(f32(f32(db) * f32(s))
                                   - f32(f32(dmb) * f32(m))))
        acc = f32(acc + term)
    return acc


EXTREMES_SM = [(30723840, 2048256), (-30723840, -2048256), (0, 2048256)]
EPI_D = [0.5, 0.25, 0.125]
EPI_DMIN = [0.0625, 0.03125, 0.015625]
EPI_D8 = [2.0, 1.0, 0.5]
ROW_N = 37


def row_pairs():
    state = 0x123456789ABCDEF0
    pairs = []
    for _ in range(ROW_N):
        state, block, q = make_block_q(state)
        pairs.append(block_sm(block, q))
    return pairs


def expected_lines():
    lines = []
    for b, (s, m) in enumerate(EXTREMES_SM):
        lines.append(f"extreme b={b} s={s} m={m}")
    epi = epilogue(EXTREMES_SM, EPI_D, EPI_DMIN, EPI_D8)
    bits = struct.unpack("<I", struct.pack("<f", epi))[0]
    lines.append(f"epilogue_bits={bits}")
    pairs = row_pairs()
    for b, (s, m) in enumerate(pairs[:8]):
        lines.append(f"row b={b} s={s} m={m}")
    checksum = sum(s + 3 * m for s, m in pairs)
    lines.append(f"row_checksum={checksum}")
    lines.append(f"check row blocks={ROW_N} bounds ok")
    return lines


def selftest():
    # Extremes attain the tight bounds; scale/min packing vector.
    assert block_sm([0xFF] * 144, [127] * 256) == EXTREMES_SM[0]
    assert block_sm([0xFF] * 144, [-127] * 256) == EXTREMES_SM[1]
    lo = [0] * 144
    for k in range(4, 16):
        lo[k] = 0xFF
    assert block_sm(lo, [127] * 256) == EXTREMES_SM[2]
    seq = [0] * 144
    for k in range(12):
        seq[4 + k] = k
    assert [scale_min(seq, j) for j in range(8)] == [
        (0, 4), (1, 5), (2, 6), (3, 7), (8, 0), (9, 0), (10, 0), (11, 0)]
    # S as f32 is not always exact (2^24 < |S| <= 30723840 < 2^25 for
    # large |S|; the bound itself happens to be exact, 480075 * 2^6):
    # the epilogue spec must say so, and this pins the rounding.
    assert f32(30723840) == 30723840
    assert f32(30723839) != 30723839
    assert f32(2048256) == 2048256  # M bound < 2^21, always exact
    print("oracle selftest ok")
    for line in expected_lines():
        print(line)


def check():
    got = sys.stdin.read().splitlines()
    missing = [ln for ln in expected_lines() if ln not in got]
    if missing:
        print("MISSING:", *missing, sep="\n")
        return 1
    if "correctness ok" not in got:
        print("MISSING: correctness ok")
        return 1
    print(f"oracle check ok ({len(expected_lines())} lines)")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--check" in sys.argv:
        sys.exit(check())
    else:
        print(__doc__)
