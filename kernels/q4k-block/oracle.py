#!/usr/bin/env python3
"""Independent Python oracle for Q4_K block integer dot (S, M).

Derived from ggml vec_dot_q4_K_q8_K_generic (llama.cpp ggml/src/ggml-cpu/quants.c):
  aux8 = nibbles low-then-high per 32-byte group; scales/mins 6-bit unpack;
  sumi = sum_j bsums[j] * mins[j//2];  aux32 += scale_j * u * q;
  result = d_q8 * (f16(d) * S - f16(dmin) * M),  S = sum aux32, M = sumi.
This oracle computes exact integers S, M only (float epilogue outside kernel).

Usage:
  python3 oracle.py              # self-tests + print deterministic vectors
  python3 oracle.py --check FILE # compare `block i s=.. m=..` lines in FILE
                                 # (stdout of q4k_block_ref.rt) vs oracle
"""
import sys

MASK64 = (1 << 64) - 1


def scale_min(packed, j):
    """packed: 12 scale bytes; j: subblock 0..7 -> (scale, min) each 0..63.
    ggml get_scale_min_k4."""
    assert len(packed) == 12 and 0 <= j < 8
    if j < 4:
        return packed[j] & 63, packed[j + 4] & 63
    scale = (packed[j + 4] & 0x0F) | ((packed[j - 4] >> 6) << 4)
    mn = (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4)
    return scale, mn


def u_at(block, i):
    """Unpacked nibble u[i] in 0..15, i in 0..255. qs at offset 16:
    group g=i//64, byte qs[32*g + i%32], low nibble if i%64<32 else high."""
    assert len(block) == 144 and 0 <= i < 256
    byte = block[16 + 32 * (i // 64) + (i % 32)]
    return (byte & 0x0F) if i % 64 < 32 else (byte >> 4)


def bsums_of(q):
    assert len(q) == 256
    return [sum(q[16 * j:16 * j + 16]) for j in range(16)]


def block_sm_direct(block, q):
    """Per-element: S=sum_j scale_j*sum_lane u*q ; M=sum_j min_j*sum_lane q."""
    assert len(block) == 144 and len(q) == 256
    assert all(-127 <= x <= 127 for x in q)
    s = m = 0
    for j in range(8):
        scale, mn = scale_min(block[4:16], j)
        dot = sum(u_at(block, 32 * j + lane) * q[32 * j + lane] for lane in range(32))
        s += scale * dot
        m += mn * sum(q[32 * j:32 * j + 32])
    return s, m


def block_sm_via_maddubs(block, q, bsums):
    """Stage-B shape: D_j = maddubs_dot(unpack_subblock_j, q_j) len 32;
    M from 16-wide bsums: B_j = bsums[2j] + bsums[2j+1]."""
    assert len(bsums) == 16
    s = m = 0
    for j in range(8):
        scale, mn = scale_min(block[4:16], j)
        u = [u_at(block, 32 * j + lane) for lane in range(32)]
        assert all(x <= 15 for x in u)  # AllU4 precondition of maddubs_dot
        d_j = sum(u[lane] * q[32 * j + lane] for lane in range(32))
        s += scale * d_j
        m += mn * (bsums[2 * j] + bsums[2 * j + 1])
    return s, m


class Lcg:
    """Same generator as q4k_block_ref.rt / q6k_ref.rt next_u64."""
    def __init__(self, seed):
        self.seed = seed & MASK64

    def next_u64(self):
        self.seed = (self.seed * 6364136223846793005 + 1442695040888963407) & MASK64
        return self.seed ^ (self.seed >> 33)


def deterministic_blocks(count=257):
    """Mirror q4k_block_ref.rt check loop exactly: per block, 144 bytes
    (%256) then 256 q values (%255-127), one shared LCG stream."""
    rng = Lcg(0x123456789ABCDEF0)
    out = []
    for _ in range(count):
        block = bytes(rng.next_u64() % 256 for _ in range(144))
        q = [rng.next_u64() % 255 - 127 for _ in range(256)]
        out.append((block, q))
    return out


def self_test():
    # Packing: all-0xFF scales -> every scale/min = 63.
    assert [scale_min(bytes([0xFF] * 12), j) for j in range(8)] == [(63, 63)] * 8
    assert [scale_min(bytes(12), j) for j in range(8)] == [(0, 0)] * 8
    # Distinct packing vector (also embedded in q4k_block_ref.rt).
    packed = bytes(range(12))
    got = [scale_min(packed, j) for j in range(8)]
    print("packed 0..11 scale/min:", got)

    # Nibble order: qs[0]=0x21 -> u[0]=1 (low), u[32]=2 (high), u[64]=qs[32] low.
    block = bytearray(144)
    block[16] = 0x21
    block[16 + 32] = 0x43
    assert (u_at(block, 0), u_at(block, 32), u_at(block, 64), u_at(block, 96)) == (1, 2, 3, 4)

    # Extremes: u=15, scale=min=63, q=+127 -> S,M at exact maxima.
    hi = bytes([0xFF] * 144)
    assert block_sm_direct(hi, [127] * 256) == (30723840, 2048256)   # 8*63*32*15*127, 8*63*32*127
    assert block_sm_direct(hi, [-127] * 256) == (-30723840, -2048256)
    lo = bytearray(144)
    for k in range(4, 16):
        lo[k] = 0xFF  # scale=min=63, u=0
    assert block_sm_direct(bytes(lo), [127] * 256) == (0, 2048256)

    # Random: direct == via-maddubs/bsums identity; bounds hold.
    checksum = 0
    for i, (block, q) in enumerate(deterministic_blocks()):
        direct = block_sm_direct(block, q)
        via = block_sm_via_maddubs(block, q, bsums_of(q))
        assert direct == via, (i, direct, via)
        assert abs(direct[0]) <= 30723840 and abs(direct[1]) <= 2048256
        checksum += direct[0] + 3 * direct[1]
        if i < 8:
            print(f"block {i} s={direct[0]} m={direct[1]}")
    print(f"checksum={checksum}")
    print("oracle self-test ok (257 blocks, direct == via-maddubs)")


def check_output(path):
    expected = {}
    for i, (block, q) in enumerate(deterministic_blocks()):
        if i < 8:
            expected[i] = block_sm_direct(block, q)
    seen = {}
    checksum = None
    with open(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4 and parts[0] == "block":
                seen[int(parts[1])] = (int(parts[2][2:]), int(parts[3][2:]))
            elif line.startswith("checksum="):
                checksum = int(line.strip().split("=", 1)[1])
    assert seen == expected, f"block lines mismatch:\n got {seen}\n exp {expected}"
    exp_checksum = sum(s + 3 * m for s, m in
                       (block_sm_direct(b, q) for b, q in deterministic_blocks()))
    assert checksum == exp_checksum, (checksum, exp_checksum)
    print(f"oracle check ok: 8 block lines + checksum={checksum} match q4k_block_ref.rt output")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        check_output(sys.argv[2])
    else:
        self_test()
