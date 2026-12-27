#!/usr/bin/env python3
"""Independent oracle for the matvec-q6-proved crate (Q6_K row,
Stage C).

Implements ggml block_q6_K unpacking directly with masks/shifts,
the exact integer (S, M, T) per block (T also via the centered
per-element form, cross-checked), the harness's deterministic
generation, and DESIGN.md's trusted f32 epilogue op by op
(round-to-nearest-even after every operation, no FMA). `--check`
reads the crate's stdout on stdin and verifies every printed
line; `--selftest` exhaustively checks the branchless arithmetic
formulas used in specs/Lib.antt / src/main.rt against the
mask/shift form (all positions, all byte values for the bytes a
position reads; all scale bytes), plus the tight T bound's
attainment and the T-as-f32 rounding the epilogue spec states.
"""
import struct
import sys

MASK64 = (1 << 64) - 1


def u6_at(block, i):
    half, within = divmod(i, 128)
    lane, quadrant = within % 32, within // 32
    ql = block[64 * half + (32 if quadrant % 2 else 0) + lane]
    low = (ql & 0xF) if quadrant < 2 else (ql >> 4)
    high = (block[128 + 32 * half + lane] >> (2 * quadrant)) & 3
    return low | (high << 4)


def scale_at(block, j):
    b = block[192 + j]
    return b - 256 if b >= 128 else b


def block_sm(block, q):
    s = m = 0
    for j in range(16):
        d = sum(u6_at(block, 16 * j + lane) * q[16 * j + lane]
                for lane in range(16))
        b = sum(q[16 * j:16 * j + 16])
        s += scale_at(block, j) * d
        m += scale_at(block, j) * b
    return s, m


def block_t_direct(block, q):
    """DESIGN.md T, per element: sum_j scale_j * sum (u-32)*q."""
    return sum(scale_at(block, j)
               * sum((u6_at(block, 16 * j + lane) - 32)
                     * q[16 * j + lane] for lane in range(16))
               for j in range(16))


# Branchless arithmetic forms mirrored in specs/code.
def u6_at_arith(block, i):
    half = i // 128
    quadrant = (i % 128) // 32
    lane = i % 32
    ql = block[64 * half + 32 * (quadrant % 2) + lane]
    qh = block[128 + 32 * half + lane]
    low = ql // (1 + 15 * (quadrant // 2)) % 16
    high = qh // ((1 + 3 * (quadrant % 2))
                  * (1 + 15 * (quadrant // 2))) % 4
    return (low + 16 * high) % 64


def scale_arith(byte):
    c = byte % 256
    return c % 128 - 128 * (c // 128)


def selftest():
    # Scale: all byte values.
    for b in range(256):
        block = bytearray(210)
        block[192] = b
        assert scale_arith(b) == scale_at(block, 0), b
    # Unpack: every position, every value of each byte it reads
    # (the other byte swept over a stride, plus extremes).
    for i in range(256):
        half, within = divmod(i, 128)
        lane, quadrant = within % 32, within // 32
        ql_idx = 64 * half + (32 if quadrant % 2 else 0) + lane
        qh_idx = 128 + 32 * half + lane
        for ql in range(256):
            for qh in list(range(0, 256, 17)) + [255]:
                block = bytearray(210)
                block[ql_idx] = ql
                block[qh_idx] = qh
                assert u6_at_arith(block, i) == u6_at(block, i), (i, ql, qh)
        for qh in range(256):
            block = bytearray(210)
            block[ql_idx] = 0xA5
            block[qh_idx] = qh
            assert u6_at_arith(block, i) == u6_at(block, i), (i, qh)
    # Tight T bound attained both signs (u=0, scale=-128, q=+/-127),
    # and T as f32 rounds for large |T| (bound itself is exact:
    # 133169152 = 65024 * 2^11; 133169151 is not representable).
    for qv, want in [(127, 133169152), (-127, -133169152)]:
        block = bytearray(210)
        for k in range(16):
            block[192 + k] = 128
        s, m = block_sm(block, [qv] * 256)
        assert s - 32 * m == want == block_t_direct(block, [qv] * 256)
    assert f32(133169152) == 133169152
    assert f32(133169151) != 133169151
    print("selftest ok: scale 256 bytes, unpack 256 positions exhaustive, "
          "T bound attained, T f32 rounding pinned")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def epilogue(t_row, d, d8):
    """DESIGN.md trusted epilogue: sequential f32, RN after each op,
    no FMA, no reassociation. out = sum_b d8_b * (d_b * f32(T_b))."""
    acc = f32(0.0)
    for t, db, d8b in zip(t_row, d, d8):
        acc = f32(acc + f32(f32(d8b) * f32(f32(db) * f32(t))))
    return acc


# Extreme row: T at both tight bounds, then known_hi. d[0] is the
# exact f16 value 341/1024, chosen so d[0] * T_0 rounds in f32.
EXTREMES_T = [133169152, -133169152, 1007872]
EPI_D = [0.333251953125, 0.25, 0.125]
EPI_D8 = [2.0, 1.0, 0.5]
ROW_N = 37


class Lcg:
    def __init__(self, seed):
        self.seed = seed

    def next(self):
        self.seed = (self.seed * 6364136223846793005
                     + 1442695040888963407) & MASK64
        return self.seed ^ (self.seed >> 33)


def expected_lines():
    lines = []
    block_scales = bytearray(210)
    block_scales[192:197] = bytes([0, 1, 127, 128, 255])
    for j in range(5):
        lines.append(f"scale_at j={j} scale={scale_at(block_scales, j)}")
    unpack = bytearray(210)
    unpack[0] = 0x21
    unpack[32] = 0x43
    unpack[128] = 0xE4
    unpack[64] = 0x65
    unpack[96] = 0x87
    unpack[160] = 0x1B
    idx = [0, 32, 64, 96, 128, 160, 192, 224]
    lines.append("unpack " + " ".join(
        f"u{i}={u6_at(unpack, i)}" for i in idx))
    q127 = [127] * 256
    for name, fill, scale_byte in [("known_hi", 0xFF, 1),
                                   ("known_lo", 0x00, 1),
                                   ("known_neg", 0xFF, 128)]:
        block = bytearray([fill] * 210)
        for k in range(16):
            block[192 + k] = scale_byte
        s, m = block_sm(block, q127)
        t = s - 32 * m
        assert t == block_t_direct(block, q127)
        lines.append(f"{name} s={s} m={m} t={t}")
    rng = Lcg(0x123456789ABCDEF0)
    checksum = 0
    for b in range(257):
        block = bytes(rng.next() % 256 for _ in range(210))
        q = [rng.next() % 255 - 127 for _ in range(256)]
        s, m = block_sm(block, q)
        t = s - 32 * m
        assert t == block_t_direct(block, q), b
        assert abs(s) <= 262176768 and abs(m) <= 4161536, b
        checksum += t
        if b < 8:
            lines.append(f"block {b} s={s} m={m} t={t}")
    lines.append(f"checksum={checksum}")
    lines.append("check blocks=257 bounds ok")
    # Extreme row (flat construction mirrors the harness loops).
    eblocks = bytearray(630)
    for eb in range(630):
        if eb % 210 >= 192:
            eblocks[eb] = 128 if eb < 420 else 1
        elif eb >= 420:
            eblocks[eb] = 0xFF
    eqs = [-127 if 256 <= i < 512 else 127 for i in range(768)]
    et = []
    for b in range(3):
        s, m = block_sm(eblocks[210 * b:210 * b + 210],
                        eqs[256 * b:256 * b + 256])
        et.append(s - 32 * m)
    assert et == EXTREMES_T, et
    for b, t in enumerate(et):
        lines.append(f"extreme b={b} t={t}")
    epi = epilogue(et, EPI_D, EPI_D8)
    bits = struct.unpack("<I", struct.pack("<f", epi))[0]
    lines.append(f"epilogue_bits={bits}")
    # Generated row, same LCG stream as the 257 blocks.
    rng = Lcg(0x123456789ABCDEF0)
    row_checksum = 0
    for b in range(ROW_N):
        block = bytes(rng.next() % 256 for _ in range(210))
        q = [rng.next() % 255 - 127 for _ in range(256)]
        s, m = block_sm(block, q)
        t = s - 32 * m
        assert t == block_t_direct(block, q), b
        assert abs(t) <= 133169152, b
        row_checksum += t
        if b < 8:
            lines.append(f"row b={b} t={t}")
    lines.append(f"row_checksum={row_checksum}")
    lines.append(f"check row blocks={ROW_N} bounds ok")
    lines.append("correctness ok")
    return lines


def check():
    got = [line.rstrip("\n") for line in sys.stdin if line.strip()]
    want = expected_lines()
    if got != want:
        for i, (g, w) in enumerate(zip(got, want)):
            if g != w:
                print(f"line {i}: got {g!r} want {w!r}")
        print(f"got {len(got)} lines, want {len(want)}")
        return 1
    print(f"oracle check ok: {len(want)} lines, checksum "
          f"{[l for l in want if l.startswith('checksum=')][0]}")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif "--check" in sys.argv:
        sys.exit(check())
    else:
        print("\n".join(expected_lines()))
