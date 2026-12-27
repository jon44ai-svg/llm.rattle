#!/usr/bin/env python3
"""s173: repacked-kernel equivalence to block S/M — exhaustive components
+ property tests. TESTED, not proved (see README.md for the gap list).

Reference side: the arithmetic spec formulas from
crates/q4k-block/specs/Lib.antt (scale_of/min_of/nibble_at/q4k_S/q4k_M)
and crates/q6k-block/specs/Lib.antt (scale_of/u6_at/q6k_S/q6k_M),
transcribed term for term.
Engine side: scalar lane emulation of engine-v17/engine.rt
convert_q4_nib64 + q4_sm_nib64 (r64-nib) and convert_q6(r=32) +
q6_t_r32 (r32-i8), same index arithmetic, same k-split i16
accumulators (overflow asserted, not wrapped), same meta_lane
permutation. SIMD lane semantics themselves are NOT tested here —
each lane is emulated as the scalar it is supposed to compute.
"""
import random
import sys

# ---------- spec side (arithmetic formulas, .antt transcription) ----------

def q4_scale_of(block, j):
    return ((1 - (j // 4) % 2) * (block[4 + j] % 64)
            + (j // 4) % 2 * (block[8 + j] % 16
                              + 16 * (block[4 + (j - 4)] // 64))) % 64

def q4_min_of(block, j):
    return ((1 - (j // 4) % 2) * (block[8 + j] % 64)
            + (j // 4) % 2 * (block[8 + j] // 16
                              + 16 * (block[4 + j] // 64))) % 64

def q4_nibble_at(block, i):
    return block[16 + 32 * (i // 64) + i % 32] // (1 + 15 * ((i // 32) % 2)) % 16

def q4k_SM(block, q):
    S = sum(q4_scale_of(block, j) * sum(q4_nibble_at(block, 32 * j + k) * q[32 * j + k]
                                        for k in range(32)) for j in range(8))
    M = sum(q4_min_of(block, j) * sum(q[32 * j:32 * j + 32]) for j in range(8))
    return S, M

def q6_scale_of(block, j):
    c = block[192 + j] % 256
    return c % 128 - 128 * (c // 128)

def q6_u6_at(block, i):
    quad = (i % 128) // 32
    return (block[64 * (i // 128) + 32 * (quad % 2) + i % 32]
            // (1 + 15 * (quad // 2)) % 16
            + 16 * (block[128 + 32 * (i // 128) + i % 32]
                    // ((1 + 3 * (quad % 2)) * (1 + 15 * (quad // 2))) % 4)) % 64

def q6k_SMT(block, q):
    S = sum(q6_scale_of(block, j) * sum(q6_u6_at(block, 16 * j + k) * q[16 * j + k]
                                        for k in range(16)) for j in range(16))
    M = sum(q6_scale_of(block, j) * sum(q[16 * j:16 * j + 16]) for j in range(16))
    return S, M, S - 32 * M

# ---------- engine side (branch/shift forms, engine-v17 transcription) ----

def eng_scale_min(packed, j):
    if j < 4:
        return packed[j] & 63, packed[j + 4] & 63
    return ((packed[j + 4] & 0x0f) | ((packed[j - 4] >> 6) << 4),
            (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4))

def i16(x):
    assert -32768 <= x <= 32767, f"i16 overflow: {x}"
    return x

def convert_q4_nib64(data, rows, blocks):
    groups = rows // 64
    u = bytearray(groups * blocks * 256 * 32)
    scales = bytearray(groups * blocks * 8 * 64)
    mins = bytearray(groups * blocks * 8 * 64)
    for row in range(rows):
        rg, pair, parity = row // 64, (row % 64) // 2, row % 2
        meta_lane = parity * 32 + pair
        for b in range(blocks):
            blk = data[(row * blocks + b) * 144:(row * blocks + b + 1) * 144]
            u_base = (rg * blocks + b) * 256 * 32 + pair
            for j in range(8):
                scale, mn = eng_scale_min(blk[4:16], j)
                scales[((rg * blocks + b) * 8 + j) * 64 + meta_lane] = scale
                mins[((rg * blocks + b) * 8 + j) * 64 + meta_lane] = mn
                qs_base, high = 16 + 32 * (j // 2), j % 2 == 1
                for k in range(32):
                    byte = blk[qs_base + k]
                    uu = byte >> 4 if high else byte & 0x0f
                    idx = u_base + (j * 32 + k) * 32
                    if parity == 0:
                        u[idx] = uu
                    else:
                        u[idx] |= uu << 4
    return u, scales, mins

def q4_sm_nib64_lane(u, scales, mins, blocks, rg, b, p, parity, q, bsums):
    """One SIMD lane p of s_e/m_e (parity 0) or s_o/m_o (parity 1)."""
    u_base = (rg * blocks + b) * 256 * 32
    meta_base = (rg * blocks + b) * 8 * 64
    s = m = 0
    for j in range(8):
        acc_a = acc_b = 0
        for k in range(16):
            v = u[u_base + (j * 32 + k) * 32 + p]
            acc_a = i16(acc_a + (v >> 4 if parity else v & 0x0f) * q[j * 32 + k])
        for k in range(16, 32):
            v = u[u_base + (j * 32 + k) * 32 + p]
            acc_b = i16(acc_b + (v >> 4 if parity else v & 0x0f) * q[j * 32 + k])
        moff = meta_base + j * 64 + parity * 32 + p
        s += (acc_a + acc_b) * scales[moff]
        m += mins[moff] * (bsums[2 * j] + bsums[2 * j + 1])
    return s, m

def convert_q6_r32(data, rows, blocks):
    r, groups = 32, rows // 32
    c = [0] * (groups * blocks * 256 * r)
    scales = [0] * (groups * blocks * 16 * r)
    for row in range(rows):
        rg, lane = row // r, row % r
        for b in range(blocks):
            blk = data[(row * blocks + b) * 210:(row * blocks + b + 1) * 210]
            for j in range(16):
                scales[((rg * blocks + b) * 16 + j) * r + lane] = \
                    blk[192 + j] - 256 if blk[192 + j] >= 128 else blk[192 + j]
            c_base = (rg * blocks + b) * 256 * r + lane
            for half in range(2):
                for quad in range(4):
                    ql_off, low_shift, qh_shift = [
                        (64 * half, 0, 0), (64 * half + 32, 0, 2),
                        (64 * half, 4, 4), (64 * half + 32, 4, 6)][quad]
                    for k in range(32):
                        low = (blk[ql_off + k] >> low_shift) & 0x0f
                        high = (blk[128 + 32 * half + k] >> qh_shift) & 3
                        pos = 128 * half + 32 * quad + k
                        c[c_base + pos * r] = (low | (high << 4)) - 32
    return c, scales

def q6_t_r32_lane(c, scales, blocks, rg, b, lane, q):
    c_base = (rg * blocks + b) * 256 * 32
    meta_base = (rg * blocks + b) * 16 * 32
    t = 0
    for j in range(16):
        acc_a = acc_b = 0
        for k in range(0, 16, 2):
            acc_a = i16(acc_a + c[c_base + (j * 16 + k) * 32 + lane] * q[j * 16 + k])
            acc_b = i16(acc_b + c[c_base + (j * 16 + k + 1) * 32 + lane]
                        * q[j * 16 + k + 1])
        t += (acc_a + acc_b) * scales[meta_base + j * 32 + lane]
    return t

# ---------- exhaustive components ----------

def exhaustive():
    n = 0
    # scale/min: each output depends on 2 packed bytes -> all 65536 pairs, all j
    for j in range(8):
        for a in range(256):
            for bb in range(256):
                packed = bytearray(12)
                # place (a, bb) on the two bytes each formula reads; the
                # third byte (other output's input) is swept separately
                # by symmetry of the loop over j/outputs below.
                if j < 4:
                    packed[j], packed[j + 4] = a, bb
                else:
                    packed[j + 4], packed[j - 4] = a, bb
                    packed[j] = bb  # min's second byte shares bb sweep
                blk = bytes(4) + bytes(packed) + bytes(128)
                s_eng, m_eng = eng_scale_min(packed, j)
                assert s_eng == q4_scale_of(blk, j), (j, a, bb)
                if j < 4:
                    assert m_eng == q4_min_of(blk, j), (j, a, bb)
                n += 1
    # min j>=4 depends on packed[j+4], packed[j]: sweep that pair directly
    for j in range(4, 8):
        for a in range(256):
            for bb in range(256):
                packed = bytearray(12)
                packed[j + 4], packed[j] = a, bb
                blk = bytes(4) + bytes(packed) + bytes(128)
                assert eng_scale_min(packed, j)[1] == q4_min_of(blk, j), (j, a, bb)
                n += 1
    # nibble extract: every byte, every position class (i mod 64 pattern)
    for byte in range(256):
        blk = bytearray(144)
        for off in range(16, 144):
            blk[off] = byte
        for i in range(256):
            eng = (byte >> 4) if (i // 32) % 2 else (byte & 0x0f)
            assert eng == q4_nibble_at(bytes(blk), i), (byte, i)
            n += 1
    # nibble pairing: all (even, odd) pairs, OR-in + mask/shift extract
    for e in range(16):
        for o in range(16):
            v = e | (o << 4)
            assert v & 0x0f == e and v >> 4 == o
            n += 1
    # Q6 unpack: every (ql byte, qh byte) pair, every quadrant, both halves
    for half in range(2):
        for quad in range(4):
            ql_off, low_shift, qh_shift = [
                (64 * half, 0, 0), (64 * half + 32, 0, 2),
                (64 * half, 4, 4), (64 * half + 32, 4, 6)][quad]
            i = 128 * half + 32 * quad  # k=0 representative; k only offsets
            for ql in range(256):
                for qh in range(256):
                    blk = bytearray(210)
                    blk[ql_off], blk[128 + 32 * half] = ql, qh
                    eng = ((ql >> low_shift) & 0x0f) | (((qh >> qh_shift) & 3) << 4)
                    assert eng == q6_u6_at(bytes(blk), i), (half, quad, ql, qh)
                    n += 1
    # Q6 i8 scale cast + centering: all bytes / all u
    for byte in range(256):
        blk = bytearray(210)
        blk[192] = byte
        eng = byte - 256 if byte >= 128 else byte
        assert eng == q6_scale_of(bytes(blk), 0)
        n += 1
    for uu in range(64):
        assert -32 <= uu - 32 <= 31
        n += 1
    # i16 accumulator bounds, worst case attained (not just bounded):
    assert 16 * 15 * 127 == 30480 < 32767          # Q4 acc_a / acc_b
    assert 8 * 32 * 127 == 32512 < 32767           # Q6 acc_a / acc_b
    assert 8 * 32 * 128 == 32768 > 32767           # q=-128 breaks Q6: AllQ8 load-bearing
    return n

# ---------- property: full converter + kernel vs spec S/M/T ----------

def corner_blocks(size, rng):
    yield bytes(size)
    yield bytes([0xFF]) * size
    yield bytes([0xAA]) * size
    yield bytes([0x55]) * size
    yield bytes(i % 256 for i in range(size))
    yield bytes(rng.randrange(256) for _ in range(size))

def q_sets(rng):
    yield [127] * 256
    yield [-127] * 256
    yield [0] * 256
    yield [127 if i % 2 else -127 for i in range(256)]
    yield [rng.randint(-127, 127) for _ in range(256)]

def property_q4(rng, tensors=24):
    rows, blocks, checked = 128, 2, 0
    for t in range(tensors):
        if t < 6:
            blk = list(corner_blocks(144, rng))[t]
            data = blk * (rows * blocks)
        else:
            data = bytes(rng.randrange(256) for _ in range(rows * blocks * 144))
        u, scales, mins = convert_q4_nib64(data, rows, blocks)
        # pointwise converter check (lemma L1): every stored byte vs spec
        for row in range(rows):
            rg, pair, parity = row // 64, (row % 64) // 2, row % 2
            for b in range(blocks):
                blk = data[(row * blocks + b) * 144:(row * blocks + b + 1) * 144]
                for i in range(256):
                    v = u[(rg * blocks + b) * 256 * 32 + i * 32 + pair]
                    got = v >> 4 if parity else v & 0x0f
                    assert got == q4_nibble_at(blk, i), (row, b, i)
                for j in range(8):
                    moff = ((rg * blocks + b) * 8 + j) * 64 + parity * 32 + pair
                    assert scales[moff] == q4_scale_of(blk, j)
                    assert mins[moff] == q4_min_of(blk, j)
        for q in q_sets(rng):
            bsums = [sum(q[16 * j:16 * j + 16]) for j in range(16)]
            for row in range(rows):
                rg, pair, parity = row // 64, (row % 64) // 2, row % 2
                for b in range(blocks):
                    blk = data[(row * blocks + b) * 144:(row * blocks + b + 1) * 144]
                    got = q4_sm_nib64_lane(u, scales, mins, blocks, rg, b,
                                           pair, parity, q, bsums)
                    assert got == q4k_SM(blk, q), (t, row, b)
                    checked += 1
    return checked

def property_q6(rng, tensors=24):
    rows, blocks, checked = 64, 2, 0
    for t in range(tensors):
        if t < 6:
            blk = list(corner_blocks(210, rng))[t]
            data = blk * (rows * blocks)
        else:
            data = bytes(rng.randrange(256) for _ in range(rows * blocks * 210))
        c, scales = convert_q6_r32(data, rows, blocks)
        for row in range(rows):
            rg, lane = row // 32, row % 32
            for b in range(blocks):
                blk = data[(row * blocks + b) * 210:(row * blocks + b + 1) * 210]
                for i in range(256):
                    got = c[(rg * blocks + b) * 256 * 32 + i * 32 + lane]
                    assert got == q6_u6_at(blk, i) - 32, (row, b, i)
                for j in range(16):
                    moff = ((rg * blocks + b) * 16 + j) * 32 + lane
                    assert scales[moff] == q6_scale_of(blk, j)
        for q in q_sets(rng):
            for row in range(rows):
                rg, lane = row // 32, row % 32
                for b in range(blocks):
                    blk = data[(row * blocks + b) * 210:(row * blocks + b + 1) * 210]
                    got = q6_t_r32_lane(c, scales, blocks, rg, b, lane, q)
                    assert got == q6k_SMT(blk, q)[2], (t, row, b)
                    checked += 1
    return checked

def main():
    rng = random.Random(173)
    n_ex = exhaustive()
    print(f"exhaustive components: {n_ex} cases PASS")
    n4 = property_q4(rng)
    print(f"Q4 r64-nib S/M == q4k_S/q4k_M: {n4} (row,block,q) cases PASS "
          f"(+ pointwise converter check on every stored byte)")
    n6 = property_q6(rng)
    print(f"Q6 r32-i8 T == q6k_S - 32*q6k_M: {n6} (row,block,q) cases PASS "
          f"(+ pointwise converter check on every stored element)")
    print("ALL PASS (tested, not proved — see README.md)")

if __name__ == "__main__":
    sys.exit(main())
