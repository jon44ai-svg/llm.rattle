#!/usr/bin/env python3
"""Q6_K exact integer reference, Python port of q6k_ref.rt (s31).

Line-for-line port of `kernels/q6k/q6k_ref.rt` so that the Rattle file's
printed values can be checked against an executable oracle without a
Rattle toolchain, and so that the unpack / T identities can be checked
against llama.cpp's own Q6_K dequantizer (gguf-py `gguf.quants`), see
`test_q6k_ref.py`.

Integer-only, i32 semantics asserted explicitly (Python ints do not
overflow, so every accumulator is range-checked against i32 the way the
Rattle `i32` would trap).
"""
from __future__ import annotations

U64 = (1 << 64) - 1
I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1
BLOCK_BYTES = 210
QK_K = 256


def _i32(x: int) -> int:
    assert I32_MIN <= x <= I32_MAX, f"i32 overflow: {x}"
    return x


def _i8(b: int) -> int:
    return b - 256 if b >= 128 else b


class Lcg:
    """`next_u64` from q6k_ref.rt / q4k-asm (PCG-style LCG + xorshift)."""

    def __init__(self, seed: int):
        self.seed = seed & U64

    def next(self) -> int:
        self.seed = (self.seed * 6364136223846793005 + 1442695040888963407) & U64
        return self.seed ^ (self.seed >> 33)


def maddubs_dot_u6(u, q) -> int:
    assert len(u) == len(q)
    acc = 0
    for a, b in zip(u, q):
        acc = _i32(acc + a * b)
    return acc


def sum_q(q) -> int:
    acc = 0
    for b in q:
        acc = _i32(acc + b)
    return acc


def centered_dot(u, q) -> int:
    return _i32(maddubs_dot_u6(u, q) - _i32(32 * sum_q(q)))


def centered_dot_direct(u, q) -> int:
    assert len(u) == len(q)
    acc = 0
    for a, b in zip(u, q):
        acc = _i32(acc + (a - 32) * b)
    return acc


def q6_at(block: bytes, i: int) -> int:
    half, within = divmod(i, 128)
    lane = within % 32
    quadrant = within // 32
    ql = block[64 * half + lane] if quadrant % 2 == 0 else block[64 * half + 32 + lane]
    low = ql & 0x0F if quadrant < 2 else ql >> 4
    high = (block[128 + 32 * half + lane] >> (2 * quadrant)) & 3
    return low | (high << 4)


def unpack_block(block: bytes) -> list[int]:
    assert len(block) == BLOCK_BYTES
    return [q6_at(block, i) for i in range(QK_K)]


def block_t_direct(block: bytes, q) -> int:
    assert len(block) == BLOCK_BYTES and len(q) == QK_K
    t = 0
    for j in range(16):
        scale = _i8(block[192 + j])
        dot = 0
        for lane in range(16):
            i = 16 * j + lane
            dot = _i32(dot + (q6_at(block, i) - 32) * q[i])
        t = _i32(t + scale * dot)
    return t


def block_t_via_u6(block: bytes, q) -> int:
    assert len(q) == QK_K
    u = unpack_block(block)
    t = 0
    for j in range(16):
        scale = _i8(block[192 + j])
        d_j = maddubs_dot_u6(u[16 * j:16 * j + 16], q[16 * j:16 * j + 16])
        bsum = sum_q(q[16 * j:16 * j + 16])
        t = _i32(t + scale * _i32(d_j - 32 * bsum))
    return t


def make_data_u6(elements: int, rng: Lcg):
    u, q = [], []
    for _ in range(elements):
        u.append(rng.next() % 64)
        q.append((rng.next() % 255) - 127)
    return u, q


def random_block(rng: Lcg) -> bytes:
    return bytes(rng.next() % 256 for _ in range(BLOCK_BYTES))


def check_correctness(log=print) -> dict:
    """Mirror of q6k_ref.rt `check_correctness`; returns printed values."""
    out = {}
    assert maddubs_dot_u6([63] * 32, [-127] * 32) == -256032
    assert centered_dot([63] * 32, [-127] * 32) == 32 * 31 * -127
    assert centered_dot([32] * 64, [127] * 64) == 0
    assert maddubs_dot_u6([32] * 64, [127] * 64) == 64 * 32 * 127
    assert maddubs_dot_u6([], []) == 0

    hi = bytearray([0xFF] * BLOCK_BYTES)
    lo = bytearray(BLOCK_BYTES)
    for j in range(16):
        hi[192 + j] = 1
        lo[192 + j] = 1
    q127 = [127] * QK_K
    assert block_t_direct(bytes(hi), q127) == 1007872
    assert block_t_via_u6(bytes(hi), q127) == 1007872
    assert block_t_direct(bytes(lo), q127) == -1040384
    assert block_t_via_u6(bytes(lo), q127) == -1040384

    rng = Lcg(0x1234_5678_9ABC_DEF0)
    for elements in (32, 64, 1024, 8224, 262144):
        u, q = make_data_u6(elements, rng)
        assert all(x <= 63 for x in u) and all(x >= -127 for x in q)
        dot = maddubs_dot_u6(u, q)
        assert centered_dot(u, q) == centered_dot_direct(u, q)
        out[elements] = dot
        log(f"check elements={elements} dot={dot}")

    for _ in range(257):
        block = random_block(rng)
        _, q = make_data_u6(QK_K, rng)
        assert all(x <= 63 for x in unpack_block(block))
        assert block_t_direct(block, q) == block_t_via_u6(block, q)
    log("check blocks=257 t_identity ok")
    log("correctness ok")
    return out


if __name__ == "__main__":
    check_correctness()
