# Q6_K kernel slice — design (isolated, 2026-12-26)

Status: design + unproved-checkable reference only. No edits to the
`q4k-asm` crate, no Colab run, no contracts weakened, no axioms/holes.
Companion file: `q6k_ref.rt` (exact integer reference, checked unproved).
Context: `q4k-asm` Stage A `maddubs_dot` (`specs/Lib.antt`,
`specs/Maddubs.antt`, `src/main.rt` in
`~/workspace/openrattle-01736db1/rattle/examples/q4k-asm`), Tier-0 spike
`~/workspace/llm-rattle-tier0/src/main.rt` (`q6_at`/`q6_scalar`, exact on
257 generated Q6_K blocks; ggml Q6_K denominator 13.71–13.85 GB/s).

## 1. Block format (ggml `block_q6_K`, 210 bytes / 256 weights)

| field | offset | size | type |
|---|---:|---:|---|
| `ql` | 0 | 128 | u8, low 4 bits of each weight |
| `qh` | 128 | 64 | u8, high 2 bits of each weight (4 weights/byte) |
| `scales` | 192 | 16 | i8, one per 16-weight subblock |
| `d` | 208 | 2 | f16 super-block scale |

6.5625 bits/weight. Activation side is Q8_K: 256 i8 values `q[i]` in
[-127, 127] (quantizer never emits -128), an f32 scale `d_q8`, and
`bsums[16]` (i16 sum of each 16 consecutive `q`). Float application is
outside the integer kernel, exactly as Tier-0 defined Q6 `T`:

```
vec_dot = d_q8 * f16_to_f32(d) * T        (float, outside kernel)
T       = sum_{j=0..15} scales[j] * C_j   (exact integer, this slice)
C_j     = sum_{lane=0..15} (u[16j+lane] - 32) * q[16j+lane]
u[i]    in 0..=63                          (unpacked 6-bit value)
```

## 2. Unpack (exact; matches Tier-0 `q6_at` and ggml dequant)

Two halves of 128. Within a half: `lane = i % 32`, `quadrant = (i % 128) / 32`
in 0..3, `half = i / 128`. `ql0 = ql[64*half + lane]`,
`ql1 = ql[64*half + 32 + lane]`, `qh_b = qh[32*half + lane]`:

| quadrant | i range in half | low 4 bits | high 2 bits |
|---|---|---|---|
| 0 | 0..31 | `ql0 & 0xF` | `(qh_b >> 0) & 3` |
| 1 | 32..63 | `ql1 & 0xF` | `(qh_b >> 2) & 3` |
| 2 | 64..95 | `ql0 >> 4` | `(qh_b >> 4) & 3` |
| 3 | 96..127 | `ql1 >> 4` | `(qh_b >> 6) & 3` |

`u[i] = low | (high << 4)`, centered weight `w[i] = u[i] - 32` in
[-32, 31]. Subblock `j` (16 weights) uses `scales[j]` directly — the
ggml dequant index arithmetic (`sc[is], sc[is+2], sc[is+4], sc[is+6]`,
`sc += 8` per half) collapses to sequential `j`; Tier-0 `q6_scalar`
already relies on this and matched ggml-shaped generation.

## 3. Kernel decomposition (two stages, mirroring Q4_K Stage A)

### Stage A — unpacked u6 dot (this slice's asm target)

Identical shape to `maddubs_dot`, with the nibble bound 15 replaced by
63 and a shorter length bound (see §4). The AVX2 body is byte-for-byte
the existing `specs/Maddubs.antt` loop: 32 elements/step,
`vpmaddubsw` (u unsigned first source, q signed second), `vpmaddwd`
with 0x0001 words, `vpadd` i32 accumulator, horizontal sum at the end.
No unpack, no scales, no centering in Stage A.

Future contract (to land in a `q6k-asm` crate mirroring `q4k-asm`;
**not** asserted in `q6k_ref.rt`, which has no `specs` crate — see §6):

```antt
-- specs/Lib.antt addition, mirroring AllU4
abbrev pub AllU6 : List ℕ → Type 0
AllU6 u = (i : ℕ) → i < length u → at_u u i ≤ 63
```

```rust
#[total]
asm fn maddubs_dot_u6(u: &[u8], q: &[i8]) -> i32
    requires {
        (length u.now ≡ length q.now)
        × (length u.now % 32 ≡ 0)
        × (length u.now ≤ 262144)
        × specs.AllU6 u.now
        × specs.AllQ8 q.now
    }
    ensures { result ≡ specs.dot u.now q.now }
    for "x86-64-v3" { specs.maddubs_body }   // same body as Q4_K Stage A
```

`specs.dot` and `specs.AllQ8` are reused unchanged. Proof delta vs
`proofs/Maddubs.antt` is confined to the numeric bound lemmas:
`term-bound` (|x*y| ≤ 63*127 instead of 15*127), the dot bound lemma,
and the length constant 1048576 → 262144 in the claim record. The
instruction-semantics / loop-invariant structure should not change;
that is a claim to verify when the crate is created, not assumed here.

### Stage B — full block T (later; reference in `q6k_ref.rt` now)

Per 16-weight subblock, centering is folded out of the maddubs path
using Q8_K `bsums` (same trick family as Q4_K's min term):

```
C_j = D_j - 32 * bsums[j],   D_j = sum_{lane} u[16j+lane] * q[16j+lane]
T   = sum_j scales[j] * D_j  -  32 * sum_j scales[j] * bsums[j]
```

Asm plan per 32-weight quadrant (two subblocks `2k`, `2k+1`):
unpack 32 u6 bytes into a ymm register (vpand/vpsrl/vpor/vpsll on
`ql0`/`ql1`/`qh` loads per the table in §2), `vpmaddubsw` against the
32 q bytes, then `vpmaddwd` with a scale-word vector whose first 8 i16
lanes are `scales[2k]` and last 8 are `scales[2k+1]` — pair lanes never
cross the 16-boundary (boundary pair index 8 is even), so each i32 lane
is `scales[.] * (pair + pair)` exactly. Accumulate i32 lanes over the
8 quadrants of one block, horizontal-sum once per block, subtract the
scalar `32 * sum_j scales[j]*bsums[j]` correction (16 i16 bsums, scalar
or one extra maddwd). Accumulator must reset per block (§4).

Rejected alternative: ggml-style signed aux bytes (`w` in [-32,31])
with sign-flip so maddubs' unsigned operand is `|w|`. It removes the
bsums correction but adds sign ops per quadrant and a second asm body
to prove; unsigned-u6 + bsums reuses the Stage A body/proof and Q8_K
already provides bsums. Revisit only if Stage B profiling shows the
correction matters (it is 16 mults per 256 weights — it will not).

## 4. Saturation and overflow bounds (exact, load-bearing)

All bounds assume `u ≤ 63`, `q ∈ [-127, 127]`, `scales ∈ [-128, 127]`
(full i8 range; no quantizer-range assumption on scales).

| quantity | bound | limit | headroom |
|---|---:|---:|---|
| `vpmaddubsw` pair `u0*q0 + u1*q1` | 2*63*127 = 16002 | i16 ±32767 | 16765, no saturation |
| pair if q = -128 leaked in | 2*63*128 = 16128 | i16 ±32767 | still safe; `AllQ8` kept for bsums/uniformity, not saturation |
| Stage A dot, N ≤ 262144 | 63*127*262144 = 2097414144 | i32 max 2147483647 | 50069503 |
| Stage A i32 lane, per 32-chunk | 4*63*127 = 32004 | — | lanes overflow only after 67100 chunks; total-dot bound binds first |
| subblock `D_j` (16 unsigned) | 63*127*16 = 128016 | i32 | — |
| subblock `C_j` (16 centered) | 32*127*16 = 65024 | i32 | `|u-32| ≤ 32` |
| `scales[j] * C_j` | 128*65024 = 8323072 | i32 | — |
| block `T` (16 subblocks) | 16*8323072 = 133169152 | i32 | 16x headroom; multi-block T accumulation needs i64 or per-block float, as in ggml |
| Stage B maddwd scale lane / quadrant | 2*128*16002 = 4096512 | i32 | — |
| Stage B i32 lane / block (8 quadrants) | 8*4096512 = 32772096 | i32 | reset per block required; ~65 blocks would overflow a lane |

Length-bound choice: Q4_K's 1048576 is **not** reusable —
63*127*1048576 = 8389656576 > i32. 262144 = 2^18 is the largest power
of two with 63*127*N < 2^31 (max N is 268401). Chunking above that
mirrors `run_dot`: i64 accumulator over 262144-element pieces, no
exactness ensures for unbounded length.

## 5. Bench plan (when a proved build exists; not run here)

- Stage A: same harness shape as `q4k-asm` bench (integer-only prints,
  rates computed externally). Streams 2 bytes/element unpacked, so
  GB/s = 2*elements/best_ns — **not** comparable to ggml's packed
  13.71–13.85 GB/s; report Gelem/s and compare against Q4_K Stage A.
- Stage B: packed 210 bytes/256 weights; GB/s = 210*blocks/best_ns,
  directly comparable to the ggml Q6_K denominator and Tier-0 portable
  Simd 3.740 GB/s (27%). Correctness gate before any timing: exact `T`
  vs `q6k_ref.rt` / Tier-0 `q6_scalar` on ≥257 generated blocks plus
  boundary blocks (all-0x00, all-0xFF, scales ± extremes, q = ±127).

## 6. Reference implementation (`q6k_ref.rt`)

Standalone, unproved-checkable in the Tier-0 pattern (no `specs`
crate in this isolated dir, so no `requires`/`ensures` are written —
inventing look-alike contracts that nothing checks would be worse than
none; the exact future contract is §3 above). Integer-only output
(float casts are proof goals the default tactic cannot discharge —
lesson from `q4k-asm` bench). Provides:

- `maddubs_dot_u6(u, q) -> i32` — reference body identical in shape to
  `maddubs_dot`'s; exact for any equal lengths with the §4 bounds
  (runtime-asserted in checks, contract-enforced later).
- `centered_dot` via the `D - 32*sum(q)` identity, cross-checked
  against a direct `(u-32)*q` loop.
- `q6_at` / `unpack_block` (210 bytes → 256 u6 values),
  `block_t_direct` (per-element, scales applied per subblock) and
  `block_t_via_u6` (Stage A dots per 16 + bsums correction) — the two
  must agree exactly, which is the Stage B identity of §3 tested.
- Known vectors: u=63/q=-127 ×32 → -256032; u=32 → centered 0;
  all-0xFF block, scales=1, q=127 → T = 256*31*127 = 1007872;
  all-0x00 block, scales=1, q=127 → T = 256*(-32)*127 = -1040384.
- Randomized: sizes 32/64/1024/8224/262144 for Stage A vs centered
  identity; 257 random blocks direct vs via-u6 (same count as Tier-0).

## 7. Blockers / open items

1. No `q6k-asm` crate yet: creating it (specs/proofs/BUILD mirroring
   `q4k-asm`, bound lemmas updated per §3) is the next step, gated on
   the Q4_K proved build going green first — Q6 proof reuse is only
   real once the Q4 proof exists to reuse.
2. Stage B unpack needs `vpand`/`vpor`/`vpsll` (and scale-word
   broadcast) in `RattleAssembly.Notation`; a grep of the checkout's
   `rattle/library/` + `q4k-asm` found no such exports in use — verify
   the notation surface before designing Stage B asm in detail. Stage A
   needs nothing new.
3. `bsums` availability: Stage B assumes the Q8_K activation layout
   with bsums (ggml `block_q8_K`); if llm.rattle's activation format
   drops bsums, the correction becomes a 16-wide q-sum per subblock
   (still cheap, different contract).
4. f16 `d` decode and float epilogue stay outside the integer kernel;
   no float contract is designed here.
