# Q4_K block dot (Stage B) — design (isolated, 2026-12-26)

Status: design + unproved-checkable reference + Python oracle only. No
edits to the `q4k-asm` crate, no Colab run, no contracts weakened, no
axioms/holes. Companion files: `q4k_block_ref.rt` (exact integer
reference), `oracle.py` (independent Python derivation; cross-checks
the reference's stdout). Context: proved Stage A `maddubs_dot`
(round 9, BAZEL_EXIT:0, checksum -284922 both variants; contract in
`~/workspace/openrattle-01736db1/rattle/examples/q4k-asm/src/main.rt`),
Tier-0 spike `src/main.rt` (`q4_scalar`/`q4_simd4`, exact on 257
blocks; ggml Q4_K denominator 11.37–11.50 GB/s), sibling slice
`q6k/DESIGN.md` (same pattern). Math below verified against ggml
source on this VM: `~/workspace/llama.cpp/ggml/src/ggml-cpu/quants.c`
`ggml_vec_dot_q4_K_q8_K_generic` and `block_q4_K` in `ggml-common.h`.

## 1. Block format (ggml `block_q4_K`, 144 bytes / 256 weights)

| field | offset | size | type |
|---|---:|---:|---|
| `d` | 0 | 2 | f16 super-block scale for scales |
| `dmin` | 2 | 2 | f16 super-block scale for mins |
| `scales` | 4 | 12 | u8, 8 scales + 8 mins, 6 bits each |
| `qs` | 16 | 128 | u8, 256 nibbles |

4.5 bits/weight. 8 subblocks of 32 weights; subblock `j` has one
6-bit `scale_j` and one 6-bit `min_j`, both in 0..=63. Activation
side is Q8_K: 256 i8 values `q[i]` in [-127, 127] (quantizer never
emits -128), f32 `d_q8`, and `bsums[16]` (i16 sum of each 16
consecutive `q`).

Nibble order: group `g = j/2` (0..3) owns qs bytes `[32g..32g+32]`
relative to offset 16. Even subblock `2g` takes the **low** nibbles,
odd subblock `2g+1` the **high** nibbles (ggml aux8 fill: 32 low,
then 32 high, per group). Per element `i = 32j + lane`:

```
byte = block[16 + 32*(i/64) + (i%32)]
u[i] = byte & 0x0F   if i%64 < 32
       byte >> 4     otherwise          u[i] in 0..=15
```

Scale/min unpack (ggml `get_scale_min_k4`, `packed = block[4..16]`):

```
j < 4:  scale_j = packed[j]   & 63        min_j = packed[j+4] & 63
j >= 4: scale_j = (packed[j+4] & 0x0F) | ((packed[j-4] >> 6) << 4)
        min_j   = (packed[j+4] >> 4)   | ((packed[j]   >> 6) << 4)
```

i.e. subblocks 0..3 store scale/min in the low 6 bits of
`packed[0..4]`/`packed[4..8]`; subblocks 4..7 split across the
nibbles of `packed[8..12]` plus the top 2 bits left over in
`packed[0..8]`. All-0xFF packed bytes give scale = min = 63 for
every subblock (checked in both reference and oracle).

## 2. Exact integer formulation (derivation)

Dequantized weight and activation:

```
w[i] = f16(d) * scale_j * u[i]  -  f16(dmin) * min_j      (j = i/32)
a[i] = d_q8 * q[i]
```

Factor the three floats out of the 256-term sum; what remains is two
exact integers (this is ggml's `aux32`/`sumi` split: `sums[l] +=
d * aux32[l]` with `d = f16(d)*d_q8`, and `sumf -= dmin * sumi` with
`dmin = f16(dmin)*d_q8`, `sumi = sum_j bsums[j] * mins[j/2]`):

```
vec_dot = d_q8 * ( f16_to_f32(d) * S  -  f16_to_f32(dmin) * M )   (float, outside kernel)

S = sum_{j=0..7} scale_j * D_j,   D_j = sum_{lane=0..31} u[32j+lane] * q[32j+lane]
M = sum_{j=0..7} min_j   * B_j,   B_j = sum_{lane=0..31} q[32j+lane]
                                       = bsums[2j] + bsums[2j+1]
```

Notes on exactness:

- `S` and `M` are integers with the bounds in §5; no rounding occurs
  anywhere inside the kernel. The only float step is the epilogue
  above, whose rounding is ggml's too (ggml accumulates `sums[8]`
  lanes in f32 per block; a Rattle epilogue doing one f32
  `d_q8*(d*S - dmin*M)` per block differs from ggml in last-ulp
  rounding order only — flag for the transformer slice, not an
  integer-kernel concern).
- The min term never touches the nibbles: `M` depends only on
  `min_j` and the activation sums. That is what makes bsums reuse
  possible and is checked by the u=0 known vector (S=0, M maximal).
- Multi-block rows: per-block `S` must not accumulate in i32 across
  a whole row — worst case |S| = 30723840/block overflows i32 at 70
  blocks (K = 17920). Epilogue per block into f32 (ggml) or i64
  accumulator; same for `M` at 1049 blocks, so `S` binds first.

## 3. Kernel decomposition

### 3a. Reuse shape — 8 × proved `maddubs_dot` (correctness slice)

Per subblock, `D_j = maddubs_dot(unpack_subblock(block, j),
q[32j..32j+32])`. The call meets the proved contract **exactly**,
with no contract change: length 32 (% 32 == 0, ≤ 1048576), `AllU4`
by nibble construction, `AllQ8` inherited from the activation.
`S = sum scale_j * D_j` and `M = sum min_j * (bsums[2j]+bsums[2j+1])`
are 16 scalar mults. This is `block_sm_via_maddubs` in the reference
(with the scalar reference body standing in for the asm fn).

Cost honesty: as a *performance* kernel this shape is weak — scalar
unpack of 256 nibbles in Rattle plus 8 asm calls each ending in a
horizontal sum, per 144-byte block. It is the zero-new-proof
correctness stepping stone (and the fallback if Stage B proof
stalls), not the speed path. Do not bench it expecting ggml parity;
bench it to prove the wiring end-to-end in a proved build.

### 3b. Fused shape — one asm fn per block (performance slice)

One pass over the block, mirroring ggml AVX2: per group `g`, load 32
qs bytes once, `vpand 0x0F` for subblock `2g`, shift+`vpand` for
`2g+1`; `vpmaddubsw` against the 32 q bytes; `vpmaddwd` with a
broadcast scale word (`scale_j` in all 16 i16 lanes — pair lanes
never cross a subblock boundary because the whole ymm is one
subblock); accumulate i32 lanes across the 8 subblocks; one
horizontal sum per block gives `S`. `M` is scalar from bsums (8
mults) or one extra maddwd of mins against paired bsums. Accumulator
resets per block (§5 lane bound). This is the shape that can
plausibly approach ggml's 11.37–11.50 GB/s; Stage A alone measured
5.529 Gelem/s unpacked-streaming on Colab, which does not transfer
directly (2 B/elem vs 0.5625 B/elem packed).

## 4. Contract shapes (future crate; not asserted in the reference)

The isolated reference has no `specs` crate, so — as in `q6k/` — no
look-alike contracts are written in `q4k_block_ref.rt`; bounds are
runtime-asserted and the shapes below are the design.

New spec definitions needed (AnTT, in `specs/Lib.antt` style):

```antt
-- scale/min unpack and nibble unpack as pure functions of the block
-- bytes, mirroring section 1; then
pub q4k_S : List ℕ → List ℤ → ℤ   -- block bytes, q  ->  S of section 2
pub q4k_M : List ℕ → List ℤ → ℤ   -- block bytes, q  ->  M of section 2
pub BsumsOf : List ℤ → List ℤ → Type 0
BsumsOf q bs = (j : ℕ) → j < 16 → at bs j ≡ sum of q[16j..16j+16]
```

`BsumsOf` is load-bearing: if `bsums` is an input, exactness of `M`
is unprovable without relating it to `q`. Alternatives: compute `M`
from `q` directly inside the kernel (256 adds, no bsums input, no
predicate) or have the quantizer produce bsums under a proved
ensures. Decide when the crate is created; do not silently trust
bsums.

Reuse shape (plain fn, no new asm; proof = composition):

```rust
#[total]
fn block_sm(block: &[u8], q: &[i8], bsums: &[i16]) -> (i32, i32)
    requires {
        (length block.now ≡ 144) × (length q.now ≡ 256)
        × (length bsums.now ≡ 16)
        × specs.AllQ8 q.now × specs.BsumsOf q.now bsums.now
    }
    ensures {
        (result.0 ≡ specs.q4k_S block.now q.now)
        × (result.1 ≡ specs.q4k_M block.now q.now)
    }
```

Proof obligations beyond Stage A: `unpack_subblock` ensures
(`length = 32 × AllU4 × equals spec nibble list`), an `AllQ8`
sublist lemma for `q[32j..32j+32]` slices, scale/min range (≤ 63,
by mask/shift algebra), and the §5 bounds so `scale_j * D_j`
accumulation stays in i32 (spec side is ℤ; the i32 wrap-freedom is
the content). No new instruction semantics.

Fused shape (new asm fn; proof = Stage A lane algebra + unpack):

```rust
#[total]
asm fn q4k_block_dot(block: &[u8], q: &[i8], bsums: &[i16]) -> (i32, i32)
    requires { same as block_sm above }
    ensures { same as block_sm above }
    for "x86-64-v3" { specs.q4k_block_body }
```

Proof delta vs `proofs/Maddubs.antt`: nibble unpack lanes
(`vpand`/`vpsrlw`-family semantics — verify notation exists, §7),
scale-word maddwd lane algebra (scale ≤ 63 replaces the ones word;
pair bound 63*7620, §5), 8-iteration fixed loop invariant instead
of length induction, scalar M tail. The maddubs saturation lemma
carries over unchanged (same u ≤ 15, q ∈ [-127,127] bounds).

## 5. Saturation and overflow bounds (exact, load-bearing)

Assume `u ≤ 15`, `q ∈ [-127, 127]`, `scale_j, min_j ∈ [0, 63]`
(full 6-bit range; no quantizer-range assumption).

| quantity | bound | limit | headroom |
|---|---:|---:|---|
| `vpmaddubsw` pair `u0*q0 + u1*q1` | 2*15*127 = 3810 | i16 ±32767 | 8.6x, no saturation |
| pair if q = -128 leaked in | 2*15*128 = 3840 | i16 ±32767 | still safe; `AllQ8` kept for bsums/uniformity |
| subblock `D_j` (32) | 32*15*127 = 60960 | i32 | — |
| `scale_j * D_j` | 63*60960 = 3840480 | i32 | — |
| block `S` (8 subblocks) | 8*3840480 = 30723840 | i32 max 2147483647 | ~70x; i32 row accumulation overflows at 70 blocks (§2) |
| bsums entry (16 q) | 16*127 = 2032 | i16 ±32767 | fits with 16x headroom |
| `B_j` (32 q) | 4064 | i32 | — |
| block `M` | 8*63*4064 = 2048256 | i32 | ~1000x |
| fused maddwd lane / subblock | 63*(3810+3810) = 480060 | i32 | — |
| fused i32 lane / block (8 subblocks) | 8*480060 = 3840480 | i32 | reset per block; ~559 blocks would overflow a lane |

All maxima are attained simultaneously by the all-0xFF block with
q = ±127, which is a known vector in reference and oracle — the
bounds are tight, not padded.

## 6. Reference + oracle (this slice, tested)

- `oracle.py`: independent Python implementation from the ggml
  source (§2 derivation), self-tests (packing, nibble order,
  extremes, 257 deterministic blocks direct == via-maddubs/bsums,
  bounds), prints first-8 block vectors + checksum
  `sum(S + 3M) = -5480483`. `--check FILE` compares reference stdout
  against oracle values.
- `q4k_block_ref.rt`: `scale_min`, `u_at`, `unpack_subblock`,
  `maddubs_dot_ref` (Stage A reference body), `bsums_of`,
  `block_sm_direct` (per-element oracle shape) and
  `block_sm_via_maddubs` (Stage B decomposition, §3a). Known
  vectors: packed 0..11 → scales/mins
  (0,4)(1,5)(2,6)(3,7)(8,0)(9,0)(10,0)(11,0); nibble order
  0x21/0x43 → u = 1,2,3,4 at i = 0,32,64,96; all-0xFF/q=±127 →
  (S,M) = ±(30723840, 2048256); u=0/min=63/q=127 → (0, 2048256).
  257 LCG blocks (same generator/stream shape as `q6k_ref.rt`):
  direct == via-maddubs, AllU4/scale/min bounds asserted, checksum
  asserted against the oracle value.
- Verified 2026-12-26 on VM: unproved `-O3` build (Tier-0 pattern,
  direct source-root library crates) runs `correctness ok`;
  `oracle.py --check` on its stdout passes (8 block lines +
  checksum match). This checks no proof — reference only.

## 7. Bench plan + blockers

Bench (when a proved build exists; not run here): packed
144 bytes/256 weights, GB/s = 144*blocks/best_ns, directly
comparable to ggml 11.37–11.50 GB/s and Tier-0 portable Simd
2.578 GB/s (22%). Correctness gate before timing: exact (S,M) vs
this reference/oracle on ≥257 generated blocks + boundary blocks.
Report reuse shape (§3a) and fused shape (§3b) separately; §3a is
expected to lose to portable Simd and that result is still useful
(it prices scalar unpack + call/hsum overhead).

Blockers / open items:

1. Crate creation gated on parent decision: §3a needs only spec
   additions + composition proof in/near `q4k-asm`; §3b is a new
   asm body + proof. Sequence §3a first (proved wiring), §3b for
   speed — or skip §3a if proof time is the constraint, since §3b's
   ensures are identical and §3a then serves only as reference.
2. Fused unpack needs `vpand` and a right-shift (`vpsrlw` + mask, as
   ggml does) in `RattleAssembly.Notation`; q6k slice found no such
   exports in use in library/q4k-asm — verify notation surface
   before designing the body in detail. §3a needs nothing new.
3. `bsums` trust: `BsumsOf` predicate vs compute-M-from-q vs
   proved quantizer (§4). Also whether llm.rattle's activation
   layout keeps ggml's bsums at all (transformer slice decision).
4. Slice `AllQ8` sublist lemma and `unpack_subblock` ensures are
   unproven proof work; their difficulty in AnTT is unmeasured.
5. f16 decode + float epilogue stay outside; per-block vs per-row
   accumulation rounding vs ggml (§2) to settle in transformer
   slice.
