# proof-repack — s173: repacked kernel ≡ block S/M

**Status: TESTED, NOT PROVED.** CI runs `harness.py` (s306: exhaustive
components + reduced property subset + engine-v17 source needles,
~2.6 s [VM t1]); full `equiv_test.py` stays the local record. No Rattle proof was added and no
existing proof was touched. `equiv_test.py` (seed 173, ~40 s wall on
this VM [VM t1]) passes:

- **1,376,832 exhaustive component cases** — every byte-pair input to
  Q4 scale/min extraction (all j), every byte at every nibble
  position class, all 256 (even,odd) nibble pairings, every
  (ql,qh) byte pair in every Q6 quadrant/half, all Q6 i8 scale
  casts and centerings, i16 bound arithmetic.
- **30,720 Q4 cases** — full `convert_q4_nib64` + `q4_sm_nib64`
  lane emulation (128 rows × 2 blocks × 5 q-sets × 24 tensors:
  corner blocks 0x00/0xFF/0xAA/0x55/ramp + random; q = +127/−127/
  0/alternating/random in [−127,127]) equals spec `q4k_S/q4k_M`,
  plus a pointwise check of every stored repack byte vs spec.
- **15,360 Q6 cases** — same shape for `convert_q6(r=32)` +
  `q6_t_r32` vs spec `q6k_S − 32·q6k_M`, pointwise included.

Scope: engine-v17 decode repack only (Q4_K r64-nib, Q6_K r32-i8 in
`engine-v17/engine.rt`, extracted from `perf-repack/body.rt`).
Prefill repack-native matmat and perf-repack-q6n8 are out of scope.

## Formal statement

Reference side is the proved-crate spec, not ggml:
`crates/q4k-block/specs/Lib.antt` (`scale_of`, `min_of`,
`nibble_at`, `q4k_S = s_sum 8`, `q4k_M = m_sum 8`, `AllQ8`,
`BsumsOf`) and `crates/q6k-block/specs/Lib.antt` (`scale_of`,
`u6_at`, `q6k_S`, `q6k_M`). `block_sm` in each crate already
carries ensures `result ≡ (q4k_S, q4k_M)` resp. Q6 S/M under
`AllQ8 q` + `BsumsOf q bsums`; s173 is the missing bridge from the
repacked engine kernels to those same spec values.

**Q4 (r64-nib).** For all rows `R ≡ 0 (mod 64)`, blocks `B`,
tensor bytes `data`, activation `q` with `AllQ8 q`, and
`bsums` with `BsumsOf q bsums`: let `rep = convert_q4_nib64(data)`.
For every row `r = 64·rg + 2p + parity` and block `b`, lane `p` of
`s_e/m_e` (parity 0) resp. `s_o/m_o` (parity 1) in
`q4_sm_nib64(rep, rg, b, act)` equals
`(q4k_S blk q, q4k_M blk q)` where `blk` is row `r` block `b` of
`data`. Integer equality, no float.

**Q6 (r32-i8).** For all `R ≡ 0 (mod 32)`, `B`, `data`, `q` with
`AllQ8 q`: lane `r mod 32` of `q6_t_r32(convert_q6(data,32), rg, b,
act)` equals `q6k_S blk q − 32·q6k_M blk q`
(= `Σ_j scale_j · Σ_k (u6_at blk (16j+k) − 32)·q[16j+k]`).

## Proof skeleton (lemma decomposition)

Each lemma is stated so it can become a `specs/`+`proofs/` pair in
a future `crates/repack-proved` mirroring q4k-block's shape
(arithmetic spec formulas, loop invariants stepping one
subblock/row at a time, `Within` bounds in ensures).

- **L1 converter pointwise (Q4).** After `convert_q4_nib64`, for
  all `rg,b,i,p`: `rep.u[(rg·B+b)·8192 + 32i + p] =
  nibble_at blk_even i + 16·nibble_at blk_odd i`, and
  `rep.scales/mins[((rg·B+b)·8+j)·64 + parity·32+p] =
  scale_of/min_of blk j`. Needs: (a) engine `scale_min`
  branch/shift form ≡ spec arithmetic form (finite: 2 input bytes
  per output — `omega` after case split on `j<4`, or `decide`-style
  exhaustion in-spec); (b) nibble extract `byte & 0x0f` / `byte>>4`
  ≡ `nibble_at` (same); (c) pairing disjointness: even row writes
  low nibble by assignment, odd row ORs `u<<4` — requires
  zero-init + rows processed ascending (even before its odd) +
  no other writer to that byte; (d) index injectivity of
  `(rg,b,i,p)` and meta_lane permutation is a bijection on 64 rows.
- **L2 kernel accumulation (Q4).** Lane `p` of `acc_a+acc_b` after
  subblock `j` equals `dot (nibbles_from blk (32j) 32) (between q
  (32j) (32j+32))`: k-loop invariant over the split ranges
  [0,16)/[16,32), mask/shift extract inverts L1 pairing, i16
  no-overflow from `16·15·127 = 30480 < 32767` per accumulator
  (needs `AllU4` from L1 + `AllQ8`). Then `s += acc·scale`,
  `m += min·(bsums[2j]+bsums[2j+1])` steps `s_sum`/`m_sum` via
  `BsumsOf` + qsum split — exactly q4k-block's `block_sm`
  composition, reusable.
- **L3 converter pointwise (Q6).** `rep.c[(rg·B+b)·8192 + 32i +
  lane] = u6_at blk i − 32 ∈ [−32,31]`,
  `rep.scales[..] = scale_of blk j` (i8 cast of byte ≡ spec
  arithmetic). Quadrant table (ql_off, low_shift, qh_shift) ≡
  `u6_at` arithmetic per quadrant — finite per (ql,qh) byte pair.
- **L4 kernel accumulation (Q6).** Even/odd k-split i16
  accumulators sum to `Σ_k (u−32)·q` per subblock; no-overflow
  `8·32·127 = 32512 < 32767` — **`AllQ8` is load-bearing**:
  `q = −128` gives `8·32·128 = 32768`, i16 overflow. Scale
  multiply + j-loop gives `Σ_j scale_j·(D_j − 32·B_j) = S − 32M`
  by ring normalization against `s_sum`/`m_sum` definitions.

## Exact gaps to a full proof

1. **Engine is not a proved crate.** `engine-v17/engine.rt` has no
   requires/ensures, no specs/proofs, builds `--unproved`. L1–L4
   need the converter/kernel extracted into a crate with contracts
   (or contracts added in place) — the single biggest chunk.
2. **SIMD lane semantics.** No spec in-repo for `Simd<T,32>`
   ops (`from_slice`, cast u8→i16, `&`, `>>`, `*`, `+=` lane-wise,
   `to_array` order). L2/L4 assume lane `p` computes the scalar
   expression; that needs a Simd spec or an asm-style reference
   body like `crates/q4k-asm`'s maddubs.
3. **Vec/index arithmetic.** Bounds + injectivity for the flat
   index formulas, `vec![0; n]` zero-init, slice lengths — no
   existing lemmas for these shapes in the proved crates (they use
   fixed lists/slices).
4. **Producer obligations.** `AllQ8 q` and `BsumsOf q bsums` are
   assumed, as in q4k-block; the engine quantizer producing them
   (`quantize_input`, bsums at engine.rt:970) is unproved. Q6
   overflow at q=−128 (above) makes this non-optional.
5. **Float epilogue excluded.** Statement is integer S/M/T only.
   `d/dmin` f16→f32 conversion, meta-lane placement of `d/dmin`,
   and per-block f32 accumulation order in
   `matvec_nib64_q4`/`matvec_r32_q6` (bit-identical output claim)
   are outside S/M and unproved/untested here.
6. **Shape guards.** `rows%64==0` / `rows%32==0` / `cols%256==0`
   are enforced in `repack_one`, not in the kernels; a proof must
   carry them as requires. Tail/fallback path (`matvec_q`) is a
   separate kernel, not covered.
7. **Converter write-order.** L1(c) depends on ascending row order
   and zero-init; any parallel/SIMD converter (load-time cost work)
   invalidates that proof step and needs its own.

What *is* established: the equivalence holds on exhaustive
component inputs and on full-tensor random/corner cases including
pointwise layout equality, so the statement above is the right
one and L1–L4 have no counterexample in the tested space. That is
evidence for the proof, not a substitute for it.
