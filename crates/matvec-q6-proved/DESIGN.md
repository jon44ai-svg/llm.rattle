# matvec-q6-proved — Q6_K row matvec, proved integer core + trusted f32 epilogue

Stage C on top of q6k-block (Stage B) / the generalized maddubs
proof (Stage A), mirroring matvec-proved (the Q4_K row). One weight
row of `n` Q6_K blocks against `n` Q8_K activation blocks (256
weights per block). This file is the epilogue spec; the integer
contract is in `specs/Lib.antt`, expected proof goals in
`PROOF-GOALS.md`.

## The split, and why there is no integer row sum

Per block `b`, q6k-block proves the exact integer pair

```
S_b = Σ_j scale_j · D_j        |S_b| ≤ 262,176,768   (tight)
M_b = Σ_j scale_j · B_j        |M_b| ≤   4,161,536   (tight)
```

with signed i8 `scale_j` per 16-weight subblock, `D_j` the unsigned
6-bit dot and `B_j` the 16-wide activation sum. The centered block
integer is

```
T_b = S_b − 32·M_b = Σ_j scale_j · Σ_lane (u − 32)·q
    |T_b| ≤ 133,169,152   (tight, attained both signs)
```

and the real block dot is `d8_b · f16(d_b) · T_b`, where `d_b` is
the block's f16 header field (bytes 208..210) and `d8_b` the Q8_K
activation scale (f32). Each block carries *different* `d_b`/`d8_b`,
so `Σ_b T_b` is meaningless — there is no exact integer accumulation
across blocks to prove. (Exact rational accumulation is possible in
principle — f16 is a binary rational — but `d8_b` is f32 with a wide
exponent range, so a common-denominator fixed-point accumulator
needs well over 128 bits to be exact for all inputs, and it would
not match ggml's rounding anyway. Rejected, as in matvec-proved.)

The tight `T_b` bound does **not** follow from the separate
`S_b`/`M_b` bounds (those give only
`|T_b| ≤ 262,176,768 + 32·4,161,536 = 395,345,920`). It comes from
the centered form: `|u − 32| ≤ 32`, so per subblock
`|D_j − 32·B_j| ≤ 16·32·127 = 65,024` and
`|T_b| ≤ 16·128·65,024 = 133,169,152`, attained at `u = 0`,
`scale = −128`, `q = ±127` (both signs are harness extremes). The
correlation between `D_j` and `B_j` through the same `q` is the
whole content; lemma `t-sum-bound` in `proofs/Lib.antt` carries it.
Unlike Q4_K's interleaved pairs, Q6_K therefore returns one integer
per block: the centering fold happens inside the proved boundary,
in `block_t`, not in the trusted epilogue.

So the proved boundary is:

- `row_bsums_of(qs, n) -> Vec<i16>` — flat bsums, `RowBsumsOf`
  proved, never trusted. Computed once per activation row, reused
  across weight rows (ggml's Q8_K shape).
- `block_t(block, q, bsums) -> i32` — `T = S − 32·M` from
  `block_sm`'s exact pair, `q6k_T` exactness and the tight bound
  in its ensures. Stage B's `block_sm` contract is untouched.
- `row_t(blocks, qs, bsums, n) -> Vec<i32>` — `[T_0, T_1, …]`,
  `RowT` proved: each `T_b` exact (`row_T` is definitionally
  `block_t`'s `q6k_T` on the slices) and within the tight bound.
- `n ≤ 1,048,576` in the row contracts. This bounds slice-index
  arithmetic (`210n ≤ 220,200,960`) and allocation only. Overflow
  of the integer results is impossible at *any* `n`: nothing
  accumulates across a block boundary, each `T_b` is a fresh i32
  with `|T_b| ≤ 133,169,152 ≪ 2^31`. (Contrast accumulating `T` in
  i32, which overflows at 17 blocks at the bound, or `S` at 9 —
  the trap this shape avoids by construction.) `2^20` blocks is
  268M weights per row, far above any Qwen row length
  (hidden/intermediate dims ⇒ tens of blocks).

## Trusted epilogue (specified, not proved)

Inputs: the proved `T_b`, and per block `d_b` (f16 header bytes
`block[208..210]`, widened to f32 — exact) and `d8_b` (f32 Q8_K
scale). Header parsing and the Q8_K quantizer that produced
`qs`/`d8` are outside this crate and trusted; `qs ∈ [-127, 127]`
enters as the `AllQ8` requires, which a proved quantizer or a
checked loader must discharge.

```
acc : f32 = 0
for b in 0..n:                       # ascending, sequential
    acc += d8_b * (d_b * (T_b as f32))
out = acc
```

Every operation is IEEE-754 binary32, round-to-nearest-even after
each op, **no FMA contraction, no reassociation, no extended
precision**. `epilogue_f32` in `src/main.rt` is this spec executable
(unconfined, unproved), on `MaybeNan<f32>` with the rounding
`FloatCast` from i32 — plain `f32` operators/casts in Rattle carry
proof goals (result not NaN; integer exactly representable) that
are false here in general, while `MaybeNan` ops are the same
IEEE-754 binary32 operations with no precondition, so the bits
match whenever the result is not a NaN (only a NaN's payload is
unspecified). `oracle.py` implements it op-by-op; the harness
prints its bit pattern on the extreme row and the oracle checks it
exactly (`epilogue_bits=1280561924`, with `d_0 = 341/1024`, an exact
f16 value chosen so `d_0 · T_0` actually rounds).

Rounding facts the spec relies on / must not hide:

- `T_b as f32` is **not** always exact: `2^24 < |T_b| ≤
  133,169,152 < 2^27` for large `|T_b|`, where f32 ulp is up to 8.
  Relative error `≤ 2^-24`. (The bound value itself,
  `65024·2^11`, is exact; `133,169,151` is not — pinned in
  `oracle.py --selftest`.) This matches ggml, which also converts
  the integer sum to float; a caller wanting it gone can run the
  same formula in f64, where `T_b` and `d_b` are exact and only
  the two multiplies and the accumulation round — then round once
  to f32 at the end. That is a *different* spec, not this one.
- Magnitude: `|term_b| ≤ |d8_b| · |d_b| · 133,169,152`, so
  `|out| ≤ Σ_b |term_b|` up to rounding. No-overflow condition:
  that sum `< f32::MAX`. In practice `d8_b` is ~`amax/127` and
  `d_b` a small f16, so terms are O(activation·weight) per 256
  weights; the bound above is the checkable form, using only the
  proved `Within` fact.
- Sequential accumulation error is the usual `O(n · ulp)` worst
  case; pairwise/tree reduction would be a different rounding spec
  and must be re-specified (and re-oracled) if adopted for speed.

## What is proved vs trusted

Proved (in a proved build; see PROOF-GOALS.md for status): the asm
`maddubs_dot_u6` implements the exact dot; unpack/scale formulas;
per-block `(S, M)` exactness and tight bounds; `T = S − 32·M`
exactness and its tight centered bound; flat bsums are the true
16-wide sums; every row `T_b` is exact and bounded. No axioms, no
holes, no weakened contracts — Stage A/B contracts are copied
unchanged, Stage C only adds.

Trusted: the f32 epilogue above (specified, oracle-checked, not
proved); f16 header decode and `d8` values; that `blocks`/`qs`
actually came from the claimed tensors (loader); `AllQ8` discharge
by whoever quantizes activations.

## Follow-ups (not in this crate)

- Fused speed path (32-quadrant unpack + scale words in the
  `vpmaddwd`, epilogue folded per block) is a different kernel with
  its own proof; this crate is the correctness stepping stone it
  must match.
- A proved f64 epilogue variant, if the `T_b as f32` rounding ever
  matters more than ggml-bit-compatibility.
