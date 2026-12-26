# matvec-proved — Q4_K row matvec, proved integer core + trusted f32 epilogue

Stage C on top of q4k-block (Stage B) / q4k-asm (Stage A). One weight
row of `n` Q4_K blocks against `n` Q8_K activation blocks (256 weights
per block). This file is the epilogue spec; the integer contract is in
`specs/Lib.antt`, expected proof goals in `PROOF-GOALS.md`.

## The split, and why there is no integer row sum

Per block `b`, q4k-block proves the exact integer pair

```
S_b = Σ_j scale_j · D_j        |S_b| ≤ 30,723,840   (tight)
M_b = Σ_j min_j · B_j          |M_b| ≤  2,048,256   (tight)
```

and the real block dot is `d8_b · (f16(d_b)·S_b − f16(dmin_b)·M_b)`,
where `d_b`/`dmin_b` are the block's f16 header fields and `d8_b` is
the Q8_K activation scale (f32). Each block carries *different*
`d_b`, `dmin_b`, `d8_b`, so `Σ_b S_b` is meaningless — there is no
exact integer accumulation across blocks to prove. (Exact rational
accumulation is possible in principle — f16 is a binary rational —
but `d8_b` is f32 with a wide exponent range, so a common-denominator
fixed-point accumulator needs well over 128 bits to be exact for all
inputs, and it would not match ggml's rounding anyway. Rejected.)

So the proved boundary is:

- `row_bsums_of(qs, n) -> Vec<i16>` — flat bsums, `RowBsumsOf`
  proved, never trusted. Computed once per activation row, reused
  across weight rows (ggml's Q8_K shape).
- `row_sm(blocks, qs, bsums, n) -> Vec<i32>` — interleaved
  `[S_0, M_0, S_1, M_1, …]`, `RowSM` proved: each pair exact
  (`row_S`/`row_M` are definitionally `block_sm`'s `q4k_S`/`q4k_M`
  on the slices) and within the tight bounds above.
- `n ≤ 1,048,576` in both contracts. This bounds slice-index
  arithmetic (`144n ≤ 150,994,944`) and allocation only. Overflow of
  the integer results is impossible at *any* `n`: nothing accumulates
  across a block boundary, each `S_b`/`M_b` is a fresh i32 with
  `|S_b| ≤ 30,723,840 ≪ 2^31`. (Contrast accumulating `S` in i32,
  which overflows at 70 blocks — the trap this shape avoids by
  construction.) `2^20` blocks is 268M weights per row, far above
  any Qwen row length (hidden/intermediate dims ⇒ tens of blocks).

## Trusted epilogue (specified, not proved)

Inputs: the proved pairs `(S_b, M_b)`, and per block `d_b`, `dmin_b`
(f16 header bytes `block[0..2]`, `block[2..4]`, widened to f32 —
exact) and `d8_b` (f32 Q8_K scale). Header parsing and the Q8_K
quantizer that produced `qs`/`d8` are outside this crate and trusted;
`qs ∈ [-127, 127]` enters as the `AllQ8` requires, which a proved
quantizer or a checked loader must discharge.

```
acc : f32 = 0
for b in 0..n:                       # ascending, sequential
    acc += d8_b * (d_b * (S_b as f32) - dmin_b * (M_b as f32))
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
unspecified). `oracle.py` implements it op-by-op; the
harness prints its bit pattern on the extreme row and the oracle
checks it exactly (`epilogue_bits=1269708627`).

Rounding facts the spec relies on / must not hide:

- `M_b as f32` is exact (`|M_b| ≤ 2,048,256 < 2^21`).
- `S_b as f32` is **not** always exact: `2^24 < |S_b| ≤ 30,723,840
  < 2^25` for large `|S_b|`, where f32 ulp is 2. Relative error
  `≤ 2^-24`. (The bound value itself, `480075·2^6`, is exact;
  `30,723,839` is not.) This matches ggml, which also converts the
  integer sum to float; a caller wanting it gone can run the same
  formula in f64, where `S_b`, `M_b`, `d_b`, `dmin_b` and both
  products are exact (≤ 36-bit mantissas) and only the subtraction,
  the `d8_b` multiply and the accumulation round — then round once
  to f32 at the end. That is a *different* spec, not this one.
- Magnitude: `|term_b| ≤ |d8_b| · (|d_b|·30,723,840 +
  |dmin_b|·2,048,256)`, so `|out| ≤ Σ_b |term_b|` up to rounding.
  No-overflow condition: that sum `< f32::MAX`. In practice `d8_b`
  is ~`amax/127` and `d_b`/`dmin_b` are small f16s, so terms are
  O(activation·weight) per 256 weights; the bound above is the
  checkable form, using only the proved `Within` facts.
- Sequential accumulation error is the usual `O(n · ulp)` worst
  case; pairwise/tree reduction would be a different rounding spec
  and must be re-specified (and re-oracled) if adopted for speed.

## What is proved vs trusted

Proved (in a proved build; see PROOF-GOALS.md for status): the asm
`maddubs_dot` implements the exact dot; unpack/scale/min formulas;
per-block `(S, M)` exactness and tight bounds; flat bsums are the
true 16-wide sums; every row pair is exact and bounded. No axioms,
no holes, no weakened contracts — Stage A/B contracts are copied
unchanged, Stage C only adds.

Trusted: the f32 epilogue above (specified, oracle-checked, not
proved); f16 header decode and `d8` values; that `blocks`/`qs`
actually came from the claimed tensors (loader); `AllQ8` discharge
by whoever quantizes activations.

## Follow-ups (not in this crate)

- Q6_K row: same shape with per-block `T_b = S_b − 32·M_b`
  (`|T_b| ≤ 133,169,152`, exact in i32 and not in f32), epilogue
  `out = Σ_b d8_b · f16(d_b) · T_b`. q6k-block already proves
  `(S, M)`; `T` needs one more ensures or an epilogue-side
  subtraction in i64/f64 — decide there, not here.
- Fused speed path (unpack + scale words in `vpmaddwd`, epilogue
  folded per block) is a different kernel with its own proof; this
  crate is the correctness stepping stone it must match.
