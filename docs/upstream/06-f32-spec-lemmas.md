# Issue draft 06 — f32 spec lemmas (s282, from s238)

**Title:** Spec lemmas: binary32 field decomposition, spacing-1
rounding, div/mul relative-error, exp monotonicity

**Labels (suggested):** enhancement, spec, floats

## Body

### Problem

User proofs that touch f32 arithmetic have no core spec surface to
stand on. Two llm.rattle proofs are complete on paper and
grid-tested but cannot be machine-checked for exactly this reason:
the Q8_K activation quantizer (`AllQ8 × BsumsOf`, the producer
obligation every proved matvec kernel assumes) and softmax order
preservation. Both block on four lemma shapes, stated precisely in
`proof-f32/LEMMAS.md` (s238) against pinned compiler `01736db1`.

### Request (four lemmas; each independently landable)

1. **`to_bits` decomposition (L1.1).** Field layout for
   finite/infinite `x`, or at least mantissa extraction in the
   integer window: `y ∈ [2^23, 2^24) ⟹ (y.to_bits() &
   0x007f_ffff) = y - 2^23`. NaN bits explicitly excluded (matching
   core's `forget_nan_bits`); no NaN value statement wanted.
2. **Spacing-1 + monotone rounding (L2.1/L1.3).** For real
   `t ∈ [2^23, 2^24)`, `fl(t)` is the nearest integer, ties to
   even; and `a ≤ b ⟹ fl(a) ≤ fl(b)` when no NaN is produced.
   This is what makes the ggml magic-number `nearest_int`
   (`p + 3·2^22`, extract mantissa) provably round-half-even on
   `[-128, 128]` — user code, needs only these two core facts.
3. **Div/mul/add/sub rounding (L4.1/L4.2).** Normal result:
   `fl(r) = r·(1+δ)`, `|δ| ≤ 2^-24`, normality side condition
   explicit. Subnormal/zero result: `|fl(r) - r| ≤ 2^-150`
   absolute — the relative form is false there and proofs must not
   be able to quote it silently. Overflow threshold form (L4.4)
   if cheap.
4. **`exp` monotonicity (L5.1).** `x ≤ y ≤ 0 ⟹ exp(x) ≤ exp(y)`
   (finite or `-inf`; `exp(0)=1`, `exp(-inf)=0`), or a
   correctly-rounded exp spec implying it via monotone rounding.
   Note: the current accuracy spec (`Near32`, within `2^-52`
   relative) does **not** imply this — tolerance intervals of
   adjacent inputs overlap across a rounding boundary, so a
   spec-conforming exp could invert order by 1 ulp (LEMMAS.md §5).
   Strict monotonicity is not required and is false in f32.

### Evidence

- `proof-f32/LEMMAS.md`: statements + paper proofs from the
  IEEE-754 binary32 model; `test_f32_lemmas.py` exact-rational
  oracles (decomposition 52,854 cases, `nearest_int` 363,684 incl.
  sharp endpoints, div/mul/add/sub 120k across
  normal/subnormal/overflow, exp grid 491,521 pts + 220k adjacent
  bit patterns) [VM t1].
- `proof-q8quant/PROOF.md` (s174): quantizer bounds under
  hypothesis H; the load-bearing step is the product bound
  `|fl(fl(-127/max)·x_j)| < 127.5`, which needs lemma 3 — without
  it `nearest_int(-127.5) = -128` (no lower clamp in the engine)
  is unreachable-by-proof, and `AllQ8` stays an assumption.
- `crates/q8k-quantize/` skeleton + `harness.py` known vectors
  (s239/s281): extraction is mechanical once lemmas 1–3 land;
  deliberately no local float model, to avoid proving facts about
  a semantics that can drift from codegen.
- Softmax bounds/sum/stability need only accuracy + L1.3; order
  preservation alone waits on lemma 4.

### Impact / priority

P1 spec, presumably small-to-medium: these are statements about
semantics core already implements, not new codegen. Unblocks the
first machine-checked producer in llm.rattle (removing the
`AllQ8 × BsumsOf` assumption from the proved kernels' seam) and
unconditional softmax order. No engine speed claim attached.

### Acceptance

Each lemma usable from a user crate's specs without re-deriving
field layout or rounding semantics; normality/subnormal side
conditions explicit in lemma 3; NaN behaviour explicitly out of
scope in all four. llm.rattle side then extracts
`crates/q8k-quantize` and adds it to the CI proved-crate list
only once its proved build is green.

_Status s282 (2026-12-27): draft ready to file; filing is Jon's
call. Final candidate s255 does not remove this ask._
