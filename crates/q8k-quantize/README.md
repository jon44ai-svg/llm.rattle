# q8k-quantize — extracted, unproved, CI-wired (s239 plan, s445)

**Status (s445): extracted and compiled, NOT proved.** `src/main.rt`
carries `Q8K`/`q8k_zero`/`nearest_int`/`quantize_block` verbatim
from engine-v17 (one `#[derive(Clone, Copy)]` added outside the
bodies; the harness owns a `Q8K` by value) plus a
`check_correctness` harness over the 7 s281 known vectors. CI
builds it in the *unproved* job and diffs d-bits/qs/bsums exactly
against `harness.py --check`; `harness.py` also runs in the
proof-suites job. It is deliberately absent from the proved job:
the f32 spec blocker below is unchanged, no contract is claimed,
and a vacuous green would be worse than the gap (gate 1 below,
`S445.md` hypotheses + checked). The proved crates (`q4k-block`, `q6k-block`,
matvec-*) *assume* `AllQ8 × BsumsOf` of every activation block;
`proof-q8quant/` (s174) discharges that on paper under hypothesis H
for engine-v17 `quantize_block` (`engine-v17/engine.rt:936`), and
`docs/PRODUCER-OBLIGATIONS.md` P1 step 2 names this crate as the
machine-checked route. This directory pins the extraction shape so
the work is mechanical once its one real blocker — an f32 spec —
lands. No contract is weakened by anything here; until the prover
runs, s174 + the memcmp gates remain the statement of record.

## What gets extracted, verbatim

From `engine-v17/engine.rt` (the scalar reference; SIMD/fused
producers stay memcmp-gated against it, s183/s233):

- `struct Q8K { d: f32, qs: [i8; 256], bsums: [i16; 16] }`
- `nearest_int` (ggml magic-number round-half-even)
- `quantize_block(x: &[f32], out: &mut Q8K)`, `x.len() == 256`
- `quantize_row` only if slice contracts compose cheaply; otherwise
  block-level is the proved unit and row is a loop-invariant corollary.

Not extracted: `quantize_input` (timing/stats, stale-acts fallback —
caller obligation, s174 §5.3), fused/SIMD producers (bit-identity
gates transfer the ensures; re-proving each is wasted work).

## Contract (target)

```
requires { length x.now ≡ 256 × HypothesisH x.now }
ensures  { (length out.qs ≡ 256) × AllQ8 out.qs
           × BsumsOf out.qs out.bsums }
```

`HypothesisH`: every `x_j` finite, and `amax = 0` or `amax ≥ 2^-121`
(s174 §1; sufficient, not necessary — keep the proved form, do not
widen to the exact `fl(127/amax)`-finite sliver in the crate).
Stretch ensures, only if the f32 spec supports them without new
axioms: Thm 3 (`|127|d|/amax − 1| ≤ 2^-21`, sign) and Thm 4
(reconstruction `≤ (1/2 + 2^-14)|d|`). AllQ8×BsumsOf is the
load-bearing pair; Thm 3/4 must not gate it.

`specs/Lib.antt` in this directory is the integer half of the spec,
copied in shape from `crates/q4k-block/specs/Lib.antt`
(`at_q`, `AllQ8`, `qsum_from`, `BsumsOf`, `Within`) so the ensures
above are stated in exactly the vocabulary the consumers require —
no translation lemma at the seam. It is **not** checked by any
build yet.

## The blocker: f32 spec lemmas (P1 step 1, s238 lane)

No in-repo spec exists for f32 arithmetic. Needed, in order:

1. `nearest_int` lemma: for `p ∈ [-128, 128]`,
   `nearest_int(p) = round-half-even(p)` — needs f32 addition
   rounding at spacing 1 in `[2^23, 2^24)` + `to_bits` mantissa
   extraction (s174 §2).
2. Product bound: `|fl(fl(-127/max) · x_j)| < 127.5` under H —
   needs f32 div/mul rounding (`(1+δ)`, `|δ| ≤ 2^-24` normal,
   `≤ 2^-150` absolute subnormal; s174 Thm 1). This is what makes
   the missing lower clamp (`nearest_int(-127.5) = -128`) unreachable.
3. f32 order/abs for the max-loop invariant (prefix amax,
   first-attainer via strict `>`; NaN excluded by H, so total order
   on the inputs is enough).

If upstream Rattle grows an f32 spec first, consume it; do not fork
a local float model that can drift from codegen semantics.

## Mechanical remainder (once f32 lemmas land)

- Max-loop invariant (prefix amax / first attainer) — s174 Thm 1.
- Zero case: `d = 0, qs = 0, bsums = 0` definitional.
- Array assembly: `[i8; 256]` / `[i16; 16]` forms of the existing
  list-form `all-q8-set`-style lemmas (do not exist yet, s174 §6d).
- Cast no-ops: `i32→i8` from `[-127, 127]`, `i32→i16` from
  `|bsum| ≤ 2032` (s174 Thm 2).
- Harness: DONE s281 as external oracle `harness.py` (stdlib only):
  7 known vectors (zero, ties both signs, `2^-121` boundary,
  FLT_MAX, bsum 2032 attained, ramp), AllQ8/BsumsOf exact,
  checksums pinned, cross-checked identical vs the s174 numpy
  oracle, source needles asserted against engine-v17. s445:
  `src/main.rt` `check_correctness` reproduces all 7 vectors and
  `harness.py --check` diffs d-bits/qs/bsums exactly in CI's
  unproved job; needles now also asserted against the extracted
  crate. An asserted concrete checksum over generated data remains
  an unprovable goal in-crate (q4k-block pattern).

## Gates for calling it done

1. Proved build green in CI (add `q8k-quantize` to the explicit
   crate list in `.github/workflows/ci.yml` + `BUILD.bazel`
   `name = "q8k_quantize"`, q4k-block shape, `proofs/` discharging
   the real ensures) — not before; a skeleton in the proved list
   would either fail CI or, worse, pass vacuously. s445 parked
   this gate honestly: extraction + unproved CI wiring landed, the
   proved flip still needs the f32 lemmas and, mechanically, a
   `tools/check_proved_ci.py` update (it asserts this crate is
   absent from the proved job) in the same change.
2. Extracted body byte-diffed against `engine-v17/engine.rt`
   `quantize_block`/`nearest_int` (extraction must not silently
   become a rewrite); any deliberate divergence reopens s174.
   DONE s445: 55-line block verbatim in `src/main.rt`, sole
   deviation the `#[derive(Clone, Copy)]` line above `struct Q8K`.
3. Engine still `--unproved`: this crate discharges the *producer*
   assumption for the proved kernels; it does not make the engine
   proved, and promotion/adoption is unchanged (Jon's call).
4. Notebook rule 11 not triggered (no engine/compiler/model/bench
   change).

## Sequencing

f32 lemmas (s238) → this crate → repack crate → softmax/rmsnorm
kernels (`docs/PRODUCER-OBLIGATIONS.md` P1 order). P0 guards
(s208/s217) already assert H at runtime in candidate stacks, so
the crate removes an assumption, not a live silent-failure mode.
