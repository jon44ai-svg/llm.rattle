# engine-v20-decodeglue (CANDIDATE, s674 — not shipped)

Row originally claimed as s671, renumbered s674 after a
parallel-claim collision (s671 = kl-verify verify c(k) on main).

Disjoint candidate copy of shipped `engine-v20-vnni` (untouched;
rollback `engine-v19-kvauto-decode2`). **Candidate only — no
promotion; promotion is Jon's call.** Foreign-C VNNI TUs remain
UNPROVED (oracle/gen_sha gates, not proof); no proof weakened.
Lane: docs/plan-2026-12-28/02-decode.md P2-02 + P2-06a + P2-08b.
Notebook-sync owed: Colab worker owns `notebooks/`, not edited here.

## What changes (decode glue only)

1. **Alloc/copy kill (P2-02 form, stronger):** shipped
   `matvec_q_rep` TU route allocates `vec![0i8; cols]` +
   `vec![0f32; blocks]` and scalar-copies acts on every one of
   ~197 matvec calls/token (~394 alloc/free + ~576KB zero+copy
   per token). Candidate passes the `&[Q8K]` acts array itself
   to a new TU entry `vnni_matvec_q8k` (`#[repr(C)]` Q8K:
   d@0, qs@4, bsums@260, stride 292, static-asserted in C).
   Zero alloc, zero copy; TU reads qs/d in place and takes
   bsums from Q8K (quantize_block always writes them, zero
   when qs zero) instead of scalar-recomputing 1124 block sums
   per token.
2. **ab-prep diet (P2-06a):** shipped `matvec512` scalar-writes
   ab[blocks][64][64] broadcast activations (~4.60MB writes/token)
   before streaming weights. Candidate deletes the prep and
   register-broadcasts the 4 act bytes per dpbusd
   (`_mm512_set1_epi32` from qs), same operand bits.
3. **Fused argmax under VNNI (P2-08b, decode site only):**
   greedy decode head goes through `vnni_argmax_q8k`: per-g16
   logits + mask_bias tracked in-register (strict >, first-max
   tie-break, -1e6 init — exactly `argmax_masked_simd`
   semantics), no 607KB logits write + re-read. Temp/score/
   debug keep full logits. Prefill last-chunk site unchanged
   (once per prompt; parked, prefill lane surface).

Old `vnni_matvec` ABI + ab scratch stay exported/allocated
(compat; RSS diet of the now-unused ab scratch parked).
Prefill TU/path untouched.

## Hypotheses

- H1 identity [VM t1]: check.py ALL PASS — gen_sha
  `6f9867799d6f` pp128/gen128 in all --vnni modes
  (off/auto/prefill/decode/all), f16 auto `4a9dee8c4031`,
  Paris every mode. Why: same qs/ad/bsum integers, same
  dpbusd operands, same epilogue association, argmax
  tie-break replicated exactly.
- H2 decode [VM t1]: paired interleaved AB/BA candidate-auto
  vs shipped-v20-auto decode median **1.03–1.08x** if the
  alloc/copy + ab-prep + argmax-pass suspects dominate the
  lane02 c_step gap (0.734 predicted vs 0.82 observed);
  1.00–1.02x if they are minor. Contended VM absolutes
  unquotable; paired median only, load gate recorded.
- H3 prefill [VM t1]: paired pp median **0.99–1.01x** (prefill
  path untouched by construction; only decode head site and
  decode matvec route change).
- H4 glue counts by construction: TU-route vec allocs/token
  394 -> 0, ab prep writes/token ~4.60MB -> 0, scalar bsum
  recompute 1124 blocks/token -> 0, greedy VNNI logits
  traffic ~1.8MB/token -> 0. Code-inspection claim, not timed.

Kill/park rule: if H2 paired median < 1.01x quiet-enough,
keep only if zero-risk hygiene and park the lever honestly;
do not chase dual-write quantize forms in this row.

## Hypotheses checked

Arms: candidate-auto vs shipped-`engine-v20-vnni`-auto,
pp128/gen128, taskset cpu3, gen_sha asserted every run.
Two paired interleaved AB/BA sessions x9 rounds [VM t1
contended]: session1 loadavg 3.39->2.54, session2 loadavg
1.14->3.29 (quota steal throughout; absolutes unquotable,
pp ratios ranged 0.66-2.09 from steal alone).

- H1 identity: **held.** check.py ALL PASS [VM t1] —
  gen_sha `6f9867799d6f` all five --vnni modes, f16 auto
  `4a9dee8c4031`, Paris every mode, tensors=197.
- H2 decode: **inconclusive magnitude, direction positive
  contended.** Paired median session1 **1.1228x** (range
  0.7109-2.4849), session2 **1.1590x** (0.8444-1.9910),
  pooled 18 rounds **1.1462x**, 12/18 rounds >1. That is
  above the predicted 1.03-1.08, but steal variance is
  larger than the effect and the quietest windows
  (session1 rounds 6-8, absolutes ~30 tok/s) gave
  2.4849/0.8554/0.9733. Sibling profile (s673) prices
  decode glue+prep at 2.21% of step, suggesting the quiet
  effect is ~1.02x, not 1.15x; contended cache/alloc
  pressure plausibly amplifies it. **Quiet paired rerun
  owed before any promotion packet** (loadavg1<=1.5
  sustained or Actions t1 slot).
- H3 prefill: **held.** Paired pp median 0.9917 / 0.9919
  (pooled 0.9918) — ~1.00 as predicted, steal-dominated
  range. Prefill path untouched by construction.
- H4 glue counts: **held by construction.** TU route has
  no vec alloc/copy, no ab prep writes (vpbroadcastd from
  qs in disassembly), bsums read from Q8K, greedy VNNI
  head stores no logits. Load_s medians also favoured
  candidate both sessions (7.13/4.74 vs 7.97/7.32,
  contended; dispatch bench rides the same route).

Parked remainder: prefill last-chunk fused argmax site
(once/prompt), ab scratch RSS diet (~4.6MB aggregate),
dual-write quantize (kill rule: not chased), quiet/Actions
paired rerun. Candidate only — NO promotion.
