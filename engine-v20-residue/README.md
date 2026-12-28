# engine-v20-residue (SHIPPED s687, promoted 2026-12-28 21:51 IST)

(Row claimed as s676, renumbered s678: s676/s677 were taken by
tu-micros, merged PR #355 while this ran; theirs kept.)

Combined residue candidate: prefilldiet s675 + decodeglue s674
merged onto then-shipped `engine-v20-vnni` (s416).
**Shipped s687** (Jon 2026-12-28 21:51 IST) after s648 speed
PASS [GH Actions t1] + s685 KL PASS (bitwise == v20);
rollback `engine-v20-vnni`. Attn default NOT flipped
(attn-exact 0.47x decode, s685). Foreign-C VNNI decode+prefill
TUs remain **UNPROVED** (oracle/gen_sha gates, not machine
proof); no proof weakened. Notebook synced s687 (rule 11).
Promotion record: `docs/PROMOTION-RESIDUE-S687.md`.

## Composition (disjoint merge, no new transform)

- Prefill half = `engine-v20-prefilldiet/` verbatim: quantize
  once token-major, share act buffers across Q/K/V and gate/up,
  bsums through the TU ABI (`vnni_prefill_matmat_bs`), ActsT
  round-trip deleted on the VNNI prefill path.
- Decode half = `engine-v20-decodeglue/` verbatim: Q8K-direct
  TU matvec (no alloc/copy/bsum-recompute), broadcast acts (no
  ab prep), fused greedy argmax under VNNI decode.
- `engine.rt`: clean 3-way merge (diet base + glue hunks, zero
  conflicts; hunks in disjoint regions). TU files byte-identical
  to their source candidates. Only renames: binary
  `engine_residue`, OUT default `/tmp/residue-combined`.
- Interaction surface: both halves read exact Q8K bsums
  (quantize_block invariant, unchanged); prefill writes shared
  token-major acts, decode reads Q8K acts in place — no shared
  mutable state between the halves. Identity gates below are
  the interaction test.

## Hypotheses

Written and committed before any build/bench run of this
combined candidate. Parent evidence: s675 paired pp128 median
1.0767x [VM t1 contended]; s674 paired decode median
1.1228/1.1590x contended but s673 profile prices glue+prep at
2.21% of decode step, so quiet decode effect ~1.02x.

- H1 identity [VM t1]: BIT-identical — check.py ALL PASS,
  pp128/gen128 gen_sha `6f9867799d6f` in all `--vnni` modes
  (off/auto/prefill/decode/all), f16 auto `4a9dee8c4031`,
  Paris every mode. Why: each half was bit-identical alone and
  the merge is disjoint; only data movement changes.
- H2 prefill [VM t1]: paired interleaved AB/BA pp128
  candidate/shipped-v20-auto median **1.05–1.10x** (quiet-
  expected; s675 measured 1.0767 contended, decode half does
  not touch prefill). Kill line: paired pp <1.02x ⇒ combined
  candidate fails its reason to exist; park, keep halves
  separate.
- H3 decode [VM t1]: paired decode median **1.00–1.05x**
  quiet-expected (s673 glue share 2.21% caps the honest
  effect; contended medians may print higher from alloc/cache
  pressure and are not quotable as magnitude). Kill line:
  paired decode <0.99x sustained ⇒ interaction regression,
  investigate before any packet.
- H4 no interaction regression: pp and decode ratios move
  independently (pp from diet only, decode from glue only);
  load/RSS no regression beyond noise.
- Load gate: loadavg >= 2 at bench time ⇒ paired interleaved
  ratios only, absolutes unquotable; serialize via bench flock
  (`/tmp/llm-rattle-quiet-bench.lock`) if present. Magnitude
  claims still owe a quiet/Actions run regardless.

## Promotion packet — gates still owed

This row does NOT promote. Before Jon could promote
`engine-v20-residue`, still owed:

1. Quiet/Actions fair suite (s648 design): paired interleaved
   vs shipped v20 (and ggml arm per fair-suite design) at
   loadavg1 <= 1.5 sustained or [GH Actions t1] slot — pp and
   decode magnitudes from contended [VM t1] runs are
   direction-only.
2. KL parity vs shipped v20 (logit-distribution gate, not
   just greedy gen_sha identity).
3. Notebook sync (rule 11): Colab worker owns `notebooks/`;
   engine-method change must land there before promotion.
4. Jon's explicit promotion decision (pointer flip only,
   rollback `engine-v20-vnni`).

## Hypotheses checked

Arms: candidate-auto vs shipped-`engine-v20-vnni`-auto,
pp128/gen128, taskset cpu3, gen_sha asserted every run,
serialized via bench flock. Two paired interleaved AB/BA
sessions x9 rounds [VM t1 contended]: session1 loadavg
4.90->0.93 (absolutes ~1/4 quiet: shipped med pp 18.14 /
dec 5.50 tok/s), session2 loadavg 1.02->2.43 (shipped med
pp 50.14 / dec 11.32). Absolutes unquotable; paired medians
direction-only. Full logs: results.txt.

- H1 identity: **held.** check.py ALL PASS [VM t1] —
  gen_sha `6f9867799d6f` all five --vnni modes
  (off/auto/prefill/decode/all), f16 auto `4a9dee8c4031`,
  Paris every mode, tensors=197. TU micro test_bsums.c
  bitwise 28/28 + adversarial 28/28. Build 1,094,960 B,
  same 3 simplify notes. No interaction break: the merged
  halves are bit-identical together, as alone.
- H2 prefill: **direction held, magnitude inconclusive.**
  Paired pp median session1 **1.2072x** (9/9 rounds >1.05,
  range 1.0591-1.7698), session2 **1.1127x** (7/9 >1,
  range 0.7025-2.5581), pooled 18 rounds **1.1662x**,
  16/18 >1.02. Above the 1.05-1.10 quiet-expected band —
  contended alloc/cache pressure plausibly amplifies the
  diet (s675 alone: 1.0767 contended); quiet magnitude
  still owed. Kill line (<1.02) not triggered.
- H3 decode: **inconclusive.** Paired decode median
  session1 **1.1898x** (7/9 >1), session2 **0.9737x**
  (4/9 >1), pooled **1.1563x**, 11/18 >1. Sessions
  straddle the 1.00-1.05 quiet-expected band; steal
  variance exceeds the s673-priced 2.21% glue share.
  Kill line (<0.99 sustained) not triggered — pooled and
  session1 are >1 — but no decode magnitude is claimed.
- H4 interaction: **held on identity, unproven on speed.**
  pp moved as diet-only predicts; decode did not regress
  in pooled median; load_s medians session1 13.20 vs
  15.56 favoured candidate, session2 6.55 vs 6.01 shipped
  (contended, record only).
- Verdict: combined candidate parked for Jon, NO
  promotion. Composition is exact and pp direction is
  consistent across 18 paired rounds; decode magnitude
  and quiet pp magnitude owe the gates above
  (quiet/Actions fair suite s648, KL parity, notebook
  sync to Colab worker).
