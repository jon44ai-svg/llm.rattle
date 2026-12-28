# s509 — Proved q8k quantize lemmas (lemma map + staged integer proofs)

Scope (disjoint): this dir only. Read-only over
`crates/q8k-quantize/` (specs/src/harness/PROOF-GOALS), the proved
consumers' specs/proofs (`crates/q4k-block`, `q6k-block`,
`matvec-proved`, `matvec-q6-proved`), `proof-q8quant/`,
`proof-f32/`, CI + `tools/check_proved_ci.py`. No contract, spec,
axiom, CI gate, or engine body is weakened or edited; no lower
clamp, no widened HypothesisH, no invented float model. No
downloads, no promotion. [VM static + stdlib python]

Question: which lemmas of the target contract
(`length x = 256 × HypothesisH x` ensures `AllQ8 qs × BsumsOf qs
bsums`, crates/q8k-quantize/README.md) are already machine-proved
somewhere in-repo in identical vocabulary, which are missing, and
can the integer half be staged as a `proofs/Lib.antt` draft that
is a verbatim transplant of proved lemmas (not new proof search)?

## Hypotheses

Registered before any check ran (CLAUDE rule 12).

- H1 (vocabulary identity): `at_q`, `Within`, `AllQ8`,
  `qsum_from`, `BsumsOf` definitions in
  `crates/q8k-quantize/specs/Lib.antt` are byte-identical
  (definition lines, comments excluded) to those in
  `crates/q4k-block/specs/Lib.antt`, so q4k-block integer lemmas
  transplant with only the import path changed
  (`Rattle.q4k_block.specs` -> `Rattle.q8k_quantize.specs`, the
  hyphen->underscore convention of every proved crate).
- H2 (integer half already proved): every integer lemma the
  qs/bsums assembly needs except BsumsOf *construction* and the
  array-form/cast steps already exists `pub` and hole-free in
  `crates/q4k-block/proofs/Lib.antt`: `all-q8-replicate` (zero
  case), `all-q8-set` (qs loop step), `qsum-from-bound`,
  `qsum-from-split`, `bsums-bound` (|bsum| <= 2032, i16 cast
  bound), `within-add`. Expect: all present, no
  axiom/admit/sorry/hole in that file.
- H3 (missing set is exactly the known blockers): no in-repo
  machine proof exists for (a) max-loop invariant, (b)
  `nearest_int` = round-half-even, (c) product bound
  `|p_j| < 127.5` under H, (d) BsumsOf construction / array
  forms, (e) cast no-ops as standalone lemmas; q8k crate has no
  `proofs/`, no `BUILD.bazel`, is absent from the proved CI job,
  and `tools/check_proved_ci.py` actively asserts that absence.
  Expect: confirmed by grep/ls; (b)+(c) remain the s238/upstream
  f32-spec blocker, unchanged since s445.
- H4 (numeric lemma sanity, independent mirror): the paper
  lemmas hold numerically [VM]: `nearest_int` magic ==
  round-half-even on a dense grid over [-128,128] including all
  .5 ties (127.5->128, -127.5->-128 asymmetry included);
  quantize mirror under H (random + boundary amax in
  {0, 2^-121, FLT_MAX, subnormal-adjacent}) always yields
  AllQ8 + exact BsumsOf with |bsum| <= 2032 attained; and a
  counterexample search confirms H is load-bearing: some
  amax < 2^-121 (finite, nonzero) makes `iscale` non-finite or
  breaks AllQ8, so widening H would be a real weakening.
- H5 (harness still green): `python3 crates/q8k-quantize/harness.py`
  passes [VM] (7 s281 vectors), and `tools/check_proved_ci.py`
  passes with q8k excluded — i.e. today's honest state is
  extraction + oracle, not proved, and nothing in this row
  changes that claim.
- H6 (staged draft is transplant, not invention): the
  `proofs-Lib.antt.draft` in this dir consists solely of the H2
  lemmas copied verbatim from q4k-block proofs (bodies unchanged,
  import path + header changed) plus clearly-marked
  statement-only stubs for the H3 missing lemmas with NO proof
  body claimed. It is NOT machine-checked here (no Bazel proved
  staging in this row's disjoint scope, per s445 H5) and must
  not be described as proved until a proved build runs it.

## Lemma map

| Piece (PROOF-GOALS) | Status | Where / blocker |
|---|---|---|
| zero case AllQ8 | proved lemma exists | `all-q8-replicate` q4k-block proofs |
| qs-loop AllQ8 step | proved lemma exists | `all-q8-set` q4k-block proofs |
| \|bsum\| <= 2032 (i16 bound) | proved lemma exists | `qsum-from-bound`+`bsums-bound` |
| bsums 16/32 bridge | proved lemma exists | `qsum-from-split` |
| (a) max-loop invariant | missing, mechanical | needs f32 order/abs spec |
| (b) nearest_int = RHE | missing, novel | f32 add-rounding + to_bits spec (s238) |
| (c) \|p_j\| < 127.5 under H | missing, novel, load-bearing | f32 div/mul rounding spec (s238) |
| (d) BsumsOf construction, array forms | missing, mechanical | list lemmas exist, array forms don't |
| (e) cast no-ops i8/i16 | missing, mechanical | bounds from (b)+(c)/bsums-bound |

`proofs-Lib.antt.draft` stages the six proved integer lemmas as a
verbatim transplant for `crates/q8k-quantize/proofs/Lib.antt`.
It is not machine-checked and proves nothing until a proved
build runs it (activation steps in its header).

## Hypotheses checked

Run: `python3 proved-q8k-lemmas-s509/audit.py` [VM, stdlib],
full output `run.txt`.

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | 5 defs byte-identical q8k vs q4k specs | at_q/Within/AllQ8/qsum_from/BsumsOf all identical=True | held |
| H2 | 6 integer lemmas pub, hole-free in q4k proofs | all 6 pub; axiom/admit/sorry/hole = [] | held |
| H3 | missing = (a)-(e); no proofs/BUILD; CI-excluded, gate asserts it | no proofs/, no BUILD.bazel, q8k absent from proved job, present unproved/python, gate asserts exclusion, src contract only in comments, 0 proved-proofs mention nearest_int/HypothesisH/RHE | held |
| H4 | RHE grid exact; under-H AllQ8/BsumsOf; below-H counterexample | grid n=262145 mismatches=0, ties 128/-128/0/2/0/-2; 1202 trials violations=0 max\|bsum\|=2032; amax=2^-122 => iscale=-inf, q0=-4194304 | held |
| H5 | harness + proved-ci gate pass, q8k excluded | harness PASS 7 vectors; gate PASS 5 crates, q8k excluded | held |
| H6 | draft = verbatim transplant + statement-only missing list | 6/6 lemma blocks byte-present in draft vs q4k source (checked programmatically); header marks NOT proved | held |

Note on H4 first run: unpinned-amax variant gave 25/1202
violations, all 25 with amax < 2^-121 (H violated) at the
2^-121 scale — independent confirmation H is load-bearing, not
a lemma failure. Audit fixed to pin amax=scale; rerun clean.

Changes: none to contracts/specs/CI/engine (disjoint dir only).
Next step (integrator/Jon): when upstream f32 lemmas (s238
draft 06) land, activate draft + (a)/(d)/(e) + BUILD.bazel +
proved-list + gate update in one change; until then q8k stays
honestly unproved and s174 paper + memcmp gates are the record.
Belief updated: integer half is not future proof search — it is
already proved in q4k-block and transplants verbatim; the only
real blocker remains (b)+(c) f32 spec.
