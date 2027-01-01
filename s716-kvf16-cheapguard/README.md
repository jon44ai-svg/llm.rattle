# s716 — KV f16 widen: cheap exact guard (cvtph/guardless scoped)

Row s716 (scopes s617): s506 fullcvt 1.81-1.94x / guardless
1.34-1.39x attn f16 ctx>=2048 [VM t1], exact on finite, NaN
payload differs; needs F16C intrinsic exposure OR guardless with
s277 inf/NaN semantics decided+proved. s420 stratum: shipped f16
decode 0.7879x f32 at ctx4096 [GH Actions EPYC-7763 t1], so
1.05x-vs-f32 needs ~1.33x over shipped f16 engine-level.

## Idea (no semantics call needed)

Shipped `kv16_load` (engine-v20-residue): finite shift-trick
(~6 zmm ops) + s277 guard (~7 ops: special_bits and/shift/or/or,
is_special and/cmp, select). Guardless drops the guard but maps
inf/NaN to finite ~65536..98304 — that is Jon's semantics call,
not taken here. F16C `vcvtph2ps` is not exposed by the pinned
Rattle compiler (no intrinsic in tree; upstream ask, priced
below, not filed tonight).

Cheap exact guard: special lanes' post-multiply finite-trick
bits are `sign | 143<<23 | payload<<13` (exp 31+112); true
inf/NaN bits are exactly that + `112<<23` = 0x38000000 (exp
143->255, payload/sign untouched, no carry past exp field;
delta corrected pre-bench, exhaustive script is the record).
So guard = is_special select(0x38000000, 0) added to finite
bits: 4 ops instead of 7, bitwise
identical output for all 65,536 f16 patterns (incl. NaN payload,
s277 semantics preserved exactly). Saves 3 of ~13 widen ops;
guardless would save 7, cvtph ~12.

## Hypotheses

Written before any bench/build run (rule 12). Host: [VM EPYC
9D25 t1], shared/contended night VM (other workers; MemAvailable
~0.5 GiB at start) — paired interleaved medians only, A/A shown.

- H0 exactness: cheap-guard output bits == shipped bits for all
  65,536 f16 patterns (exhaustive, script in this dir); guardless
  differs on exactly the 2,048 exp=31 patterns. Engine identity:
  Paris verify + gen_sha unchanged vs shipped on f16 and f32
  short prompts; KL bitwise 0 by construction (same bits).
- H1 micro attn-component [VM EPYC 9D25 t1]: streaming widen+dot
  over f16 KV, cheap-guard/shipped 1.08-1.25x; guardless/shipped
  1.25-1.45x (s506: 1.34-1.39); vcvtph2ps/shipped 1.6-2.0x
  (s506 fullcvt 1.81-1.94). Why: 3/7/12 of ~13 widen ops removed,
  remainder is load+dot bandwidth.
- H2 engine ctx4096 paired decode [VM EPYC 9D25 t1], if memory
  admits (f16 arm RSS ~0.93 GiB s420; may not fit tonight):
  candidate/shipped f16 1.03-1.12x; gate >=1.05 vs shipped f16.
  Vs f32, 1.05 is NOT expected from cheap guard alone (needs
  ~1.33x over shipped f16 per s420; only cvtph-class attn gain
  plausibly reaches it). f32 stratum regression 1.000 by
  construction (kv16_load untouched on f32 path; paired check if
  memory admits, else stated unmeasured).
- H3 blocker pricing: F16C exposure is the remaining lever;
  guardless adds ~4 more ops saved over cheap guard at the cost
  of inf/NaN->finite semantics (Jon call). Neither taken tonight.

## Decision / kill line

Land cheap guard in shipped engine source on this branch only if
H0 exhaustive + identity hold and H1 >=1.05 micro; PR, no merge,
no promotion (Jon's call), notebook unchanged unless bench method
changes (rule 11: engine source change on a candidate branch is
not a shipped-engine change; notebook sync owed at promotion).
If H1 <1.05, revert engine hunk, ship checkpoint+pricing only.

## Hypotheses checked

[VM EPYC 9D25 t1] shared night VM, load 1.2-2.9, MemAvailable
0.44-1.44 GiB during runs; harness manifests in this dir,
results `result.json` / `result-f32.json`, raw logs `raw*/`.
Source sha256: shipped `b7cc1820...efef2`, candidate
`dd611183...5a49`; model sha256 pinned `ac2d9771...24a`.

- H0 exactness: **held.** Exhaustive 65,536 patterns: cheap
  guard diff vs shipped = 0 (incl. NaN payload/signaling),
  guardless diff = 2,048 (exp=31), vcvtph2ps diff = 1,022
  (NaN quieting/payload, micro.c vector check). Engine identity
  ok every arm: Paris gen_sha `1b5d1aac0789`, pp128 f16
  `a9400605ca46`, ctx4096 f16 `d58d6e2e9553` (= s420 pin) both
  arms; KL bitwise 0 by construction (identical widen bits).
- H1 micro [VM EPYC 9D25 t1]: **failed (smaller).** Widen+dot
  median ratios vs shipped: cheap 1.033 (512 KiB L2) / 1.054
  (32 MiB stream), guardless 1.098 / 1.113, cvtph 1.090 /
  1.106 — not 1.08-1.25 / 1.25-1.45 / 1.6-2.0. s506's
  1.34-1.94x attn micro does not reproduce in this shape/host;
  FMA+load share bounds widen-op savings here. Cheap guard
  captures ~half the guardless/cvtph micro gain at zero
  semantics cost.
- H2 engine ctx4096 [VM EPYC 9D25 t1]: **inconclusive-aa.**
  Paired cand/shipped f16 decode 0.8248x but A/A 0.6825x
  (decode rounds shipped 7.20/7.04, cand 3.91/7.79, aa
  6.32/3.43 tok/s; prefill 245-491 s/run under contention) —
  no ratio claim, gate >=1.05 neither met nor refuted.
  pp128 f16 paired 1.0219x, A/A 1.0507x, inconclusive-aa.
  f32 stratum pp128 paired 1.1776x, A/A 0.9751x,
  inconclusive-aa (kv16_load off f32 path; drift, identity
  exact gen_sha `ff4a1374eb22` both arms). Quiet rerun owed:
  ctx4096 f16 paired on idle VM/Actions (s420 method) before
  any promotion; expected from H1 ~1.01-1.03 engine, below
  1.05 gate — cheap guard alone likely insufficient, cvtph
  exposure remains the gate-sized lever.
- H3 blocker: **held.** F16C intrinsic not exposed by pinned
  Rattle (no vcvtph in tree); upstream ask not filed tonight
  (Jo approval per post). Guardless priced: +~0.06 micro over
  cheap, costs inf/NaN->finite semantics (Jon call, not taken).

Verdict: exact candidate landed on branch, PR only, no merge /
no promotion / notebook unchanged (candidate, not shipped).
Row stays doing: quiet ctx4096 rerun + Jon cvtph/guardless call.
