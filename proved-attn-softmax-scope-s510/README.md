# s510 Proved attn softmax crate scope [VM static]

Scope (disjoint from s509 q8k, s511 tokenizer, s512 loader,
s513 sampler): what a proved attention-softmax crate would
cover, whether it can be machine-checked with the current
Rattle proved-crate pattern, and the smallest honest slice.
Audit only: no engine/proof/CI change, no contract weakened,
no promotion, no downloads. Builds on proof-softmax (s176,
engine-v17 era) and s498 (online softmax parked); re-audits
against shipped engine-v19-kvauto.

## Hypotheses
Written before the audit (Jon rule 12):
- H1: Shipped engine-v19-kvauto has >=6 inlined attn softmax
  sites (decode/prefill x f32/f16 KV, GQA pair), still with
  `-1e6` sentinel max-init and no NaN/denom guard — so s176
  extremes table (silent NaN on all-`-inf`/NaN/+inf/very
  negative) still applies to shipped code, not just v17.
- H2: Zero of the 5 proved crates (matvec, matvec-q6, q4k-asm,
  q4k-block, q6k-block) proves any f32/exp property: specs are
  integer (nat/int lists), f32 epilogues trusted/unproved.
  q8k-quantize likewise integer, not yet proved/CI-listed.
- H3: Softmax coverage in CI is tested-not-proved only:
  proof-softmax/harness.py in python job; no softmax crate in
  proved job / tools/check_proved_ci.py list.
- H4: s176 blockers still hold: (a) no f32-slice spec/proof
  harness pattern in crates/, (b) exp monotonicity A2 not
  implied by core Near32 spec, (c) inlined sites uncovered by
  a standalone proved kernel without engine refactor. Hence
  full bounds+sum+order machine proof is NOT scopable as a
  drop-in crate today; at most a conditional/spec-sketch +
  property-harness crate, or integer/fixed-point surrogate
  that does not describe shipped f32 code.
- H5: Smallest valuable next slice is therefore not a new
  proved crate but: extract ONE shared attn-softmax fn in a
  candidate engine (bit-identical gate) + denom/NaN guard
  decision + spec sketch pinned to that fn, OR park proved
  softmax until f32 spec harness exists. A standalone proved
  softmax nobody calls = proof theatre, recommend NO-GO.
- H6: Online/block softmax is out of scope: s498 parked it
  (0.71-0.96x shipped), so crate scope targets shipped
  3-phase form only; proving online form proves dead code.

## Findings [VM static]
- Shipped sites (engine-v19-kvauto/engine.rt): 8 named attn
  fns with inlined softmax — attn_decode_pair:2920,
  attn_decode_simd:3105, attn_head_prefill_simd:3224,
  attn_prefill_pair:3324, and _f16 copies :3559/:3744/:3863/
  :3963 — plus 2 scalar-fallback bodies in main (:7664
  prefill, :7868 decode; attn_mode==2 or d!=128). 14 attn
  denom guards total (pair fns guard both heads), 20 `.exp()`
  incl. sampler x2 (s513's scope, excluded here).
- Sentinel `-1000000.0f32` mx-init remains at every attn site,
  BUT s176's recommended guard landed: guard_denom:1119
  (`!(denom>0) || denom*0!=0 -> fail`) called at all 14 attn
  sites + sampler. So extremes policy changed since v17:
  all-`-inf`/NaN/+inf/sentinel-underflow now fail loud, not
  silent NaN. s176 PROOF.md §5 table is stale for shipped.
- Proved crates: specs vocabulary is List ℤ/ℕ only (grep of
  crates/*/specs/*.antt: AllQ8/BsumsOf/dot/... integer; the
  only `List f32` is a comment in q8k-quantize). matvec*
  f32 epilogue is `#[unconfined]` trusted (src/main.rt:264,
  specs/Lib.antt:139 "not in AnTT"). q8k-quantize: no
  BUILD.bazel/proofs, deliberately absent from proved CI
  (s445 parked). No crate states exp/softmax anything.
- CI: check_proved_ci.py CRATES = 5 integer crates, no
  softmax. Softmax = tested only: ci.yml:118 harness.py
  (1054 cases PASS rerun here [VM]), :180-184 full props.
  GAP: harness.py needles pin engine-v17/engine.rt only
  (:19-20) — shipped v19-kvauto sentinel+guard_denom sites
  are NOT needle-checked; a guard removal in shipped engine
  would not trip CI. Cheapest real coverage win found.
- Blockers (s176 §6 + proof-f32 s238, rechecked): f32 lemmas
  L1-L4 are paper+property-tested, NOT machine-checked;
  L5 exp monotonicity A2 is an upstream core ask (Near32
  does not imply it). No f32-slice spec harness in crates/.
  Inlined x10 bodies: standalone kernel covers none of them
  without extraction refactor of shipped attn (perf-critical
  pair fns; s498 showed attn form is register-sensitive).

## Scope verdict: NO-GO for a proved crate now; scoped tiers
- Tier 0 (do next, cheap, real): repoint/extend
  proof-softmax/harness.py needles to engine-v19-kvauto
  (sentinel + guard_denom at 14 sites), update s176 §5
  extremes table for guard. Tested-not-proved, honest label.
  Gate: harness PASS + mutation (delete one guard call in a
  /tmp copy) FAILS harness.
- Tier 1 (only if Jon wants extraction): candidate engine
  extracting one shared softmax_exp_denom(scores,probs)->denom
  used by all 10 bodies, bit-identical gen_sha + paired
  [VM t1] attn-neutral gate. This is the prerequisite for any
  future proof covering shipped code; risk = pair-fn register
  pressure (s498), so gate hard, no promotion without Jon.
- Tier 2 (blocked upstream): machine-checked crate
  crates/softmax-proved stating bounds 0<=p<=1, sum bound
  gamma_{n-1}/(1-gamma)+u, order preservation — needs f32
  spec harness (s238 lemmas formalised) + A2 core lemma +
  Tier 1 extraction. Until then any "proved softmax" crate
  would prove a surrogate (integer/fixed-point or uncalled
  kernel) — proof theatre, do not build.
- Out of scope: online/block softmax (s498 parked
  0.71-0.96x), sampler softmax (s513), RMSNorm (separate).

## Hypotheses checked
| # | predicted | measured [VM static] | verdict |
|---|---|---|---|
| H1 | >=6 sites, sentinel, no guard, silent NaN | 10 bodies/14 guards, sentinel yes, guard_denom at all sites -> fail-loud | partly failed (guard landed; s176 §5 stale) |
| H2 | 0/5 proved crates f32/exp; integer specs, trusted epilogue | List ℤ/ℕ only; epilogue #[unconfined] trusted; q8k unproved | held |
| H3 | CI tested-only, no proved softmax | ci.yml:118/:184 tested; CRATES=5 integer; harness 1054 PASS | held (+v17-needle gap found) |
| H4 | s176 blockers hold, no drop-in machine proof | s238 paper-only, A2 upstream ask, no f32 harness, x10 inlined | held |
| H5 | standalone crate = theatre; extraction+guard first | guard already done; extraction is Tier 1 prerequisite | held, refined |
| H6 | online out of scope (s498 parked) | shipped 3-phase only in scope | held |
Changes: none to engine/proof/CI. Follow-ups: Tier 0 needle
fix (small row), Tier 1 only on Jon go, Tier 2 upstream-blocked.
