# Qwen4 tier C10 (s853): proved kernel attempt + release prep + ARM spike (local legs)

Plan: `docs/qwen4-tier-c5-c10-plan.md` C10. Local only: NO pod
spend, foreign-C route not taken, shipped engine untouched, no
promotion, publish parked for Jon. Three scoped legs:

1. Tier-D proof attempt, one kernel: Q8_0 block dot (32 x i8*i8,
   the Q8_0/Q8-activation inner product) as a new proved-mode
   crate `crates/q8-dot-proved/` (spec sum + tight bound
   |dot| <= 32*128*128, loop invariant), built with the vendored
   OpenRattle proved tarball (pin f7dca19eebf4, sha-pinned in
   `tools/fetch_openrattle.sh`). Honest partial if the proved
   build does not close: crate stays labelled not-yet-proved and
   out of the proved CI list; tested-not-proved gate still runs.
2. Reproducible release package prep: manifest (main sha,
   compiler pin, vendored asset pins, candidate file inventory
   with sizes) + deterministic tar build script + sha256.
   Prepare only; publishing a release asset is Jon's decision.
3. ARM/realme feasibility spike, synthetic: NEON SDOT shape
   analysis, shelf/RAM math for the 12 GB realme (Dimensity
   7050, SDOT present, no FEAT_I8MM), sustained tok/s ceiling
   from LPDDR4X bandwidth, Termux build script dry-run.
   No phone claim; numbers are a model, labelled as such.

## Hypotheses

- H1 (proof): a scalar Rattle Q8_0 block dot with spec-sum
  ensures + bound ensures closes in proved mode (vendored
  tarball, bazel dispatch job) with default tactic + small
  ruleset, because the loop invariant is a direct partial-sum
  statement and i32 overflow is impossible by the bound.
  Kill/park per plan: if proof effort blows up on this first
  kernel, document tested-not-proved and park; do not weaken
  contracts, add axioms, or leave a red proved CI list.
- H2 (tested equivalence): the same dot in Python matches an
  exact integer oracle on extremes + seeded random blocks, and
  the bound is tight (attained at all -128 x -128) and never
  exceeded; unproved Rattle build of the crate (vendored
  compiler) runs and matches the oracle.
- H3 (release prep): deterministic tar (sorted names, zeroed
  mtime/uid/gid, fixed mode) over a fixed file inventory
  reproduces byte-identical sha256 across runs and directory
  mtimes; manifest pins suffice to rebuild/verify without
  network beyond the vendored assets.
- H4 (ARM math): on 12 GB with ~8-9 GB usable (assumption,
  labelled), resident 2.17 GB + KV/state leaves a shelf of
  roughly 5-6 GB of the 18.12 GB expert shelf (f~0.3), so
  expert-miss traffic per token keeps sustained decode in
  low single digits tok/s at LPDDR4X/UFS bandwidths: above
  the plan kill line (<2 tok/s park) only marginally or not
  at all, and nowhere near 30 tok/s faithful. NEON SDOT
  compute is not the binding constraint; bytes are.
- H5 (Termux dry-run): build script validates environment and
  prints the exact command sequence in dry-run without
  touching the phone; every missing prerequisite is a named
  reject, not a silent fallback.

## Hypotheses checked

(Filled after the runs; never edit Hypotheses above.)

- H1 HELD: proved bazel dispatch 53075170976 [GH Actions]
  success, all 8 targets incl. //examples/q8-dot-proved:
  q8_dot_proved; proved binary ran + oracle exact in-job.
  q8_block_dot ensures == spec sum is proved, and the tight
  bound lemma (positive part <=16384n, negative <=16256n,
  |dot|<=524288 at n=32) is proved Antt. Rounds: 7 errors
  (crate-wide total vs println main) -> 5 (IsSmall/InRange
  conversions) -> 2 (omega sign-exclusivity, fixed by
  prod_bound constructor cases) -> green. No contract
  weakened, no axioms. Scope honesty: one scalar block dot,
  not a full Q8_0 matvec row (scales/epilogue outside, as
  matvec-proved), not delta-net/shelf/tokenizer proofs;
  proof coverage of hot-path MACs remains partial.
- H2 HELD: Python dot bound 524288 on 20k seeded blocks, tight
  at all -128x-128, bound_neg -520192; unproved Rattle build
  (vendored compiler f7dca19) + oracle 4/4 exact locally
  [VM EPYC-9D64] and in CI unproved job (dispatch 53069025296).
  `check_c10.py` ALL PASS (18 checks).
- H3 HELD (prep only): deterministic tar over the 57-file
  manifest inventory reproduces identical sha256 across runs
  and mtimes on the synthetic fixture; manifest pins base main
  98df755, compiler f7dca19, vendored proved/library/compiler
  sha256s. Real package not built from a full checkout here and
  NOT published: publish + promotion are Jon decisions.
- H4 HELD as model: 12 GB phone, assumed 8.5 GB usable, ctx 8k
  KV 1.51 GB leaves shelf 4.32 GB (f=0.238 of 18.12 GB), miss
  ~435 MB/tok, decode model 1.75 tok/s @UFS 1 GB/s to
  2.83 @2 GB/s: straddles the plan kill line (<2 park), far
  from 30 faithful. ctx 32k KV 6.04 GB does not fit usable RAM
  at all (phone ctx ceiling ~8k). NEON SDOT ~83 GMAC/s/core
  A78 (2-pipe assumption), ~36 ms/core/tok compute: bytes bind,
  not compute. No phone measured; usable-RAM and UFS inputs are
  labelled assumptions, sensitivity in `arm_spike.py`/`results.txt`.
  Verdict: faithful phone port marginal-at-best; qwen4-phone
  surgery route stays the phone path unless Jon wants a
  measured UFS/usable-RAM spike on device.
- H5 HELD: `termux_build.sh` dry-run prints sequence, real run
  without model dir named-rejects `missing_model_dir`; missing
  clang/python named rejects. Nothing built on phone.

## C5-C10 final summary (local legs; blocked legs parked)

| wave | row | local done | blocked leg (Jon decision) |
|---|---|---|---|
| C5 correctness | s848 | tokenizer Paris ids==ggml + 10k roundtrip, synthetic KL by class <1e-6, determinism bitwise, s736 closed | pod KL-by-class vs ggml + tokenizer differential, cap ~$0.30-0.60 |
| C6 long ctx | s849 | selection chunked==brute 8k/32k/128k, needle, delta drift flat, mem model | pod needle/ppl/QSA overlap vs ggml, cap ~$0.60-1.50 |
| C7 3450U | s850 | sizing/shelf, RSS cap reject, Jon-run package dry-run 22/22 | Jon-run bench ~10min hands-on + 30-75min wall |
| C8 quants/qwen35 | s851 | IQ dequant bitwise vs ggml oracle 27/27, IQ4_XS dispatch, requant killed, qwen35 validator, manifests M1-M4 | per-model manifest approval + pod cap ~$0.60-1.20 |
| C9 serving | s852 | prefix-cache bitwise, batching identity, speculative exact verify, acceptance synthetic low, check 76/76 | pod real acceptance + aggregate vs ggml, cap ~$0.60-1.20 |
| C10 proved/release/ARM | s853 | see H1-H5 above | publish/promotion Jon; phone measured spike Jon; pod ~$0.50-1.00 plan leg not taken |

No pod spend in C5-C10 local legs; shipped engine untouched;
no promotion. Caps above are per-leg Jon decisions, none taken.
