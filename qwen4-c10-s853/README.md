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
