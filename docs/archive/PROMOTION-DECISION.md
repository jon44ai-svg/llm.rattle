# Promotion decision packet — final4 (s295, s308, s331, s344, 2026-12-27)

One decision for Jon. Shipped engine stays **engine-v17** until
he says promote. Evidence: `docs/ADOPTION-2026-12-27.md`,
`docs/RELEASE-v19-candidate.md`, `docs/PROMOTION-CHECKLIST.md`,
`archive/bench-quiet/runs-2026-12-27-attempt5.md`,
`archive/bench-quiet/runs-2026-12-27-attempt6.md` (s296),
`archive/bench-quiet/runs-2026-12-27-attempt8.md` (s332).

## What changed since the s257 ask

- **Quiet gate ran (s272, attempt 5, exit 0) [VM t1]** — first
  complete quiet paired run. v17 pp 47.86 / dec 23.00 tok/s;
  combine-strict `--kv f32` paired pp **1.012** / dec **1.033**
  (ranges straddle 1.0: no regression, gain unsettled — the
  checklist min ≥0.998 sub-criterion is not met on noise, median
  criterion is); `--kv f16` dec **0.991** short-ctx neutrality,
  half KV bytes exact. gen_sha gates PASS both modes.
- **Sampler priced on the candidate (s274) [VM t1]**: temp decode
  paired **1.76–1.79×** vs v17, seeded-identical, controls ~1.02.
- **QA on the candidate (s267) [VM t1]**: 28/30, gen-id agreement
  707/707 = 100% vs v17. Score byte-identical both modes.
- **`kv16_load` inf/NaN + opt-key strictness closed (s276/s277)**
  in `archive/engine-v19-optstrict-kvguard/`: identity exact both modes
  load-threads 1/2/4, 17 probe flips (6 duplicate/overlap + 11
  opt/semantic), transforms 28/28.
- **Optstrict quiet-priced (s296, attempt 6, exit 0) [VM t1]**:
  v17 pp 47.97 / dec 22.79 tok/s; optstrict `--kv f32` paired
  pp **1.008** [0.974, 1.041] / dec **1.033** [0.997, 1.067] —
  no regression, gain unsettled (same read as combinef32 s272);
  `--kv f16` paired pp **0.928** / dec **0.954** — short-ctx
  f16 cost is real this run, worse than combinef16 dec 0.991
  (s272), so f16 default-on at short ctx is **not supported**;
  f16 stays opt-in / long-ctx memory case. gen_sha PASS both
  modes. Sampler on optstrict (s297) [VM t1]: seeded-identical,
  temp paired **1.79–1.82×**. Parload2 load (s298): paired
  t1 0.888 / t2 **0.547** / t4 0.779, warm-cache, cold owed.
- CI checks re-audited (s293): all `tools/check_*.py` PASS and
  wired; docs links 0 broken (s294 gate).
- **Shape-policy + kv-auto successors (s299/s314) [VM t1]**:
  `archive/engine-v19-shapepolicy/` (quantized `ne0 % 256` enforced,
  21 probe flips, QA 28/30 identical v17 s315, ppl spot
  byte-identical s316) and `engine-v19-kvauto/` (opt-in
  `--kv auto` T=4096 s301-B, exact boundary cap4095/4096/4097
  tiny probe, real auto == f32 pin, default unchanged).
  Identity exact both modes. **Kvauto now quiet-priced**
  (s332, attempt 8, exit 0, 7 rounds) [VM t1]: v17 pp 47.95 /
  dec 22.75 tok/s; kvauto (`--kv auto`, cap<T4096 -> f32)
  paired pp **1.014** [0.988, 1.139] / dec **1.040**
  [1.008, 1.076]; kvautof16 pp **0.941** / dec **0.960**
  [0.922, 1.024]; gen_sha PASS both modes. Read: no f32/auto
  regression and this run's decode range clears 1.0, but one
  quiet run still does not settle a general greedy speedup;
  short-ctx f16 cost held. Load medians t1 0.909 / t2 0.719 /
  t4 0.858 with wide warm-cache ranges. Promoting kvauto
  instead of B subsumes shapepolicy+optstrict and settles
  `--kv auto` at T=4096 opt-in — Jon's call, not assumed.
- **Foreign VNNI decode gate-2 quiet (s329) [VM t1]**: paired
  c_matvec **0.694/0.690**, tight ranges, exact; ~1.45x matvec
  (~0.74 step ceiling), below s302 in-process 0.606. Separate
  trust decision (docs/DISPATCH-FOREIGN-TRUST.md), not part of
  promotion A/B; do not bundle the two decisions.
- Proof harnesses in CI: repack (s306), softmax (s318),
  rmsnorm (s330) — tested, not proved; s175 proof itself
  still unmerged/unverified.

## Options

- **A. Promote `archive/engine-v19-full-combine-strict/` now** (default
  `--kv f32`). Quiet-proven neutrality-to-small-gain, temp
  1.76–1.79×, i16 wrap fixed, guards/strict/score/parload2 in.
  Leaves opt-key drift + kv16 inf/NaN as follow-ups.
- **B. Promote `archive/engine-v19-optstrict-kvguard/` now** (default
  `--kv f32`). Quiet rerun done (s296): f32 no regression,
  strictest loader + kv16 guard included, temp 1.79–1.82×.
  Dominates A on loader/KV safety at no measured f32 cost.
- **B+. Promote `engine-v19-kvauto/` now** (default remains
  f32; `--kv auto` opt-in T=4096). Quiet-priced s332 above,
  identity/QA/ppl/sampler exact or retained, and subsumes B +
  shapepolicy. **Recommended if Jon accepts opt-in auto
  T=4096**; otherwise B is the recommendation. The remaining
  choice is policy, not missing quiet evidence.
- **C. Minimal-stack** (`archive/engine-v19-topk/`): smallest diff,
  forfeits guards/strict/parload2/score.
- `--kv auto`: implemented and quiet-priced opt-in T=4096 in
  kvauto (s314/s332) if Jon promotes B+; on A/B it stays a
  later choice. f16 opt-in either way; short-ctx cost held
  s332. Long-ctx f16 speed still unresolved (s273/s290/s328/
  s336 memory-blocked no-runs); memory halving exact.

## On promote (A, B, or B+)

Follow `docs/PROMOTION-CHECKLIST.md` §2–3: notebook rule-11
default flip + reference numbers same PR, docs pointers, kanban
evidence note, post-merge Paris/gen_sha verify [VM t1], Colab
notebook executed once. Rollback: point back to `engine-v17/`
(prefer topk form if regression forces it; plain v17 re-exposes
the i16 wrap).

## Final ask (s357, 2026-12-27)

Final-tree identity re-confirmed since final4 [VM t1]:
QA 28/30 identical to v17 (s350), ppl byte-identical
f32/f16/auto (s351), sampler seeded-identical temp
1.742–1.883x, top end contention-flattered (s352); CI
gates complete (s353/s354). No evidence gap remains for
the default f32 path; the open items are policy, not
measurement.

**Jon, pick one:**

1. **B+ (recommended):** promote `engine-v19-kvauto/`,
   default `--kv f32`, accepting opt-in `--kv auto`
   T=4096. Quiet dec 1.040 [1.008, 1.076] [VM t1] (s332).
2. **B:** promote `archive/engine-v19-optstrict-kvguard/` if
   `--kv auto` policy is not accepted yet; defer auto.
3. **Hold / minimal-stack (C):** keep v17 shipped or
   promote topk only, accepting the i16-wrap/guard/
   strictness exposure plain v17 retains.

Execution is pointer-flip only per
`docs/PROMOTION-EXECUTION.md` (s335), notebook rule-11
flip in same PR, post-merge verify, Colab run once.
Not bundled: foreign VNNI trust, upstream filing,
long-ctx f16 speed — separate decisions. Nothing is
promoted until Jon answers; shipped remains v17.
