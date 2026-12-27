# Promotion decision packet — final (s295, 2026-12-27)

One decision for Jon. Shipped engine stays **engine-v17** until
he says promote. Evidence: `docs/ADOPTION-2026-12-27.md`,
`docs/RELEASE-v19-candidate.md`, `docs/PROMOTION-CHECKLIST.md`,
`bench-quiet/runs-2026-12-27-attempt5.md`.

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
  in `engine-v19-optstrict-kvguard/`: identity exact both modes
  load-threads 1/2/4, 17 probe flips (6 duplicate/overlap + 11
  opt/semantic), transforms 28/28. Its kv16 mask+select cost is
  **not yet quiet-priced** — the one open speed item.
- CI checks re-audited (s293): all `tools/check_*.py` PASS and
  wired; docs links 0 broken (s294 gate).

## Options

- **A. Promote `engine-v19-full-combine-strict/` now** (default
  `--kv f32`). Quiet-proven neutrality-to-small-gain, temp
  1.76–1.79×, i16 wrap fixed, guards/strict/score/parload2 in.
  Leaves opt-key drift + kv16 inf/NaN as follow-ups.
- **B. Promote `engine-v19-optstrict-kvguard/` after one quiet
  rerun** targeting it both modes (~15 min quiet window).
  Strictest loader + kv16 guard included; only risk priced by
  that rerun. **Recommended if the quiet window is cheap.**
- **C. Minimal-stack** (`engine-v19-topk/`): smallest diff,
  forfeits guards/strict/parload2/score.
- `--kv auto` threshold: set now (state ctx) or later; f16 stays
  opt-in either way. Long-ctx f16 speed still unresolved
  (s273 memory-blocked no-run); memory halving is exact.

## On promote (either A or B)

Follow `docs/PROMOTION-CHECKLIST.md` §2–3: notebook rule-11
default flip + reference numbers same PR, docs pointers, kanban
evidence note, post-merge Paris/gen_sha verify [VM t1], Colab
notebook executed once. Rollback: point back to `engine-v17/`
(prefer topk form if regression forces it; plain v17 re-exposes
the i16 wrap).
