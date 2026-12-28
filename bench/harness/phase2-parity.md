# Phase 2 — reference migration parity (s691)

Jon approved Phase 2 only, 2026-12-28 23:31 IST. Re-express
`bench-s648/` and `bench-fair6/` as harness manifests; re-run one
suite [VM t1]; harness verdict must match the hand-rolled one.
Old `run.py` files and historical results stay untouched as evidence.

## Hypotheses

Written before the re-run (rule 12).

- H1 (estimate): plan estimate 60–90 min. Revised prediction
  **30–45 min**: Phases 0–1 landed ~3–4x under estimate (reference
  implementation removed design risk), but Phase 2 has fixed costs
  that don't shrink — two engine builds and a 40-run parity suite
  on a contended VM (loadavg ~3.9 at claim time).
- H2 (manifest fidelity): both suites expressible as manifests with
  exact original pins, after minimal harness extensions the suites
  force: per-metric shapes (pp+tg from one invocation), `{ids}`
  placeholder (ids CSV), gen_sha computed from `gen` lines (engines
  don't print it), Paris verify command, per-shape gate, gated vs
  info targets, rotated round order. No threshold changes.
- H3 (parity, fair6 re-run [VM t1]): see criteria below — identity
  exact, gate verdicts same, paired medians within stated bands.
  fair6 is the re-run suite because it is the [VM t1] original;
  s648's original stratum is [GH Actions t1] and cross-machine
  ratio comparison is refused by design. fair6 had no A/A control;
  its noise band is taken from its own paired spreads (A/B paired
  pp range 0.931–1.034, tg 0.966–1.058; A/C tg paired range
  0.708–0.835), so bands below are ~half the observed spread.

## Parity criteria (pre-registered, no post-hoc tuning)

Re-run: `bench-fair6/manifest.json` via harness, [VM t1], pp128
gen128, 5 rounds, warmup 0 (as original), taskset -c 3.
Harness adds a ggml A/A control the original lacked (deviation,
recorded; it does not enter the original ratios).

Parity PASS iff all hold:
1. Identity: A and B gen_sha `6f9867799d6f` every run, Paris verify
   true both — same as original H1.
2. A/B paired medians within ±0.03 of original (pp 0.9952,
   tg 0.9958) and inside original H3 band 0.97–1.03.
3. A/C paired medians within ±0.05 of original (pp 0.5382,
   tg 0.7734) and inside original H5 bands (pp 0.47–0.60,
   tg 0.68–0.84).
4. A/A (new) median within 0.98–1.02, else session inconclusive
   and parity is not claimed either way.
Absolutes are not parity criteria (VM steal; original H6 failed
on load too). If parity fails, it is reported as a finding;
thresholds are not tuned after seeing numbers.

## Hypotheses checked

Two harness sessions [VM t1], both identity-exact, both
speed-inconclusive under VM contention (other agents indexing/
building/downloading; absolutes 4-6x slower than original fair6).
Results: `bench-fair6/harness-result-inconclusive-load.json`
(loadavg 11.91->7.67, 25m40s) and
`bench-fair6/harness-result-inconclusive-load2.json`
(loadavg 1.42->3.63, rising mid-run, 24m09s).

| criterion | original | session 1 | session 2 | verdict |
|---|---|---|---|---|
| 1 identity gen_sha+Paris | 6f9867799d6f, Paris | exact, Paris | exact, Paris | held both |
| 2 A/B pp / tg (±0.03 of 0.9952/0.9958) | 0.9952/0.9958 | 0.8733/0.8562 | 1.0316/1.1150 | failed both (noise) |
| 3 A/C pp / tg (±0.05 of 0.5382/0.7734) | 0.5382/0.7734 | 0.5100/0.6355 | 0.5253/0.9034 | pp held both, tg failed both |
| 4 A/A 0.98-1.02 | n/a | 1.0267/1.0035 | 1.1388/1.1722 | failed: inconclusive |

- H1 estimate: ~59 min wall vs revised 30-45 (plan 60-90: inside).
  Bench waits under contention ate the margin; code/manifests
  took ~20 min. Lesson: VM bench wall-time is load-dominated;
  estimate it separately from code time.
- H2 held: both manifests validate/render with exact pins;
  extensions listed in harness README; 11/11 unit tests.
  A binary rebuilt sha-identical to original pin
  (c2a52b29...); B rebuilt from archive/engine-v19 differs from
  original pin (0194b198... vs 394f46fc..., transform.py path
  broken post-archive-move, committed engine.rt used) — identity
  gen_sha still exact, so B numerics unchanged.
- H3 parity: **inconclusive, not claimed.** Criterion 4 failed
  in both sessions, so per pre-registration speed parity is
  neither passed nor failed; identity/mechanics parity (parse,
  gen_sha, Paris, interleaving, paired math, A/A detection of
  noise itself) is demonstrated. A/C pp landed within band in
  both sessions despite load. Quiet-window re-run owed; filed
  as a follow-up kanban row. No thresholds were tuned.
