# Phase 3 — CI rewire to bench/harness (s712)

Jon approved Phase 3 for 01:00 IST 2026-12-29 ("Approve 3 for 1am",
00:39 IST). Scope: `.github/workflows/bench.yml`, `bench-s648.yml`,
`runpod-bench.yml` call `bench/harness/harness.py` with committed
manifests; results uploaded as artifacts + a committed summary.
Fences: no Phase 4 (agent-tools publish), no Phase 5 (archive move),
no engine/kernel/proof/shipped changes, no promotion, no model
downloads, no threshold/gate changes.

s695 parity status at claim time (2026-12-29 ~01:00 IST): claimed on
`quill/s695-quiet-parity` with hypotheses committed; no result yet —
quiet-window re-run still pending, **not failed**. Phase 3 proceeds
regardless per Jon's approval; parity remains s695's gate, not this
row's. (Phase 2 parity: identity exact, speed inconclusive under
load — `bench/harness/phase2-parity.md`.)

## Hypotheses

- H1 (gate): one dispatched GitHub Actions run of a rewired workflow
  completes green and its uploaded artifact contains a file whose
  top-level `schema` is `bench-result/1`, embedding the committed
  manifest. Runner numbers are labelled [GH Actions tN] and are
  gate evidence only, never comparison hardware.
- H2: the rewire is behaviour-preserving for existing callers: same
  workflow names/triggers/inputs where they exist today, same model/
  engine pins (no downloads added, no thresholds changed); only the
  runner changes (bespoke script -> harness + manifest) and result
  handling gains artifact upload + committed summary.
- H3 (estimate): plan estimate was 45 min pre-registered. Revised
  prediction given Phase 0-2 actuals (P0 ~15m vs 45-60, P1 ~35m vs
  120-180, P2 ~59m vs 60-90): 35-55 min active work, 60-90 min wall
  including CI + one dispatched run wait. Why not 1/4 like P0/P1:
  workflow YAML + Actions iteration latency is serial and not
  compressible by a reference implementation; P2 (closest analogue,
  manifest-shaped) landed inside its estimate.
- H4: harness unit tests stay green unchanged (11/11 at Phase 2) —
  Phase 3 should need no harness.py changes; if it does, they are
  additive and covered by a new test.
