# Phase 3 — CI rewire to bench/harness (s713)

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

## Design (written before dispatch)

- `bench.yml`: new committed `bench-actions/manifest.json`
  (candidate/decode2/kvauto/v19/ggml, pp128-pp + pp128-tg shapes,
  baseline ggml); workflow validates manifest pre-download, builds
  exactly as before, runs harness with `--var` paths/args,
  `--exit-on identity`, artifact gains `bench-result.json`
  (bench-result/1) + summary.md/txt + notices + raw runs.
- `bench-s648.yml`: Phase 2 `bench-s648/manifest.json` dispatched
  as-is (ctx512 ggml `-p 0` fidelity fix via `ggml_pp`); same
  artifact shape. Promotion (residue/v20 pp128 pp>=1.03, tg>=1.00)
  and A/A verdicts are reported in the result/summary; hard exit
  stays identity-only, as the old run.py (exit 4 identity/rc).
- `runpod-bench.yml`: spend bounds/inputs/gates/exit codes
  unchanged. Manifest validated in the no-spend step; hypotheses
  input now also passed to the pod. Pod-side t1 quotable section
  runs harness + committed `bench-runpod/manifest.json`
  (A/A2 residue, G ggml, auto A/A G__aa), translated back to legacy
  rows so preflight/A-A-IQR/gen_sha/Paris/simplify gates and
  report.py are unchanged; `bench-result.json` lands in the
  uploaded artifact. t>1 ggml-only host-noise sections stay legacy
  pod_bench (no rattle claim there).
- Harness additive extensions (tests 11 -> 15): `--var/--rounds/
  --check/--raw-dir/--summary-*/--notices/--exit-on identity`,
  list-var splice, var substitution in machine/hypotheses,
  per-round `rounds_detail`, `require_equal_gen_sha` only among
  gen_sha-declaring targets (Phase 2 s648 manifest would otherwise
  always identity-fail on the ggml arm — latent bug, never run),
  identity-fail verdict beats `info`.
- Committed summary: workflows keep `contents: read` (no bot
  commits to a moving main); the dispatched gate run's summary is
  committed into this file in the Phase 3 PR, artifact carries the
  full bench-result/1.
- Deviations (recorded, thresholds unchanged): pp/tg are separate
  metric-shape invocations (2x arm invocations vs bespoke runners);
  harness A/A control added where bespoke had none (bench.yml) or
  per-shape (s648); candidate arm name fixed `candidate` with
  label/dir/args in vars; RunPod ggml parsed from table not
  `-o json`, per-run steal% not captured for t1 (wall/load/raw
  kept); old bespoke `run.py` files stay as evidence, unmodified.
- Gate dispatch: `bench.yml` on this branch, default candidate
  (shipped residue), rounds=3 — free GH Actions, identity-gated.
  RunPod workflow is NOT dispatched (spends Jon's money; no
  authorisation in Phase 3 approval).

## Gate run + committed summary (2026-12-29)

Dispatched `bench.yml` on `quill/bench-harness-p3`, default
candidate (shipped engine-v20-residue, `--vnni auto`), rounds=3:
run [52407568551](https://github.com/jon44ai-svg/llm.rattle/actions/runs/52407568551)
**green** (5m59s), artifact `s454-bench-52407568551-1` (94,134 B)
containing `bench-result.json` (schema `bench-result/1`, manifest
embedded with substituted vars), `summary.md/txt`, `notices.txt`,
38 raw run files. Identity exact: all engine arms gen_sha
`6f9867799d6f` both shapes, Paris verify clean; A/A 1.0025x
(pp128-pp) / 0.9980x (pp128-tg) [GH Actions t1, Xeon 6975P-C].
Summary (gate evidence only, rounds=3, not a speed claim):

| shape | target | median | paired ratio | verdict |
|---|---|---:|---:|---|
| pp128-pp | candidate | 178.1 | 0.7038x | info |
| pp128-pp | decode2 | 76.25 | 0.3035x | info |
| pp128-pp | kvauto | 76.65 | 0.3056x | info |
| pp128-pp | v19 | 76.04 | 0.3006x | info |
| pp128-pp | ggml | 250.8 | — | — |
| pp128-tg | candidate | 22.29 | 1.1008x | info |
| pp128-tg | decode2 | 20.83 | 1.0324x | info |
| pp128-tg | kvauto | 22.9 | 1.1336x | info |
| pp128-tg | v19 | 22.69 | 1.1222x | info |
| pp128-tg | ggml | 20.22 | — | — |

CI on the PR branch green (run 52407092073) before dispatch.
RunPod workflow not dispatched (spend); its harness path is
covered by unit tests (translation + manifest --check in the
no-spend validate step) and awaits the next authorised RunPod slot.
bench-s648.yml not dispatched (full suite ~90m budget); manifest
validated + identity semantics unit-tested.

Row renumbered s712 -> s713: jewel's OpenWebUI row claimed s712 in
parallel and merged first (PR #385); this row's claim was based on
max s711 at 01:00 IST. Their row untouched.

## Hypotheses checked

- H1 held: dispatched run 52407568551 green; artifact contains
  `bench-result.json` with `schema: bench-result/1`, embedded
  manifest, identity_ok both shapes [GH Actions t1].
- H2 held with recorded deviations (Design section): names/
  triggers/inputs/pins unchanged; identity gates and exit
  semantics preserved (`--exit-on identity`, RunPod codes 3/4/5);
  pp/tg metric-shape split, added A/A, candidate naming, RunPod
  table-parse/steal% deviations documented. No threshold changed.
- H3 failed (favourably): ~35 min wall claim->gate-green (01:00->
  ~01:35 IST incl. CI 2m + dispatch 6m) vs revised 60-90 wall /
  plan 45. Why: manifest/harness reuse from Phases 1-2 plus
  first-try green CI and dispatch; no Actions iteration needed.
  Update: CI-rewire-shaped work with committed manifests ≈ plan
  estimate, not above it.
- H4 failed (additive, as allowed): harness.py did change —
  `--var/--rounds/--check/--raw-dir/--summary-*/--exit-on`,
  list-var splice, rounds_detail, two identity-semantics fixes;
  covered by 4 new tests (15/15), runpod tests 15/15.
- s695 parity at close: still claimed on
  `quill/s695-quiet-parity`, no result yet — pending quiet window,
  **not failed**. Phase 3 gate does not depend on it.
