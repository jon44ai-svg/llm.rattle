# bench/harness sync — vendored bench-harness 1.0.0 (s731, Phase 4)

`harness.py` in this directory is a **byte-identical vendored copy** of
`scripts/bench_harness.py` from `jon44ai-svg/agent-tools` (bench-harness
1.0.0, agent-tools main `28542b67`, PR #7). The sync point — version,
source commit, sha256 — is recorded in `VERSION` next to it, and
`test_harness.py::test_vendored_version_stamp` fails if the file drifts
from its stamp. Every `bench-result/1` also embeds `harness_version`,
so each result records which harness produced it (the Phase 4 gate:
"llm.rattle manifest records harness version" — satisfied in-result,
no per-manifest churn).

## Hypotheses

- H1: vendoring (vs a live dependency on agent-tools) keeps every
  bench workflow runnable from a bare checkout — `bench.yml`,
  `bench-s648.yml`, `runpod-bench.yml`, `ci.yml` and pod/Colab runs
  invoke `bench/harness/harness.py` with no network fetch of a second
  repo, so results stay reproducible offline and a bench run can never
  silently pick up a newer harness than the manifest was written for.
- H2: the generalized 1.0.0 core is behaviour-compatible here: existing
  manifests (incl. the `rattle-engine` adapter name, kept as an alias
  for `tokps`) validate and the 24 harness tests pass unchanged in
  substance.
- H3: Phase 4 estimate 45 min (plan, pre-registered) for both repos.

## Why vendored, not a live dependency

Justification (recorded in both repos; agent-tools
`docs/bench-harness.md` §Versioning and vendoring): bench workflows
run in CI, on RunPod pods and in Colab from this repo's checkout.
Fetching agent-tools at bench time would add a network dependency and
a moving target to exactly the runs whose reproducibility the harness
exists to protect, and would break offline/local runs. A single-file
stdlib harness vendors cleanly; the drift risk is bounded by the
VERSION stamp + test. Converge, don't fork: fixes land upstream in
agent-tools first, then re-vendor — never edit this copy in place.

What stays here: all rattle manifests, evidence dirs, parity-band and
pin values, and this directory's evidence notes (`fair6-*.md`,
`phase*-*.md`, `s695-*.md`). What moved upstream: only the generic
core (schemas, interleaving, A/A, paired ratios, host
stamping/refusal, hypotheses/label enforcement, parity bands, pin
classes, legacy CLI translation).

## Updating to a newer bench-harness

1. Land the change in agent-tools (tests + catalog + changelog there).
2. Copy `scripts/bench_harness.py` over `bench/harness/harness.py`
   byte-identically; update `VERSION` (version, source commit, sha256,
   date/row).
3. Run `python3 -m unittest discover -s bench/harness -p 'test_*.py'`
   and `--check` the CI manifests (`bench-actions/`, `bench-fair6/`,
   `bench-s648/`, `phone-pack-s707/`).
4. Note the bump in the PR + kanban row; results before/after are
   distinguishable by `harness_version` in the result JSON.

## Hypotheses checked

- H1 held: no workflow changes needed; all harness invocations are
  checkout-local paths, verified by `--check` on the CI manifests and
  the unchanged CI step `python3 -m unittest discover -s bench/harness`.
- H2 held: 24/24 pre-existing harness tests pass against the vendored
  1.0.0 file (plus the new stamp test); `rattle-engine` alias keeps
  every existing manifest valid.
- H3: see PR body for actual vs 45 min estimate.
