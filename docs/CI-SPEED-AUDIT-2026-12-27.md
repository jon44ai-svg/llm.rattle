# CI speed audit (s377, 2026-12-27)

Snapshot: main `5ab7f63`. Scope: where PR wall-clock goes and
what could cut it without weakening any gate. No workflow
change in this row — recommendations only, each needs a
[GH Actions] step-timing read before/after to claim a win.

## Hypotheses

Written before the local timing run below (rule 12).

- H1: local [VM t1] python-job checks are dominated by the
  proof suites + fuzz, together >50% of timed check seconds;
  link/notebook/static audits are each <2s. Why: s363 priced
  the proof step at ~38s [VM t1]; static audits are stdlib
  file scans.
- H2: the python job's single pinned pip install
  (numpy+gguf, no pip cache) is a fixed per-run cost worth
  caching, but smaller than the proof step. Why: two wheels,
  no compile.
- H3: PR wall-clock is set by the unproved job, not python:
  it restores/downloads the ~113 MB compiler and builds
  crates + candidate engines sequentially in one step, while
  python is capped at 10m and proved is off the PR path
  (dispatch/schedule only). Why: timeouts 20m vs 10m and
  s319/s354 audits.
- H4: no safe path-filter win exists: docs-only PRs still
  need check_links/check_notebook/promotion-prep, and
  skipping python on docs changes would drop exactly those
  gates. Expected: recommendation is "do not path-filter".

## Structure found (static read)

- 3 jobs: python (10m timeout), unproved (20m), proved
  (60m, dispatch/schedule only — never on PR critical path).
- Concurrency cancels superseded PR runs
  (`cancel-in-progress` on pull_request only) — already the
  cheapest speed lever, in place.
- Compiler cached by commit+sha256 in both compiler jobs;
  download only on cache miss. Bazel disk/repo caches keyed
  by compiler + crate contents (proved job).
- Python job: one pip install (numpy==1.26.4, gguf==0.19.0)
  mid-job, no pip cache; ~20 sequential check steps.
  Unproved job installs numpy separately (different runner,
  unavoidable without merging jobs).
- No `paths:` filters anywhere; every PR runs python +
  unproved in full.

## Local step timings [VM t1, taskset -c 3, loadavg1 ~2.5]

Contended VM, so absolutes are indicative only; shares are
the claim. All rc=0.

| Check | s |
|---|---:|
| proof-q8quant props | 51.66 |
| proof-f32 lemmas | 43.37 |
| proof-repack harness | 13.34 |
| check_transforms | 10.77 |
| proof-softmax props (full) | 8.87 |
| proof-rmsnorm harness | 3.70 |
| check_qa | 2.79 |
| proof-softmax harness | 1.08 |
| check_fuzz | 1.00 |
| check_links / tokenizer-compare / promotion-prep / proved-ci / notebook | 0.48 / 0.39 / 0.20 / 0.14 / 0.12 |
| **timed total** | **137.90** |

Proof suites+harnesses = 122.0s = 88% of timed total.
Untimed python-job steps (qa-bench/tokenizer/gguf unittests,
dispatch, runpod mock, vnni exactness, kernel oracles,
commandcode refs, pip install) are not in this total.

## Hypotheses checked

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 | proof+fuzz >50%, static <2s each | proof 88%; fuzz 1.00s; static ≤0.48s except transforms 10.77s, qa 2.79s | held on proof/static, failed on fuzz; transforms is the surprise #4 cost |
| H2 | pip install worth caching, < proof step | not installed locally (no network spend for an audit) | inconclusive — read [GH Actions] step time first |
| H3 | unproved job sets PR wall-clock | structure only (20m cap, compiler restore + sequential builds; proved off PR path) | inconclusive — needs [GH Actions] job timings; do not optimise python first on faith |
| H4 | no safe path-filter | docs PRs need links/notebook/promotion gates in python job | held — do not path-filter |

## Ranked levers (none applied here)

1. **Measure first**: pull per-job/per-step durations for
   the last ~20 PR runs [GH Actions]; optimise only the
   job that is actually critical-path. Local [VM t1] shares
   do not transfer to runner absolutes.
2. **Pip cache** for the python job (`~/.cache/pip`, key =
   the two pins): pure download saving, zero gate change;
   size it from H2's step time before bothering.
3. **Parallel proof job** only if python is critical-path:
   splitting q8quant+f32 into their own job trades duplicate
   checkout/setup/pip for ~95s [VM t1] off the python chain;
   net win is runner-dependent. Never drop or shrink the
   suites — tested-not-proved coverage is the point.
4. **check_transforms 10.77s [VM t1]**: profile before
   caching; anchor/drift scan may be re-reading candidate
   trees. Any cache must key on tree contents or it weakens
   the drift gate.
5. Already done, do not redo: PR cancel-in-progress,
   compiler cache (commit+sha256), Bazel caches, proved
   off PR path. Rejected: path filters (H4), timeout cuts
   (caps are not durations), merging jobs (serialises the
   two PR chains).
