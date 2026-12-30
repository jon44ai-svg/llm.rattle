# s717 — host-CPU label enforcement + fair6 re-baseline

Jon approved 2026-12-30 12:20 IST, after s695: identity/A/A/tg
parity held, pp parity failed because the VM host migrated
AMD EPYC 9D64 → 7D13 under the same `[VM t1]` label
(`s695-quiet-parity.md`). At claim time (2026-12-30) the host
is **AMD EPYC 9D64 again** — same host class as the original
fair6 and Phase 2 sessions, different from the s695 session.
Host can migrate again; the harness must make that visible
and refuse cross-host ratios instead of silently comparing.

## Hypotheses

Written before implementation and before the re-baseline run.

- H1 (label): result label becomes `[VM EPYC-9D64 t1]` style —
  manifest declares place+threads (`[VM t1]`), harness stamps
  the detected host CPU slug into the result label and
  environment. `compare_results` refuses cross-host pairs
  (inconclusive-host-change), refuses legacy results with no
  recorded host (unknown host, never silently equal), and
  allows same-host pairs. A manifest `expect_host` that does
  not match the detected host refuses to run. Host changing
  mid-run yields verdict `inconclusive-host-change`.
- H2 (identity): re-baseline A/B gen_sha `6f9867799d6f` every
  run, Paris verify clean both.
- H3 (ratios, same host class as original fair6): A/B paired
  medians within ±0.03 of original (pp 0.9952, tg 0.9958),
  A/C within ±0.05 (pp 0.5382, tg 0.7734), all
  [VM EPYC-9D64 t1] if the host is still 9D64 at run time.
  If the host has changed by run time, prediction switches
  to "near the s695 session values for that host" and is
  recorded before running — bands are not tuned after.
- H4 (A/A): median within 0.98–1.02 both shapes, else the
  session is inconclusive, not a baseline.
- H5 (absolutes): medians within ~15% of original fair6
  (A pp 65.75 / tg 30.55, C_ggml pp 120.17 / tg 39.50 tok/s)
  on EPYC-9D64.
- Quiet gate: start only when loadavg1 < 1.5 AND pinned
  cpu3 busy < 15% (user+sys, sampled), bounded wait ~20 min;
  if never quiet, report blocked with load record instead of
  contended numbers. Load + cpu3 busy recorded before/after.
- Estimate: harness+tests+docs ~30–45 min, builds ~5–10 min,
  bench wall ~5–10 min quiet, PR/CI overhead ~15 min.

Run: `bench-fair6/manifest.json` via `bench/harness/harness.py`,
pp128 gen128, 5 rounds, warmup 0, taskset -c 3 (as manifest).
Result: `bench-fair6/harness-result-rebaseline.json`,
summary `bench-fair6/harness-summary-rebaseline.md`.
This baseline supersedes the original fair6 numbers for
future parity on this host; originals remain evidence for
their host/session and are not comparable across hosts.
Numbers are harness-parity evidence only, not a speed claim,
and do not transfer to Jon's PC or phone.

## Hypotheses checked

Two sessions run (attempt 1 kept, not cherry-picked away):
attempt 1 2026-12-30 10:27–10:32 UTC, attempt 2 10:33–10:37
UTC, both [VM EPYC-9D64 t1]. Quiet gate met after ~4 min
polling (cpu3 99% busy at first from parallel work, then
2.8–9.7%); before/after: attempt 1 loadavg1 0.35→1.18,
cpu3 5.2%→8.8%; attempt 2 loadavg1 1.36→1.02, cpu3
4.9%→10.2%. Host EPYC-9D64 before, during, after both
(`host_changed: false` in both results). Binaries rebuilt:
A sha256 `c2a52b29…` = manifest pin exactly; B `831d8f56…`
vs pin `394f46fc…` (archive-move broke B's transform paths;
built from a /tmp copy with symlinks, no engine files
changed) — identity below is the gate, mismatch recorded.

Absolutes, medians tok/s [VM EPYC-9D64 t1]:

- Attempt 1: A pp 65.31 / tg 29.47, B pp 61.49 / tg 28.96,
  C_ggml pp 124.18 / tg 39.39.
- Attempt 2: A pp 66.99 / tg 31.26, B pp 60.62 / tg 30.99,
  C_ggml pp 124.00 / tg 38.79.

Paired medians [VM EPYC-9D64 t1]:

- Attempt 1: A/C pp 0.5270 / tg 0.7482, A/B pp 1.0786 /
  tg 1.0200, A/A pp 1.0027 / tg 0.9719.
- Attempt 2: A/C pp 0.5552 / tg 0.7870, A/B pp 1.0789 /
  tg 1.0145, A/A pp 1.0000 / tg 1.0413.

- H1 label/refusal: **held.** 19/19 harness tests (was 15):
  same-host compare ok, cross-host refused
  `inconclusive-host-change`, legacy unknown-host refused,
  `expect_host` mismatch refused, mid-run host change →
  `inconclusive-host-change`, slug/label exact
  (`[VM EPYC-9D64 t1]` in both results). Schema stays
  `bench-result/1`, additive fields only.
- H2 identity: **held** both attempts — gen_sha
  `6f9867799d6f` every A/B run, Paris verify clean.
- H3 ratios: A/C **held** both attempts, both shapes
  (pp 0.5270/0.5552 vs 0.5382±0.05; tg 0.7482/0.7870 vs
  0.7734±0.05). A/B tg **held** (1.0200/1.0145 vs
  0.9958±0.03). A/B pp **failed** both attempts, identically
  (1.0786/1.0789 vs 0.9952±0.03) — systematic, not noise:
  this B build (sha differs from pin) is ~8% slower at pp
  than A, where the original B matched A. No thresholds
  tuned.
- H4 A/A: pp **held** (1.0027/1.0000); tg **failed** both
  attempts in opposite directions (0.9719/1.0413 vs
  0.98–1.02) — ggml tg per-round variance at 5 rounds is
  wider than the ±2% paired-median band on this host.
  Per the pre-registered gate these sessions are therefore
  not a clean tg baseline; a third run to chase the band
  would be cherry-picking, so none was run. Future parity
  on this host should use more rounds for tg, not a wider
  band (Jon's call to change either).
- H5 absolutes: **held** — all medians within ~15% of
  original fair6, most within 4% [VM EPYC-9D64 t1].
- Estimate: ~17 min wall claim→attempt-2 end vs ~60–85
  predicted (builds ~1 min, quiet wait ~4 min, bench
  ~5 min ×2). Harness-shaped work again ≈1/4 estimate.

**Baseline status:** these two sessions are the fair6
re-baseline record for [VM EPYC-9D64 t1] and supersede the
original fair6 numbers for future parity on this host,
with the H3/H4 caveats above attached: A/C ratios and
absolutes reproduced, A/B pp reflects this B build, tg
A/A band is tighter than ggml tg variance at 5 rounds.
Original fair6 and s695 (EPYC-7D13) remain evidence for
their hosts/sessions, not comparable cross-host —
`compare_results` now refuses that comparison.
