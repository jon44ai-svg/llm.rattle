# s695 — quiet-window fair6 harness parity re-run

Jon approved 2026-12-29 00:39 IST. Follow-up to s691 Phase 2
(`phase2-parity.md`): identity parity held, speed parity
inconclusive under VM contention in two sessions. Same
pre-registered bands, no tuning.

## Hypotheses

Written before the re-run (rule 12).

- Quiet gate: start only when loadavg1 < 1.5 on two checks
  60 s apart (row gate is loadavg<2; this is stricter).
  Poll bound ~45 min; if no quiet window, mark blocked with
  load record rather than run contended. Load recorded
  before/during/after.
- H1 identity: A and B gen_sha `6f9867799d6f` every run,
  Paris verify true both.
- H2 A/B paired medians within ±0.03 of original
  (pp 0.9952, tg 0.9958), inside 0.97–1.03.
- H3 A/C paired medians within ±0.05 of original
  (pp 0.5382, tg 0.7734), inside pp 0.47–0.60 / tg 0.68–0.84.
- H4 A/A median within 0.98–1.02, else inconclusive.
- Estimate: bench wall ~10–25 min in quiet window (original
  fair6 absolutes imply ~5–10 min; contended sessions took
  ~25 min), plus claim/PR overhead.

Run: `bench-fair6/manifest.json` via `bench/harness/harness.py`,
[VM t1], pp128 gen128, 5 rounds, warmup 0, taskset -c 3
(as manifest). Result: `bench-fair6/harness-result-s695.json`.

## Hypotheses checked

**BLOCKED — no quiet window in ~45 min bound; suite not run.**

Polled 22:43–23:28 UTC (00:43–01:28 IST). Quiet gate
(loadavg1 < 1.5 sustained AND cpu3 user+sys < 15%) never met:
cpu3 stayed 28–67% busy throughout; loadavg1 spiked repeatedly
to 6–16. Competing work observed: octocode indexing (~75% CPU,
all cores, until VM restart ~23:02 UTC), llama-quantize
(cpu0-1), then post-restart llama-perplexity, GPTQ, s699
engine profiling and other agent waves. Brief loadavg1 dips
(0.32–0.99) still had cpu3 43–59% busy, so starting then
would have repeated the s691 inconclusive sessions.

H1–H4: not tested. No ratios claimed, no thresholds tuned.
Retry when other agents are idle, or schedule in a declared
quiet window; bands and manifest unchanged.

## Retry — Jon-declared quiet window 2026-12-29 19:02 IST

### Hypotheses (retry, written before the run)

Jon declared "quiet window" 19:02 IST. At claim: loadavg1
0.95, cpu3 2% busy [VM]. Same bands, no tuning:

- H1 identity: A and B gen_sha `6f9867799d6f` every run,
  Paris verify true both.
- H2 A/B paired medians within ±0.03 of original
  (pp 0.9952, tg 0.9958) [VM t1].
- H3 A/C paired medians within ±0.05 of original
  (pp 0.5382, tg 0.7734) [VM t1].
- H4 A/A median within 0.98–1.02, else inconclusive.
- Quiet gate re-checked immediately before the run
  (loadavg1 < 1.5 and cpu3 busy < 15%); load recorded
  before/during/after. Binaries rebuilt to /tmp/bench6*
  (VM restarted since Phase 2); sha256 checked vs manifest
  pins, mismatch recorded not hidden.
- Estimate: builds ~5–10 min, bench wall ~5–10 min quiet.

### Hypotheses checked (retry)

Run 2026-12-29 17:04–17:11 UTC [VM t1], Jon-declared quiet
window. Load: loadavg1 0.78 before, 1.21 after; cpu3 2%
busy pre-run. Result: `bench-fair6/harness-result-s695.json`
(bench-result/1), summary `bench-fair6/harness-summary-s695.md`.
Binaries rebuilt (VM restarted since Phase 2): A sha256
`aa16fdbb…` vs pin `c2a52b29…`, B `2131c469…` vs pin
`394f46fc…` — binary pins differ, identity below is the gate.

- H1 identity: **held.** A/B gen_sha `6f9867799d6f` every
  run both shapes, Paris verify clean both.
- H2 A/B: pp paired median **1.0400** [VM t1] vs original
  0.9952 ±0.03 — **failed** (also outside 0.97–1.03).
  tg **0.9906** vs 0.9958 ±0.03 — held.
- H3 A/C: pp **0.6355** [VM t1] vs original 0.5382 ±0.05 —
  **failed** (also above 0.60 band top).
  tg **0.7716** vs 0.7734 ±0.05 — held.
- H4 A/A: pp 1.0020, tg 1.0039 [VM t1] — **held**, inside
  0.98–1.02. Session was quiet and self-consistent; this
  is a parity FAIL, not inconclusive.

Absolutes [VM t1] medians: A pp 59.03 / tg 23.86,
B pp 56.76 / tg 24.35, C_ggml pp 92.95 / tg 30.65 tok/s.
Original fair6: A 65.75/30.55, C 120.17/39.50. tg scaled
proportionally (ratio preserved); ggml pp fell
disproportionately (0.77x of original vs engine 0.90x).
Host CPU in result environment: AMD EPYC 7D13 — Phase 2
sessions recorded EPYC 9D64. The VM host changed under the
same [VM t1] label, so pp ratios are not comparable across
the migration. Harness verdict: identity + A/A + tg parity
held; pp parity failed per pre-registered bands, no
thresholds tuned. Lesson: record host CPU in the machine
label / result environment comparison before quoting
cross-session ratios.
