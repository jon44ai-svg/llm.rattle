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
