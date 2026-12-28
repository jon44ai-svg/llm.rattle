# RunPod bench 1/3 baseline — run 52402201098 (2026-12-29 IST)

Shipped engine-v20-residue vs ggml b13368, paired same-pod, cpu3c 8 vCPU,
t1, EU-RO-1, 15 rounds planned, preflight 5, A/A gate 3%, noisy_host=fail.
Hypotheses pre-registered: `bench-runpod/hypotheses/cpu3c-8-t1-eu-ro-1-residue-b1.md`.
Run: https://github.com/jon44ai-svg/llm.rattle/actions/runs/52402201098
Artifact: `runpod-bench-52402201098-1` (report.md + results.json copied here).

## Verdict: NOT QUOTABLE — noisy host, stopped at preflight (exit 3)

No paired ratio measured. Host AMD EPYC 9655P (AVX-512, ggml zen4 backend,
as expected for EU-RO-1) but loadavg 465->519; ggml preflight tg ramped
18.4 -> 51.6 tok/s across 5 rounds [RunPod cpu3c t1], A/A IQR 16.86% >> 3%
gate. Workflow stopped before the full bench, as designed.

Residue build on pod: 17s, 3 simplify notes, Paris QA pass
gen_sha `1b5d1aac0789`, engine.rt sha256 `b7cc1820...`, binary `430457c2...`.

## Pod / cost / deletion proof

Pod `pjdfva9nzpoxrr` (`rattle-bench-52402201098-1`), $0.24/hr, created
2026-12-28T22:47:34Z. "Delete the pod (always) and confirm it is gone"
step success 22:50:07-22:50:08Z; separate cleanup job "Delete any pod
named for this run" success 22:50:18Z. Lifetime ~2.6 min, cost ~$0.010.
No pod left running (both delete paths green; self-destruct backstop was
sleep 3000 + stopAt 23:42:34Z).

## Hypotheses checked

| id | metric | predicted | measured | result |
|---|---|---|---|---|
| H1 | ratio_t1_pp | 0.55..0.72 | not measured | inconclusive |
| H2 | ratio_t1_tg | 0.85..1.05 | not measured | inconclusive |
| H3 | aa_iqr_t1_pp | <= 3 | preflight worst 16.86% | failed (host) |
| H4 | aa_iqr_t1_tg | <= 3 | preflight worst 16.86% | failed (host) |
| H5 | steal_max_pct | <= 0.1 | 0.0% preflight | held |

Cheapest fix: re-dispatch identical config hoping for a quieter host
(~$0.06 expected full run, cap $0.16); preflight ramp suggests neighbours
leaving, so a longer preflight/warm-up or `noisy_host=flag` + more rounds
could also salvage, at quotability risk. Not re-dispatched here: bench 1
of exactly 3, no spend beyond this bench without parent/Jon reallocation.

## Plan deviation (recorded 2026-12-29 ~00:56 IST)

Plan PR #375 (`docs/overnight-2026-12-29-plan.md` §3) landed after this
pod was dispatched: slot 1 (s700) was to probe **cpu5c** because cpu3c
was verdict OUT in the s455 probe (A/A IQR 4.0-26.7%). This run used
cpu3c-8 EU-RO-1 and reproduced the OUT verdict (IQR 16.86%). Per plan
§3 an inconclusive A/A slot still counts against the 3 — **this is
slot 1 consumed, no retry, no 4th bench**. Slots 2-3 (s701/s702)
should use cpu5c. s700 claimed by quill and closed inconclusive;
s692 was the pre-plan row for the same slot.
