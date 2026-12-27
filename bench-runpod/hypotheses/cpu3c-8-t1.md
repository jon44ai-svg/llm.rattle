# Hypotheses: Runpod cpu3c 8 vCPU, t1 only (workflow default since 2026-12-27)

config: cpu=cpu3c vcpu=8 threads=1

Written 2026-12-27, before any workflow run, from the two s309 probes
(pod 1 cpu3c-4 quiet, pod 2 cpu3c-8 noisy). Jon made t1 the default
(2026-12-27 21:24 IST): engine-v17 is single-threaded, so t2/t4 measure
only ggml and host noise. CLAUDE.md rule 12: this file is the "Before"
section and is never edited after a run uses it; a new question gets a
new file under `bench-runpod/hypotheses/`, committed before the run.

## Hypotheses

| id | metric | expect | why |
|---|---|---|---|
| H1 | ratio_t1_pp | 0.44..0.48 | rattle/ggml pp128 [runpod-cpu3c t1] was 0.463 and 0.461 on two hosts with different CPU SKUs; paired same-pod ratios transferred while absolutes moved 13-31% |
| H2 | ratio_t1_tg | 0.62..0.68 | rattle/ggml decode [runpod-cpu3c t1] was 0.650 and 0.652; decode is bandwidth bound, so ±3% is the band I'd still call "the same" |
| H3 | aa_iqr_t1_pp | <= 3 | t1 pp is the quietest row: pod 1 1.38%, pod 2 3.99% (v17 A/A); one pinned core should feel shared-host noise least. Coin flip whether it passes |
| H4 | aa_iqr_t1_tg | > 3 | decode A/A was 1.30% on the quiet host but 7.74% on the noisy one, and noise tracked host loadavg; I expect a typical cpu3c host to trip the gate on decode (inferred from 2 pods) |
| H5 | steal_max_pct | <= 0.1 | steal was 0.000% on every run of both pods, even when runs slowed 10x: in a container steal is not a contention signal, which is why the A/A gate exists |
