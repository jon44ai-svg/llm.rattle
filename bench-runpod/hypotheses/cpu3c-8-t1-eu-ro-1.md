# Hypotheses: Runpod cpu3c 8 vCPU, t1, EU-RO-1 (workflow default since 2026-12-27)

config: cpu=cpu3c vcpu=8 threads=1 dc=EU-RO-1
expect_cpu: EPYC 9655

Written 2026-12-27 UTC, before any run with this config. Jon pinned the
default data center to EU-RO-1 (2026-12-28 00:25 IST) after the first
workflow run (`bench-runpod/runs/2026-12-27-52161328594/`) landed on an
EPYC 7713 (AVX2 only) in US-CA-2, where ggml fell back to its haswell
backend and rattle/ggml moved to 0.565 pp / 0.754 tg. Both s309 probes in
EU-RO-1 got AVX-512 EPYC 9655 / 9655P hosts. If the pod's CPU does not
match `expect_cpu`, the report warns and H1/H2 don't apply. CLAUDE.md
rule 12: never edit this file after a run uses it.

## Hypotheses

| id | metric | expect | why |
|---|---|---|---|
| H1 | ratio_t1_pp | 0.44..0.48 | on AVX-512 EPYC 9655-class hosts rattle/ggml pp128 [runpod-cpu3c t1] was 0.463 and 0.461; ggml runs its zen4 (AVX-512/VNNI) backend there, which the 7713 run showed is what pulls the ratio down |
| H2 | ratio_t1_tg | 0.62..0.68 | decode was 0.650 and 0.652 on the same hosts; ±3% band as before |
| H3 | aa_iqr_t1_pp | <= 3 | 2 of 3 hosts so far were under 3% at t1 pp (1.38%, 0.75%; the noisy EU-RO-1 pod 3.99%) |
| H4 | aa_iqr_t1_tg | <= 3 | 2 of 3 hosts were quiet on decode (1.30%, 1.27%) and one was not (7.74%); the 7713 run was quiet at loadavg 112-160, so loadavg alone did not predict noise. I expect quiet, with real doubt |
| H5 | steal_max_pct | <= 0.1 | 0.000% on every run of all three pods so far; steal is not a contention signal in a container |
