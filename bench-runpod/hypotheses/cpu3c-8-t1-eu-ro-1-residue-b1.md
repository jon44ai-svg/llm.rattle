# Hypotheses: Runpod cpu3c 8 vCPU, t1, EU-RO-1, shipped engine-v20-residue vs ggml (overnight bench 1 of 3)

config: cpu=cpu3c vcpu=8 threads=1 dc=EU-RO-1
expect_cpu: EPYC 9655

Written 2026-12-29 00:46 IST before dispatch (Jon agreed 00:43 IST to
3 Runpod benches tonight; this is bench 1, baseline, no promotion).
Paired same-pod rattle/ggml only, label [RunPod cpu3c t1]. Prior:
residue/ggml [GH Actions t1] pp 0.713 / decode 1.0785; v17 ratio fell
~12-13% moving VM->AVX-512 EPYC 9655 Runpod (ggml zen4 backend), so
expect pp ~0.62, tg ~0.94 on this CPU class. If CPU does not match
expect_cpu, H1/H2 do not apply. CLAUDE rule 12: never edit after use.

## Hypotheses

| id | metric | expect | why |
|---|---|---|---|
| H1 | ratio_t1_pp | 0.55..0.72 | GH Actions 0.713 scaled by v17 VM->Runpod AVX-512 ratio drop |
| H2 | ratio_t1_tg | 0.85..1.05 | GH Actions decode 1.0785 scaled likewise; decode may still lead ggml |
| H3 | aa_iqr_t1_pp | <= 3 | quotable gate |
| H4 | aa_iqr_t1_tg | <= 3 | quotable gate |
| H5 | steal_max_pct | <= 0.1 | 0.000% on all prior pods |
