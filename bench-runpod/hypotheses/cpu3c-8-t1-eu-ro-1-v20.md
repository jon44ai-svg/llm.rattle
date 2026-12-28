# Hypotheses: Runpod cpu3c 8 vCPU, t1, EU-RO-1, engine-v20-vnni vs ggml

config: cpu=cpu3c vcpu=8 threads=1 dc=EU-RO-1
expect_cpu: EPYC 9655

Written 2026-12-28 IST before dispatch, Jo authorized repeat of the
Dec-27 Runpod bench for shipped engine-v20-vnni (--vnni auto) vs ggml
b13368. Prior: v17 on AVX-512 EPYC 9655-class [runpod-cpu3c t1]
pp ratio 0.461-0.463, tg 0.650-0.652; v20 Actions [GH Actions t1]
pp 0.67-0.86, dec 0.65-1.10 runner-dependent. CLAUDE rule 12: never
edit after a run uses it.

## Hypotheses

| id | metric | expect | why |
|---|---|---|---|
| H1 | ratio_t1_pp | 0.70..0.90 | foreign VNNI prefill matmat vs v17 0.46 on same CPU class |
| H2 | ratio_t1_tg | 0.80..1.05 | foreign VNNI decode vs v17 0.65 |
| H3 | aa_iqr_t1_pp | <= 3 | quotable gate |
| H4 | aa_iqr_t1_tg | <= 3 | quotable gate |
| H5 | gen_sha | 6f9867799d6f | identity pin, Paris QA pass |
