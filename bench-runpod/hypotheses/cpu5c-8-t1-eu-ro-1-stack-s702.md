# Hypotheses: RunPod slot 3/3 FINAL — stack vs residue vs ggml, cpu5c 8 vCPU, EU-RO-1 (s702)

config: cpu=cpu5c vcpu=8 threads=1 dc=EU-RO-1

Written 2026-12-29 ~04:20 IST before dispatch. Jon: exactly
3 RunPod benches, no retry/4th. Slot 1 inconclusive cpu3c
~$0.010; slot 2 inconclusive cpu5c A/A IQR>3% run
52429290924 ~$0.069; total ~$0.079. This is slot 3, last.
Candidate engine-v20-stack (vendor-cap: AMD B8/B4, else
lane16) identity ALL PASS + KL 0.0 exact [VM t1].
[GH Actions t1] AMD EPYC pp128 1.2032; Xeon pp128
0.968-0.982 pre-vendor-cap, decode pass 1.0026/1.0030.
Reprio#4 PR #407: pp>=1.05 gate is AMD-stratum-
conditional, reported as such, never redefined. An Intel
pod can prove no-regression/decode/baseline, it cannot
pass the AMD pp gate; AMD-miss on both pods = park for
Jon morning, no overnight flip. t1 ONLY (no t2/t4
ride-along: slot 3 is the promotion confirm, not s704).
Residue A/A preflight 5 rounds IQR<=3% or abort
inconclusive (counts, budget spent). Paired same-pod
ratios only [RunPod cpu5c t1]; absolutes unquotable.
Promotion s703 flips ONLY if this slot is clean
(A/A<=3%, identity/Paris/gen_sha exact) AND gates pass
on its stratum (AMD: pp>=1.05 + dec>=0.99) + CI green +
notebook sync + rollback engine-v20-residue. Else park
with packet. CLAUDE rule 12: never edit after use.

## Hypotheses

| id | metric | expect | why |
|---|---|---|---|
| H1 | preflight_aa_iqr_max | <= 3 | quotable gate; abort = inconclusive, counts 3/3, park |
| H2 | stack_over_residue_t1_pp | >= 1.05 | AMD-stratum gate (GH EPYC 1.2032); Intel pod expected 1.00-1.03 diet2-only = AMD-miss, park, not a gate move |
| H3 | stack_over_residue_t1_tg | >= 0.99 | decode pass both strata on GH (Xeon 1.0026/1.0030) |
| H4 | stack_over_residue_t1_pp512_pp | >= 1.05 | AMD pp512 gate (s697 1.1248 GH); same stratum condition as H2 |
| H5 | stack_over_residue_t1_pp512_tg | >= 0.99 | ctx512 decode, GH tg512 pass |
| H6 | aa_iqr_t1_pp | <= 3 | in-section residue/ggml A/A quotable gate |
| H7 | aa_iqr_t1_tg | <= 3 | in-section A/A quotable gate |
| H8 | ratio_t1_pp | 0.55..0.85 | residue/ggml baseline still owed (slots 1-2 inconclusive); GH 0.713 |
| H9 | ratio_t1_tg | 0.85..1.10 | residue/ggml decode baseline; GH 1.0785 |
| H10 | stack_over_ggml_t1_pp | >= 0.70 | stack vs ggml same pod; north star >=1.05 both axes not expected |
