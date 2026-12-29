# Hypotheses: RunPod slot 2/3 — stack (s697 B-tile + s709 diet2) vs shipped residue vs ggml, cpu5c 8 vCPU, EU-RO-1 (s701)

config: cpu=cpu5c vcpu=8 threads=1,2,4 dc=EU-RO-1

Written 2026-12-29 ~02:05 IST before dispatch (Jon: exactly
3 RunPod benches tonight, slot 1 inconclusive cpu3c ~$0.010
counts; Reprio#2 PR #392: slot 2 = stack vs residue vs ggml,
cpu5c ONLY, no cpu3c substitution; s704 t2/t4 ride-along
only if t1 A/A clean). Label [RunPod cpu5c tN]. Paired
same-pod ratios only; cpu5c never probed, absolutes
unquotable. Residue A/A preflight IQR <= 3% or abort
inconclusive (counts, no retry). Prior [GH Actions t1]:
s697 pp128 1.1852 / pp512 1.1248 / tg128 0.9905 /
tg512 1.0066; diet2 pp 1.0150 / decode 0.9987; stack
measured on combined engine, gains never multiplied.
CLAUDE rule 12: never edit after use.

## Hypotheses

| id | metric | expect | why |
|---|---|---|---|
| H1 | preflight_aa_iqr_max | <= 3 | quotable gate; abort counts as slot 2 |
| H2 | stack_over_residue_t1_pp | >= 1.05 | plan §5 gate; GH Actions stack gate first |
| H3 | stack_over_residue_t1_tg | >= 0.99 | decode TU untouched by both halves |
| H4 | aa_iqr_t1_pp | <= 3 | residue A/A in-section quotable gate |
| H5 | aa_iqr_t1_tg | <= 3 | residue A/A in-section quotable gate |
| H6 | ratio_t1_pp | 0.55..0.85 | residue/ggml baseline slot 1 owed; GH Actions 0.713, AVX-512 ggml backend may lower it |
| H7 | ratio_t1_tg | 0.85..1.10 | residue/ggml decode; GH Actions 1.0785 |
| H8 | stack_over_ggml_t1_pp | >= 0.70 | stack pp vs ggml same pod; north star needs >=1.05 both, not expected yet |
