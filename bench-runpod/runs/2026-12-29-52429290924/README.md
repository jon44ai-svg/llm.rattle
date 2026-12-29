# RunPod slot 2/3 — stack vs residue vs ggml [RunPod cpu5c t1] (s701)

Run 52429290924, 2026-12-29 01:58-02:13 UTC, cpu5c 8 vCPU
EU-RO-1, candidate=stack (vendor-cap), threads 1,2,4,
rounds 7, preflight residue A/A 5 rounds, aa_gate 3%,
noisy=fail. Hypotheses
`bench-runpod/hypotheses/cpu5c-8-t124-eu-ro-1-stack-s701.md`.

## Verdict: INCONCLUSIVE — host noisy, counts as slot 2/3

Judge step: "host noisy: A/A IQR above the gate (numbers
not quotable)", bench_exit 3. No retry, no 4th run;
slot 3 remains. Paired ratios from this pod are NOT
quotable and are not claimed here; raw results in
artifact `runpod-bench-52429290924-1` (id 18107496511,
320129 bytes; download redirect refused by PAT helper,
numbers not recovered — report.py now emits a one-line
::notice with verdict/cpu/metrics for slot 3).

Pod proof: create 01:58:11Z, delete step success
02:12:59-02:13:00Z (workflow confirms 404), cleanup job
162191216398 success. Lifetime ~14.8 min at cpu5c
8 vCPU ($0.035/vCPU/hr catalog = $0.28/hr) => ~$0.069.
Slot 1 ~$0.010 + slot 2 ~$0.069 = ~$0.079 total (< $2).

## Hypotheses checked

| id | metric | predicted | measured | result | what it changes |
|---|---|---|---|---|---|
| H1 | preflight_aa_iqr_max | <=3 | in artifact, not recovered | inconclusive | bench ran 14.5 min follow step, past preflight window; section A/A gate tripped (exit 3) |
| H2 | stack_over_residue_t1_pp | >=1.05 | not quotable | inconclusive | no promotion evidence from slot 2; GH strata stand (EPYC 1.2032 / Xeon 0.954-0.982 pre-vendor-cap) |
| H3 | stack_over_residue_t1_tg | >=0.99 | not quotable | inconclusive | GH Xeon tg 1.0026/1.0030 pass stands |
| H4/H5 | aa_iqr_t1_pp/tg | <=3 | >3 (gate tripped) | failed | cpu5c host noise like cpu3c slot 1; slot 3 same protocol, expect possible repeat |
| H6/H7 | ratio_t1_pp/tg | baseline | not quotable | inconclusive | residue/ggml RunPod baseline still owed; slot 3 carries it |
| H8 | stack_over_ggml_t1_pp | >=0.70 | not quotable | inconclusive | north star unchanged |

Stack GH Actions gate [GH Actions t1]: EPYC 9V74 pp128
1.2032 pass (52424517141); Xeon 6975P-C pp128 0.9817
(52420522099); Xeon 8573C pp128 0.9679 pp512 0.9541
tg128 1.0026 tg512 1.0030 (52426336761). Vendor-cap
(AMD B8/B4, else lane16) landed after Xeon runs;
identity ALL PASS + KL 0.0 [VM t1]. Promotion: NO flip
(slot 2 inconclusive, pp gate stratum-conditional);
s702 slot 3 + s703 packet decide. Rollback
engine-v20-residue.
