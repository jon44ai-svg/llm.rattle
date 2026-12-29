# RunPod slot 3/3 FINAL — stack vs residue vs ggml [RunPod cpu5c t1] (s702)

Run 52432006176, 2026-12-29 02:18-02:41 UTC, cpu5c 8 vCPU
EU-RO-1, candidate=stack (vendor-cap), threads 1 ONLY,
rounds 9, residue A/A preflight 5 rounds, aa_gate 3%,
noisy=fail. Hypotheses
`bench-runpod/hypotheses/cpu5c-8-t1-eu-ro-1-stack-s702.md`
(pre-registered PR #410, CI green, merged before verdict).

## Verdict: INCONCLUSIVE — host noisy, budget spent 3/3

Judge annotation: "host noisy: A/A IQR above the gate
(numbers not quotable)". Follow step ran 02:18:45-02:41:15
UTC (full bench, not a preflight abort: preflight passed,
in-section A/A IQR > 3%). Paired ratios NOT quotable, not
claimed. No retry, no 4th pod — Jon's exactly-3 spent:
slot 1 cpu3c inconclusive ~$0.010, slot 2 cpu5c
inconclusive ~$0.069, slot 3 cpu5c inconclusive ~$0.106
(22.8 min pod lifetime 02:18:30-02:41:17 UTC at
$0.28/hr cpu5c 8 vCPU). Total ~$0.185 (< $2).

Pod proof: create 02:18:30Z, delete step success
02:41:17-02:41:18Z (workflow confirms gone), cleanup job
162203782789 success 02:41:25-02:41:31Z. Artifact
`runpod-bench-52432006176-1` id 18108518133, 396662 bytes,
sha256 c235df4a...; download/log redirects refused by PAT
helper, raw numbers + pod CPU vendor not recovered. The
::notice line was dropped by the workflow grep pattern
(`^::(warning|notice)::` vs emitted `::notice title=...`);
fixed + regression test in this PR (17 tests). Numbers
would not be quotable either way; vendor stratum of this
pod is therefore unknown, recorded as such — no AMD
confirmation, no AMD-miss claim from slot 3.

## Hypotheses checked

| id | metric | predicted | measured | result | what it changes |
|---|---|---|---|---|---|
| H1 | preflight_aa_iqr_max | <=3 | passed (full bench ran; exact IQR in artifact) | held | preflight clean does not imply section clean on cpu5c |
| H2 | stack_over_residue_t1_pp | >=1.05 AMD | not quotable | inconclusive | no RunPod AMD confirmation; GH EPYC 1.2032 stands alone |
| H3 | stack_over_residue_t1_tg | >=0.99 | not quotable | inconclusive | GH decode pass stands |
| H4/H5 | pp512 pp/tg | >=1.05/>=0.99 | not quotable | inconclusive | as H2/H3 |
| H6/H7 | aa_iqr_t1_pp/tg | <=3 | >3 (judge gate tripped) | failed | cpu5c section noise 2/2 pods; A/A gate did its job |
| H8/H9 | ratio_t1_pp/tg | baseline | not quotable | inconclusive | residue/ggml RunPod baseline still owed, no slots left |
| H10 | stack_over_ggml_t1_pp | >=0.70 | not quotable | inconclusive | north star unchanged, not reached |

## Promotion decision (s703): PARK, no flip

Slot 3 not clean => §5 paired gate not satisfied on
RunPod; reprio#4: AMD-miss/ambiguous = park for Jon, gate
never redefined. Shipped pointer stays
`engine-v20-residue`, rollback same. Packet:
`docs/PROMOTION-STACK-S703-PACKET.md`.
