# Clean AMD paired bench: engine-v20-stack vs engine-v20-residue (s720)

Jon chose B (2026-12-29): hold stack promotion for a clean
AMD-stratum paired run. Go-ahead 2026-12-30 12:20 IST:
worktree off origin/main `f4f4ff7`, run the bench, PR and
merge on green. **No promotion flip in this row** — the
verdict returns to Jon; shipped pointer stays
`engine-v20-residue` whatever the numbers say.

Candidate: `engine-v20-stack` (s697 B-tile cap, AMD
vendor-dispatched PR #408, + s709 diet2 exact transform).
Baseline: shipped `engine-v20-residue`. Identity exact +
KL bitwise already PASS (packet
`docs/PROMOTION-STACK-S703-PACKET.md` §5 gates 1-2);
this row supplies gate 3, the paired speed evidence, on a
clean AMD stratum. Prior: EPYC 9V74 pp128 1.2032
[GH Actions t1] (run 52424517141); RunPod exactly-3 all
inconclusive A/A IQR >3%, numbers not quotable.

Method (pre-registered, rule 12): GH Actions
`bench-stack-amd.yml` workflow_dispatch, interleaved
stack-vs-residue + residue-vs-residue A/A + ggml b13368
info arm in the same run, same model (Qwen3-0.6B
Q4_K_M, sha256-pinned), quant, prompt/ids, ctx and
threads t1 (taskset cpu0) for every arm. Shapes from
`engine-v20-stack/manifest.json`: pp128-pp, pp128-tg
(tg128), pp512-pp, pp512-tg (decode after pp512,
reported tg512 in prior rows), gen128, rounds 9.
Non-AMD runners fail fast at the CPU gate step before any
download/build (stratum miss, not a bench result); retry
dispatch up to 6 total until an AMD EPYC runner is drawn.
Every label carries the host CPU model:
[GH Actions AMD <model> t1]. No VM HF downloads, no
RunPod spend.

## Hypotheses

Written 2026-12-30 before first dispatch (rule 12).

- H1 identity [GH Actions AMD <model> t1]: gen_sha
  `6f9867799d6f` both arms on pp128 shapes, equal gen_sha
  stack vs residue on pp512 shapes, Paris verify both
  arms, identity_ok every shape. Why: stack is bitwise
  exact vs residue (VM + KL 0.0, rerun after vendor cap);
  AMD path is the measured cap path. Any mismatch =
  identity-fail, no speed verdict claimed.
- H2 prefill [GH Actions AMD <model> t1]: paired median
  stack/residue pp128 1.15-1.25, pp512 1.08-1.18. Why:
  EPYC 9V74 pp128 measured 1.2032; s697-alone EPYC 9V45
  pp128 1.1852 / pp512 1.1248; diet2 adds ~1% sub-additive.
  Gate (packet §5): pp >= 1.05 both shapes.
- H3 decode [GH Actions AMD <model> t1]: paired median
  tg128 and tg512 0.99-1.02. Why: decode TU untouched by
  B-tile/diet2; Xeon stratum tg128 1.0026 / tg512 1.0030.
  Gate: decode >= 0.99 both shapes.
- H4 A/A cleanliness [GH Actions AMD <model> t1]:
  residue-vs-residue A/A paired-ratio IQR <= 0.03 and
  |A/A median - 1| <= 0.02 every shape. Why: GH Actions
  EPYC runs measured A/A medians 0.984-1.003; RunPod
  shared hosts were the noisy stratum, not Actions.
  IQR > 0.03 on any shape = inconclusive, no ratio
  claimed for that shape, gate not redefined.
- H5 stratum draw: an AMD EPYC runner is drawn within
  6 dispatches. Why: prior s701/s697/s709 dispatches drew
  EPYC 9V74/9V45/7763 and Xeon 6975P-C/8573C roughly
  half AMD. Six Intel draws = stratum unobtained,
  report as such, no gate change, no RunPod fallback.

Gate verdict (packet §5, speed part): PASS only if
identity exact (H1) + A/A clean (H4) + pp >= 1.05 both
shapes + decode >= 0.99 both shapes, on the AMD run.
Anything else = FAIL or INCONCLUSIVE as labelled, and
the promotion call stays Jon's either way.

## Hypotheses checked

Run 52730361234, dispatch 1/6 drew AMD immediately:
[GH Actions AMD AMD EPYC 9V45 96-Core Processor t1],
rounds 9, interleaved stack/residue/residue-A/A/ggml,
same model/quant/ids/ctx t1. Workflow conclusion
failure = harness verdict exit (tg128 below-gate);
bench completed, artifact `s720-bench-52730361234-1`.
https://github.com/jon44ai-svg/llm.rattle/actions/runs/52730361234

| shape | stack/residue paired median | A/A median | A/A IQR | identity | gate |
|---|---|---|---|---|---|
| pp128-pp | 1.1902 | 1.0130 | 0.0301 | gen_sha `6f9867799d6f` both, Paris ok | INCONCLUSIVE (IQR > 0.03) |
| pp128-tg (tg128) | 0.9832 | 1.0046 | 0.0153 | gen_sha `6f9867799d6f` both | FAIL decode < 0.99 |
| pp512-pp | 1.1472 | 1.0034 | 0.0348 | gen_sha `d58d6e2e9553` both | INCONCLUSIVE (IQR > 0.03) |
| pp512-tg (tg512) | 1.0059 | 0.9904 | 0.0281 | gen_sha `d58d6e2e9553` both | PASS decode >= 0.99 |

ggml/residue info arm same run: pp128 0.9931,
tg128 1.2965, pp512 1.1508, tg512 1.5332 (info only,
no north-star claim from this run). A/A IQR computed
in-workflow as inclusive-quantile Q3-Q1 of the 9
residue-vs-residue paired ratios per shape, as
committed before dispatch.

| # | predicted | measured | verdict | what it changes |
|---|---|---|---|---|
| H1 identity | exact both arms | identity_ok all shapes, gen_sha equal both arms pp128+pp512, Paris verify ok | held | identity gate stands PASS |
| H2 prefill | pp128 1.15-1.25, pp512 1.08-1.18, gate >=1.05 | 1.1902 / 1.1472 but A/A IQR 0.0301 / 0.0348 > 0.03 | inconclusive | pp ratios recorded, NOT claimed as gate evidence (H4 rule); direction consistent with 9V74 1.2032 |
| H3 decode | tg128+tg512 0.99-1.02, gate >=0.99 | tg128 0.9832 (A/A clean IQR 0.0153), tg512 1.0059 (IQR 0.0281) | failed tg128, held tg512 | decode gate FAILS on this run; no flip |
| H4 A/A clean | IQR <=0.03, median within 0.02 | medians 0.9904-1.0130 ok; IQR pp shapes 0.0301/0.0348 over | failed (pp shapes) | pp inconclusive per pre-registration; gate not redefined, no re-dispatch to chase a pass |
| H5 stratum | AMD within 6 dispatches | AMD EPYC 9V45 on dispatch 1 | held | no Intel retries needed |

## Verdict

Packet §5 speed gate: **NOT PASS** on this clean AMD
run — decode tg128 0.9832 < 0.99 on an A/A-clean shape,
and both pp shapes inconclusive by the pre-registered
A/A IQR <= 3% rule (3.01% / 3.48%) despite pp medians
1.1902 / 1.1472. Identity exact. No promotion flip;
shipped stays `engine-v20-residue`. The promotion call
returns to Jon: park stack on this evidence, or
authorize a fresh pre-registered replication (new row,
e.g. more rounds / tg128-focused) — this row does not
re-dispatch, since AMD was obtained and re-running
until a pass would be gate-shopping.

## Replication (s721) — pre-registered 2026-12-30

Jon authorized 2026-12-30 21:20 IST: "Authorize fresh
pre-registered replication (more rounds, tg128-focused)".
No promotion flip in this row; verdict returns to Jon.

Design: same workflow/manifest/model/ids/ctx/t1 as s720,
rounds **15** (was 9), interleaved stack/residue/A-A/ggml,
AMD EPYC runner retry Intel <=6 dispatches, host CPU in
label [GH Actions AMD <model> t1], identity gen_sha/Paris.

### Hypotheses (s721, before dispatch)

- R1 identity: exact both arms all shapes, as H1.
- R2 prefill: pp128 1.15-1.25, pp512 1.08-1.18 paired
  median [GH Actions AMD <model> t1]; gate pp>=1.05.
- R3 decode (focus): tg128 0.98-1.01, tg512 0.99-1.02;
  gate decode>=0.99. s720 tg128 0.9832 may be a real
  ~1.7% AMD decode cost or run noise; 15 rounds narrows it.
- R4 A/A: IQR<=0.03 and |median-1|<=0.02 every shape,
  else that shape inconclusive, no ratio claimed.
- R5 stratum: AMD within 6 dispatches.

### Combination rule (fixed before dispatch)

Combined verdict PASS (promote-ready, flip still Jon's)
iff ALL of: (a) replication identity exact + A/A clean
every shape; (b) replication pp128+pp512>=1.05 and
tg128+tg512>=0.99; (c) pooled equal-weight mean of the
two run medians (s720 + s721) tg128>=0.99 and
pp128>=1.05. Rationale: s720 tg128 failed on an A/A-clean
shape, so one lucky replication must not override it;
(c) implies replication tg128 >= ~0.997 given s720
0.9832. Any failure/inconclusive = NOT PASS, no further
re-dispatch in this row, no post-hoc rule switching.

### Replication hypotheses checked (s721)

Run 52823347692, dispatch 1/6 AMD immediately:
[GH Actions AMD AMD EPYC 7763 64-Core Processor t1],
rounds 15, interleaved stack/residue/A-A/ggml.
https://github.com/jon44ai-svg/llm.rattle/actions/runs/52823347692
(One earlier dispatch 52822920607 was cancelled before
benching: claim PR had a merge conflict, so it was
cancelled, merged clean as PR #419, then re-dispatched;
no numbers from the cancelled run.)

| shape | stack/residue | A/A median | A/A IQR | identity | gate |
|---|---|---|---|---|---|
| pp128-pp | 1.0158 | 0.9991 | 0.0080 | gen_sha `6f9867799d6f` both | FAIL pp < 1.05 |
| pp128-tg (tg128) | 1.0027 | 1.0008 | 0.0130 | `6f9867799d6f` both | PASS decode >= 0.99 |
| pp512-pp | 1.0194 | 1.0030 | 0.0157 | `d58d6e2e9553` both | FAIL pp < 1.05 |
| pp512-tg (tg512) | 1.0017 | 0.9996 | 0.0205 | `d58d6e2e9553` both | PASS decode >= 0.99 |

ggml/residue info: pp128 1.7564, tg128 1.2537,
pp512 1.8057, tg512 1.4147 [GH Actions AMD EPYC 7763 t1].

R1 identity held. R2 prefill FAILED on this host:
1.0158/1.0194 vs predicted 1.15-1.25/1.08-1.18 — the
B-tile pp gain is host-generation dependent (EPYC 7763
Zen3 here vs 9V45/9V74 in s720/prior). R3 decode held:
tg128 1.0027, tg512 1.0017. R4 A/A clean all shapes.
R5 AMD dispatch 1.

Combined verdict per pre-registered rule: **NOT PASS**.
Replication pp gates fail (1.0158/1.0194 < 1.05) despite
A/A clean; pooled tg128 (0.9832+1.0027)/2=0.9929 and
pooled pp128 (1.1902+1.0158)/2=1.1030 pass their pooled
bounds, but rule (b) fails, so no promote-ready verdict.
No promotion flip; shipped stays `engine-v20-residue`.
Stack pp gain is real on 9V45/9V74-class hosts and
~absent on 7763; any future promotion case must price
host-generation dispatch, not AMD-vs-Intel alone.
