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
