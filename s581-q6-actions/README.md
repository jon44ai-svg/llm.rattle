# s581-q6-actions — Q6 roofline stage2 on GH Actions (s581, 2026-12-31)

Closure rerun owed by `perf-micros-wnext` (s581 PARKED quiet-owed:
VM sibling contention gave TU decode paired 0.7614/0.954 and micro
c 0.881 spread 0.33-2.95, so stage 2 stayed undecided). This row
runs the same two questions on a labelled GitHub Actions runner:
TU vs row-lane micro roofline, and engine `--vnni auto` vs `--vnni
off` paired on the shipped `engine-v20-residue` (no candidate, no
engine change).

No promotion, no shipped default change, no RunPod spend, no new
model download (pinned Qwen3-0.6B Q4_K_M only).

## Hypotheses

Written before first dispatch (rule 12).

- H1 micro exactness [GH Actions t1, host CPU auto-stamped]:
  `perf-vnni-decode/bench` prints boundary `bad=0`, oracle `bad=0`
  and shard0/shard1 aggregate bitwise OK in every session. Any
  nonzero bad or mismatch = micro identity fail, no micro claim.
- H2 micro roofline [GH Actions t1]: paired c_matvec median
  0.62-0.80 across 3 sessions (foreign VNNI TU vs row-lane runtime
  ratio; <1 = TU faster; s317 quiet [VM t1] was 0.694). Why: same
  TU/shapes, no model; Actions runner is a dedicated vCPU set with
  low steal, so the quiet ratio should sit near s317. If H2 holds,
  remaining Q6 headroom is TU-internal (multi-acc/epilogue) or
  dispatch; portable Q6 stays closed (s480+s460).
- H3 engine paired [GH Actions t1]: shipped residue `--vnni auto`
  / `--vnni off` paired median decode (pp128-tg, gen128) >= 1.03;
  prefill (pp128-pp) 1.5-2.3; gen_sha `6f9867799d6f` every run and
  Paris verify clean. Why: prior VM contended auto/off decode
  0.7614/0.954 (contention), pre-v20 Actions auto/off 1.223
  decode / 2.267 prefill, v20 R8 fallback confirmed s561 -> the
  TU should win decode on an uncontended runner; prefill is the
  TU matmat's strong arm.
- H4 noise control [GH Actions t1]: harness off-vs-off A/A median
  within 0.98-1.02 (`aa_tolerance` 0.02); outside -> the harness
  marks the verdict inconclusive-aa, no ratio claimed.

## Decision / kill line

Derived from s708's gate ("s581 quiet/Actions paired >=1.03 first,
then engine decode >=1.02 paired exact, else close"):

- H1+H3+H4 pass (decode paired >=1.03, identity clean, A/A clean)
  -> s581 done; stage 2 says TU decode wins paired on this stratum;
  s708 proceeds to the engine head-Q6 dispatch candidate against
  its own >=1.02 gate, else s708 closes.
- H3 decode <1.03 with clean A/A and identity -> s581 done with
  stage2 closed for this stratum (TU loss is real on Actions
  Xeon/EPYC instead of VM contention); s708 closes per its kill
  line, shipped dispatch unchanged.
- A/A outside 0.98-1.02 or identity fail -> inconclusive, no speed
  claim; stage 2 stays owed with this record.

Either way: no promotion, no shipped engine/default change; numbers
are [GH Actions t1] only and not compared to [VM t1].

## Method

Runner dispatch reuses `.github/workflows/bench-s648.yml` (workflow
files cannot be added by the hermes PAT: GitHub rejects pushes
touching `.github/workflows/` without `workflow` scope). The
throwaway branch `hermes/s581-run` (never merged) replaces
`bench-s648/manifest.json` with the committed
`s581-q6-actions/manifest.json`; dispatching `bench-s648` on that ref
runs the harness + artifact with `--exit-on identity`, and the
workflow itself is unchanged. `s581-q6-actions/workflow.yml.template`
is the same run as a standalone workflow for a credential with
workflow scope; it builds only residue and runs micro before the
harness. Manifest (`rounds` 5, override to 5 via dispatch input):

1. `micro_c` target (generic adapter, gate false): `bash
   perf-vnni-decode/build.sh` (gcc, local C micro, no model) and
   `taskset -c 0 ./perf-vnni-decode/bench 9`, once per shape/round;
   parsed `c_matvec med=<value>`. H1 exactness lines are in the job
   log of the dispatch (and `s581-q6-actions/micro-*.log` grabbed
   from it).
2. engine targets on shipped `engine-v20-residue` built by the
   workflow `build-actions.sh` with the pinned compiler f7dca19
   (model sha256 `ac2d9771...524a`): baseline `off`, candidate
   `auto`, shapes pp128-pp (metric pp, gate >=1.03) and pp128-tg
   (metric tg, gate >=1.03), gen_sha pin `6f9867799d6f` + Paris
   verify, A/A control auto-generated.
3. Raw logs + `bench-result/1` artifact kept 90 days; summary
   appended to the job summary; numbers labelled [GH Actions t1]
   and host-stamped by the harness (s717).

Pins: engine source `engine-v20-residue/engine.rt` sha256
`b7cc1820c7cfedd3d1b2a214e6cbfbff2e0762cdd184ffbfa8111c859e8efef2`;
ids `engine-v20-residue/ids_pp128.txt`; model sha256
`ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`;
compiler f7dca19eebf4b7552fce66cf3fc13e86b7353dfb; base main
`24205f5`.

## Hypotheses checked

(filled after the run; never edit the Before section above)
