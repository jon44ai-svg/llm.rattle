# s708-head-dispatch — decode head Q6 dispatch candidate (s708, 2026-12-31)

Candidate only, flag-free (replaces `--vnni auto` decode dispatch
logic), NO promotion. Shipped `engine-v20-residue` untouched; this
dir is a candidate copy. Foreign TU UNPROVED, unchanged (s416).

Trigger: s581 Actions rerun passed its gate —
[GH Actions INTEL-R t1, Xeon Platinum 8573C] run 52856284274,
5 rounds: shipped residue `--vnni auto` vs `--vnni off` paired
decode 1.1028x [1.0927..1.1148] (>=1.03 gate), prefill 3.0298x,
A/A 1.0021/0.9988, gen_sha `6f9867799d6f` every run; micro
c_matvec med 0.714 [0.705..0.719] (s581-q6-actions/README.md).
s708's gate says: s581 >=1.03 -> build/bench the engine head-Q6
dispatch candidate against engine decode >= 1.02 paired exact,
else close per kill line. Head pool = 19.32% of decode (s699);
head = wout Q6 151936x1024; shipped auto already routes head to
the TU argmax when its 2-tensor sum-of-times coin picks TU (which
it did on the s581 Actions runner) and to `argmax_r32_q6` when
it picks portable.

Available engine form of "head Q6 dispatch" in-repo: the s676
per-shape-class dispatch candidate (`engine-v20-dispatchshape/`,
P2-03), which benches 6 shape classes including the head class
(wout Q6 151936x1024) with AB/BA reps, min-per-path statistic,
L3 eviction before every timed rep, and TU-only-if->=2%-win
hysteresis, routing each class independently. s676 [VM t1
contended] measured paired decode 1.0009 / prefill 0.9921 vs
shipped, identity PASS, NO promotion. There is no separate
portable "head-tile" form implemented in the repo; s581's micro
(c 0.714, TU faster than rowlane) and engine (TU 1.10x) say the
portable head tile is not the winning path, so this row tests the
one engine form that exists: per-shape-class dispatch incl head.

Candidate build here: 3-way merge base `engine-v20-vnni`,
ours `engine-v20-residue` (shipped), theirs
`engine-v20-dispatchshape` (s676) — clean merge, 0 conflicts,
8895 lines. Diff vs shipped residue is exactly the 8 dispatch
hunks (274 +- lines: vnni_bench_decode + load-time class
benching/routing; arithmetic, kernels, prefill routing, TU .c
files from residue unchanged). Candidate `engine.rt` sha256
`5acfd3023f9183eae32804df83e141b9fbb7a343e9b885aaac76af50c503a99f`.

## Hypotheses

Written before first dispatch (rule 12).

- H1 identity [GH Actions t1]: gen_sha `6f9867799d6f` every
  `--vnni auto` run on both pp128 shapes for both arms, Paris
  verify clean. Why: dispatch only picks between two bit-identical
  decode paths (s676 H1 check.py ALL PASS); arithmetic untouched.
- H2 paired decode [GH Actions t1]: candidate/shipped paired
  median decode (pp128-tg, gen128) >= 1.02 = s708's gate is
  unlikely to pass; pre-registered prediction **0.99-1.02**
  (call it parity, verdict below-gate unless >=1.02). Why: on the
  clean s581 runner shipped auto's coin picked TU (auto decode
  1.1028x vs off), and TU's win there is large; per-class min
  timing with >=2% hysteresis on a clean host should pick TU for
  every class including head (s676 L3-eviction head ratio ~1.08
  TU-favour), which routes identically to shipped auto -> ~1.00.
  Any deviation >2% must come from a class where the candidate
  routes portable although shipped auto routed TU (hysteresis: a
  class TU-win <2% goes portable) — that only loses unless the
  clean runner's per-class truth differs from the coin's
  aggregate truth.
- H3 prefill [GH Actions t1]: candidate/shipped paired median
  pp128-pp 0.99-1.01. Why: prefill routing is unchanged by s676
  (only decode dispatch changes); prefill 3.0298x auto/off on this
  host confirms TU prefill is on in both arms.
- H4 noise control [GH Actions t1]: A/A (residue duplicated)
  median within 0.98-1.02; outside -> inconclusive-aa.

## Decision / kill line

Board gate: engine decode >= 1.02 paired exact. So:
- H1 exact AND A/A clean AND H2 paired decode >= 1.02 ->
  s708 done as candidate (demonstrated engine decode win); NO
  promotion, shipped pointer stays `engine-v20-residue`, Jon's call.
- Otherwise (the predicted case: ~1.00 < 1.02) -> s708 closes per
  its kill line: "s581 >=1.03 then engine decode >=1.02 paired
  exact, else close"; keep shipped dispatch, no engine change.
Either way no default change, no promotion, no download, no
RunPod spend.

## Method

Runner dispatch reuses `.github/workflows/bench-s648.yml` at
throwaway ref `hermes/s708-run` (never merged): on that ref the
`engine-v20-vnni/` directory is replaced by this candidate dir (so
the workflow's `engine_v20` build is the candidate) and
`bench-s648/manifest.json` is replaced by the committed
`s708-head-dispatch/manifest.json`; on main the same manifest is
the record (targets baseline `residue` = engine_residue, candidate
`cand` = engine_v20 built from this candidate). Workflow itself
unchanged (hermes PAT cannot push `.github/workflows/` without
workflow scope). Harness runs `--rounds 9 --exit-on identity
--var model=...`:

- shapes pp128-pp (metric pp, gate 1.0) and pp128-tg (metric tg,
  gate 1.02 = s708 gate), ids `engine-v20-residue/ids_pp128.txt`.
- both arms `--vnni auto`, taskset cpu0 t1; A/A auto control.
- model sha256 `ac2d9771...524a`; compiler f7dca19; numbers
  [GH Actions t1] + host stamped (s717), never compared to [VM t1].

Pins: candidate source `s708-head-dispatch/engine.rt` sha256
`5acfd3023f9183eae32804df83e141b9fbb7a343e9b885aaac76af50c503a99f`;
baseline shipped source sha256
`b7cc1820c7cfedd3d1b2a214e6cbfbff2e0762cdd184ffbfa8111c859e8efef2`.
(Merge provenance: base vnni `engine-v20-vnni/engine.rt`, ours
residue, theirs dispatchshape, `git merge-file` clean.)

## Hypotheses checked

(filled after the run; never edit the Before section above)
