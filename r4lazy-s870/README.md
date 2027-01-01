# s870 R4 lazy/free shipped copy (s848 follow-up)

s848 (`perf-r4int-s848/`): `RATTLE_R4=1` eager duplicate
decode gate passed (paired GEN=256 decode 1.0839x [VM
EPYC-9D25 t1]) but costs pp 0.93-0.98x, load_s ~1.48x,
bytes/RSS ~2x (648,509,440 -> 1,297,018,880). Its follow-up:
"free shipped decode copy or build R4 lazily after prefill
(embed/prefill still need shipped)".

Design (flag default OFF; promotion Jo's): new mode
`RATTLE_R4=lazy`. Create/load/prefill run shipped-only (1x
bytes, footprint = flag-off). First q8k decode call per
tensor (zmm tier, rows%64==0) transposes shipped -> R4x16,
then frees the shipped copy (steady state 1x, R4 layout).
Embed serves from R4 when shipped is gone (tied head
converts at first argmax; next-token embed must stay exact).
Reversible: prefill matmat / non-q8k matvec after conversion
rebuild shipped from R4 and free R4 (next decode re-lazies),
so no phase-order fence. Alloc failure at conversion keeps
shipped layout (fallback, never fails decode). `=1` eager
s848 behaviour unchanged. UNPROVED foreign C, same status.

## Hypotheses

Written before implementation/bench. Host [VM EPYC-9D25 t1],
taskset cpu3, bench flock, loadavg recorded; paired rotated
off/eager/lazy, same binary, pp128/gen256 (241 gen ids),
gen_sha asserted every run.

- H1 identity: gen_sha `6f9867799d6f` pp128/gen128 all
  `--vnni` modes + Paris, flag lazy AND off; f16 auto
  `4a9dee8c4031` lazy. C harness: q8k/embed/non-q8k/prefill
  outputs bitwise equal across off/eager/lazy incl. after
  lazy conversion and after rebuild-shipped. Why: conversion
  is a pure layout transpose of identical values; per-row
  ops unchanged (s848 H1).
- H2 prefill [VM t1]: paired pp lazy/off **0.99-1.01x**
  (vs eager 0.93-0.98 in s848). Why: during prefill lazy
  footprint/code = off; only head may convert at prefill-end
  sampling. Gate: median >=0.99.
- H3 decode [VM t1]: paired GEN=256 decode lazy/off
  **1.02-1.08x**, gate >=1.02. Why: eager was 1.0839;
  lazy pays one-time transpose of ~648MB inside decode_s
  (first step, all tensors) amortized over 241 steps, then
  R4 kernel + 1x footprint (less TLB/cache pressure than
  eager 2x, may claw some back).
- H4 RSS/bytes: banner bytes lazy = off = 648,509,440
  (eager 2x). rss end lazy/off **0.95-1.05**, lazy/eager
  **0.55-0.65**; rss after_prefill lazy ~= off. HWM lazy
  > off (transient both-copies during per-tensor transpose,
  freed tensor-by-tensor so peak < eager steady 2x).
- H5 load [VM t1]: paired load_s lazy/off **0.95-1.05**
  (vs eager ~1.48). Why: create path = off.

## Hypotheses checked

[VM EPYC-9D25 t1] taskset cpu3, flock, 9 rotated rounds
pp128/gen256, gen_sha asserted every run; loadavg 1.3-4.7
(other night lanes; steal rounds visible in results.txt).
First implementation allocated fresh R4 buffers + freed
shipped: conversion page faults priced ~1s into decode,
lazy dec <= off (sessions 1-2, superseded). Final: layouts
are byte-size-identical, so conversion is an IN-PLACE
per-64-row-segment transpose reusing the shipped buffers
(one segment scratch, pointers alias) -- no alloc/faults.
Reproduce: `OUT=/tmp/r4lazy-s870 python3
engine-v20-residue/build.py`, harness `cc -O3
-march=x86-64-v2 -ffp-contract=off r4lazy-s870/
test_convert.c engine-v20-residue/vnni_decode.c
engine-v20-residue/vnni_prefill.c -lm` under each
RATTLE_R4 value, bench `r4lazy-s870/bench_paired.py`.

- H1 identity: **held.** check.py ALL PASS flag lazy:
  gen_sha `6f9867799d6f` all --vnni modes + Paris, f16
  auto `4a9dee8c4031`, banner bytes 648,509,440. Harness
  hash identical off/eager/lazy (`607d5db894f33fa3` Q4,
  `cb0188e8cb7c0848` Q6) across embed->q8k->argmax->
  embed(R4)->matvec(rebuild)->prefill->q8k(re-lazy)->
  embed; bytes lazy==off, eager 2x.
- H2 prefill >=0.99: **held (median).** lazy/off pp paired
  median **0.9908** [0.9059..1.2500 steal range]; eager/off
  0.9860 same session. Med pp lazy 109.58 vs off 110.60.
- H3 decode >=1.02: **inconclusive this session.** lazy/off
  paired median **0.9911**, but rounds 6-8 lazy arms ate
  steal (dec 24.07/12.49/11.11, loadavg to 4.67) while
  quieter rounds 2-4 gave 1.1003/1.0546/1.0913; eager/off
  median 1.1166 same session (s848 quiet 1.0839). In-place
  conversion removed the alloc-version penalty (dec<=off
  consistently -> ~eager in clean rounds); a quiet-session
  re-run is the remaining gate evidence. Flag stays off.
- H4 RSS/bytes: **held, stronger than predicted.** bytes
  lazy=off=648,509,440, eager 1,297,018,880. Paired medians
  lazy/off: rss after_prefill **1.0001**, rss end **1.0002**
  (731,268 vs 731,096 KiB med), HWM **1.0000** (867,636 vs
  867,600; in-place => no transient 2x, H4 HWM sub-predict
  failed in our favour). lazy/eager rss_end **0.5356**
  (eager med 1,365,256 KiB). Outlier rounds (rss_pp
  1,126k in one off + two lazy runs) = engine load-time
  store-choice race under steal, arm-independent.
- H5 load: **held.** lazy/off load_s paired median
  **0.9824** (med 2.20 vs 2.22s); eager/off 1.3674
  (med 3.31s).

Verdict: KEEP `RATTLE_R4=lazy` default off. It removes
every s848 eager cost (pp/load/RSS/HWM all = flag-off,
bytes 1x) while keeping the R4 decode kernel; decode
magnitude needs one quiet paired session to quote vs the
>=1.02 gate. No promotion (Jo), no notebook change
(defaults unchanged).
