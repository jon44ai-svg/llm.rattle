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
