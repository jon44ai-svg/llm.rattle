# SD verify = batching over draft tokens: cost model + exact spike (s786)

Question: speculative decoding (SD) verify pass over k drafted tokens is
just batching m=k+1 rows (last accepted + k drafts) through the target.
Weights stream once for all m rows; KV is read once per row (each query
attends over ctx). So the memory roofline (s785) predicts a verify cost
ceiling c(m)=T_verify(m)/T_decode(1) far below m — if a verify kernel
actually reaches the roof. Prior forms did not: row-lane c(k=4)~4.2 vs
gate <=2.2, c(2)=1.547 no knee [VM t1 paired] (docs/DEAD-ENDS.md #10).
This row: (1) exact cost model, (2) synthetic exact spike measuring
whether a weight-stream-once batched dot can approach the roof at all
[VM t1], (3) keep/kill vs the >=1.02 speedup gate.

Exactness/KL: model + synthetic integer spike only; no engine change,
no sampling change. Spike checksums must be bit-exact batched vs
separate passes (integer arithmetic, order fixed per row).

## Hypotheses (pre-registered 2027-01-01, before the spike run)

- H1 (model arithmetic): roof c(m) at Qwen3-0.6B Q4_K_M (W=390.8 MB,
  f32 KV 229,376 B/ctx-token, s785) is c(2)=1.10, c(3)=1.20, c(5)=1.40,
  c(9)=1.81 at ctx192; c(5)=1.93 at ctx512; c(5)=3.63 at ctx4096.
  Why: c(m)=(W+m*KV(ctx))/(W+KV(ctx)); KV share grows with ctx, so SD
  verify advantage dies at long ctx with f32 KV.
- H2 (spike): synthetic batched int8 weight-stream (256 MiB weights read
  once, m activation rows, exact int32 accumulators) [VM EPYC-9D25 t1,
  taskset] gives c(2)<=1.35, c(5)<=2.2, c(9)<=3.5 — above H1 roof
  (compute per row is real: m MACs per weight byte) but far below the
  dead row-lane c(k=4)~4.2, because weights are read once, not m times.
  Falsifier: c(5)>2.2 means even the ideal stream form misses the old
  gate and SD verify is compute-bound dead on this CPU class.
- H3 (gate): with draft cost delta=0 (free drafter, e.g. prompt-lookup)
  and acceptance alpha=0.7, k=4: E[tokens/round]=(1-a^5)/(1-a)=2.77;
  speedup ceiling at roof c(5)=1.40 (ctx192) is ~1.98x, at spike c(5)
  (H2 <=2.2) >=1.26x — both clear keep >=1.02. At alpha=0.5, E=1.94,
  roof speedup 1.38x, spike-form >=0.88x (kill unless c(5)<=1.90).
  Break-even alpha at c(5)=2.2 is ~0.62 (delta=0).
- H4 (ctx kill line): at ctx4096 f32 KV, roof c(5)=3.63 > E max at
  alpha=0.8 (3.36), so SD cannot win at long ctx until KV bytes shrink
  (f16 KV halves KV term: c(5) ctx4096 ~2.7; still alpha>=~0.75).

Gate: keep SD-verify direction only if spike c(5)<=2.2 [VM t1] (old
gate, DEAD-ENDS #10 reopen condition: dot-form verify clearing it) AND
model shows >=1.02 at a plausible (alpha,delta,ctx); else record kill
with the measured c(m) curve.

## Measured [VM EPYC-9D25 t1, taskset -c 1, best of 7 interleaved]

Synthetic 256 MiB weight stream, COLS=4096, exact integer checksums
(batched == single/scalar reference, all rows). Two runs each, stable.

| form | c(2) | c(3) | c(5) | c(9) | note |
|---|---:|---:|---:|---:|---|
| scalar int8 (spike.c, gcc -O3 -march=native) | 1.45 | 2.07 | 3.36 | 5.82 | compute-bound ~23 GMAC/s; no VNNI emitted |
| VNNI vpdpbusd u8xs8 (spike_vnni.c) | 0.99-1.03 | 0.98-1.00 | 1.60-1.62 | 2.54-2.55 | stream 16.7 GB/s @m1; 51 GMAC/s @m5, 59 @m9 |

VNNI form is memory-bound to m=3 (extra rows free), compute-bound after.
Scope: synthetic u8 weights = 1 B/MAC; Q4_K_M ~0.65 B/MAC, so real
verify is more compute-bound. Model compute term (model.py c_compute,
params~0.6G MAC/tok approx, spike rates): c(5) ctx192 = 2.26 @51 GMAC/s
(1.95 @59), c(3) ctx192=1.36, c(5) ctx512=1.93 (bytes-bound),
c(5) ctx4096=3.83 (KV-bytes-bound). Dequant/repack to u8 not costed —
integration must repack once (amortised) or dequant per weight once
(shared over m rows, helps vs decode); unmeasured here.

## Hypotheses checked

- H1 PARTLY: c(2)=1.101, c(3)=1.203, c(5)=1.405, c(9)=1.810 @ctx192 and
  c(5)=1.924 @ctx512 held exactly; c(5)@ctx4096 predicted 3.63 was an
  arithmetic error in the pre-registration — exact 3.825 (stronger).
- H2 FAILED for scalar form (c(5)=3.36 > 2.2), HELD for VNNI dot-form
  (c(2)~1.0<=1.35, c(5)=1.61<=2.2, c(9)=2.55<=3.5). Form is everything:
  same bytes, 2.1x apart at m=5. This clears the DEAD-ENDS #10 reopen
  condition (dot-form verify c(k=4)<=2.2) in synthetic form.
- H3 HELD direction, tighter: at compute-adjusted c(5)=2.26 ctx192,
  alpha=0.7/delta=0 speedup 1.23x (>=1.02 keep); alpha=0.5 gives 0.86x
  (kill); break-even alpha=0.60. k=2 (m=3, c=1.36) is the sweet spot:
  alpha=0.5 already 1.29x, break-even alpha=0.30.
- H4 HELD stronger: ctx4096 f32 c(5)=3.83, alpha=0.8 speedup 0.88x;
  f16 KV c(5)=3.18, break-even alpha=0.78. Long-ctx SD dead until KV
  bytes shrink; short/mid ctx is where SD lives.

## Verdict: KEEP (conditional), kill lines recorded

Keep SD-verify direction for a VNNI dot-form verify at k=2..4,
ctx<=~512, IF a drafter with alpha>=0.6 (k=4) or >=0.3 (k=2) at
delta~0 exists (prompt-lookup pooled 1.20 tok/round [VM t1] implies
low alpha on general text; copy/code workloads s774/s775 differ).
Kill: scalar/row-lane verify forms (re-confirmed), ctx4096 f32 KV,
alpha<=0.5 at k=4. Next row (not this PR): repacked-u8 VNNI verify
kernel on real Q4_K_M tensors paired vs shipped decode [VM t1] —
synthetic c(5)=1.61 must survive dequant/repack + attention + head.
