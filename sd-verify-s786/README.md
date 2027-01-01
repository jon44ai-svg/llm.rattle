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
