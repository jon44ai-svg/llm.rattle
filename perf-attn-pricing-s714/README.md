# perf-attn-pricing-s714 — attn lane pricing (s714)

Base `origin/main` 71ea4cc (PR #400), shipped
`engine-v20-residue`, rollback `engine-v20-vnni`.
Stack/slot2 (s701) untouched. Jon overnight: improve
engine, promotion gates identity+KL+paired.

Trigger: s699 reprofile [VM t1 contended, pooled n=16,
shares only] attn = **9.90% of pp128** (range
6.28-13.29) and **10.53% of decode gen128 ctx128-254**
(8.03-15.31), second pool after TU (pp 71.05 / dec
85.40 incl. head 19.32). Question: is there an
unclaimed, meaningful, exact (bit-identical) attn
sub-step, or is the lane priced out at this stratum?

Claim-first check (board at 71ea4cc, 681 done / 22
todo / 4 doing / 6 blocked; open PRs #401 s711,
#219, #144 — no attn PR): the existing attn lane is
all unassigned todo, none claimed, none duplicated
here —

- s567 attn kvouter quiet pp512: PARKED, exactness
  held, engine speed inconclusive (3 attempts, OOM/
  gate-starved), micro bound attn-neutral (s464
  paired 1.0049/1.0926 vs A2 ctrl 1.0213/1.0133,
  mins parity; s502 kv-outer never helps), 1.02
  candidate gate NOT met.
- s598 decode attn partition: refill stub, no design.
- s617 kvread cvtph candidate: refill stub.
- s619 kv block layout: refill stub.
- s420 long-ctx KV-f16 ctx4096: PARKED todo.

This row claims none of those; it prices them plus
the one unpriced sub-pool inside attn (scalar
softmax exp/denom phase share) and either implements
an exact candidate clearing the gate below or files
the priced verdict + follow-up rows.

## Hypotheses

Written before any build/run (CLAUDE rule 12).
Shares from s699 [VM t1 contended] pp128/gen128.

- H1 Amdahl ceiling: cutting attn by 10/20/30/50%
  yields pp 1.010/1.020/1.031/1.052 and decode
  1.011/1.021/1.033/1.056. A standalone promotion-
  grade pp >= 1.05 needs a >= 48.1% attn cut;
  decode >= 1.02 needs >= 18.6%; pp >= 1.02 needs
  >= 19.8%. Any exact form whose mechanism is
  bounded below ~20% of attn cannot clear even the
  1.02 row gate alone — bundle/stack only.
- H2 existing lane bounds: (a) s567 kvouter attn
  effect <= ~3% of attn (s464 micro) => <= ~0.3%
  pp128, <= ~0.6% pp512 at s464's ~18% share —
  an order under its own 1.02 gate; (b) s598
  partition is a threading form: exactly 1.000x at
  t1, belongs to s704 t2/t4 decision, not an exact
  t1 candidate; (c) s617 cvtph touches only the
  f16 KV read path — shipped default is f32 and
  s699 stratum is f32, so 1.000x there; f16 decode
  is already 0.954-0.960x f32 quiet at short ctx
  (s296/s332), cvtph would first have to repay
  that; (d) s619 block layout is DEAD-ENDS #14
  territory (slab reuse neutral in s464/s502/s567
  forms; query-blocking spill-dead s419/s464
  0.70-0.81x [VM t1]). Prediction: no exact
  candidate >= 1.02 pp or decode exists in the
  existing lane at pp128/gen128 f32 t1.
- H3 exp sub-pool (the unpriced term): scalar
  exp+denom phase is 25-55% of `attn_decode_pair`
  at ctx~192 and 20-50% of `attn_prefill_pair`
  chunk64 [VM t1 micro, extracted shipped bodies,
  timer-instrumented, arithmetic unchanged]; dot
  phase 25-45%, weighted-V phase 25-45% each.
  Why: 2 exps per (kv,s) scalar vs 32 SIMD
  mul-adds per (kv,s) shared across the head pair;
  scalar expf latency/throughput is the only
  non-SIMD term. If exp phase < 15% of attn, even
  deleting it is < 1.6% decode — lane closed
  entirely. If >= 30%, a vector-exp form prices
  >= ~2% decode/pp but is NOT bit-exact (polynomial
  exp changes probs bits) => KL-gated row, never
  an identity candidate.
- H4 micro identity: timer-instrumented extracted
  bodies produce bit-identical output checksum to
  the uninstrumented extracted bodies on the same
  inputs [VM t1]; phase shares sum to 90-110% of
  uninstrumented full-body time (timer overhead
  bounded). Loadavg >= 2 or A/A spread > 10% =>
  shares labelled contended, medians only.
- H5 verdict gate (pre-registered): implement an
  exact engine candidate only if a form prices
  >= 1.02 paired pp128 or decode [VM t1 or GH
  Actions t1], bit-identical by construction, not
  DEAD-ENDS-closed and not already claimed/filed.
  Else: priced verdict, no engine change, file
  follow-up rows for any sub-pool pricing >= 2%
  under a named non-exact/long-ctx/threading gate,
  and re-scope s567/s598/s617/s619 notes only via
  new rows (their rows are not edited — unassigned
  refill stubs stay for their future claimants,
  this verdict is the pricing they inherit).

## Method

`pricing.py`: deterministic Amdahl/op-count pricing
from s699 shares + shipped shapes (28 layers, nq16,
nkv8, d128, group2). `gen_micro.py`: anchor-asserted
extraction of `attn_decode_pair` + `attn_prefill_pair`
+ `guard_denom` from `engine-v20-residue/engine.rt`,
timer-instrumented copies (phase accumulators only,
no arithmetic/order/layout change) + uninstrumented
control; `build.sh` compiles with the pinned rattle
compiler; micro runs decode ctx192 (gen128 mean pos)
and prefill chunk64 (pp128 mean), interleaved
rounds, taskset t1, checksum + phase shares.
Bench-harness rule 14: this is a phase-share micro,
not a candidate-vs-shipped paired bench (no
candidate exists unless H5 fires); manifest.json
records the design/gates, deviation noted as in
s699 precedent.
