# s587 — simd quant fused candidate

Mechanism (candidate `engine-v20-fusionw2`, exact):
1. Vectorized finite guard in `quantize_block`: the
   256-iteration scalar `guard_finite(x[j])` loop
   (predicate `x*0.0 == 0.0`) becomes Simd<f32,8>
   `x*0 == 0` bitmask checks, same predicate per
   element, same fail message. Every quantize site
   (prefill repack + decode) pays this today.
2. Prefill norm-quant fuse (P1-14 form): per token,
   `rmsnorm_into` then immediately quantize+scatter
   that token's blocks into ActsT (new
   `rmsnorm_quant_repack`), instead of norming the
   whole chunk into `hn_c` then re-reading it in
   `quantize_repack`. `hn_c` still filled identically;
   pad tokens still zero-acts. Same values, same
   quantize_block, same scatter indices.

## Hypotheses

Before any build/bench [VM t1], pp128/gen128 paired
interleaved candidate/shipped, `--vnni auto`, f32:

- H1 identity: gen_sha `6f9867799d6f` all --vnni
  modes, f16 `4a9dee8c4031`, Paris, check.py PASS.
  Why: predicate/values/order unchanged by
  construction; only loop form + scheduling change.
- H2 prefill: paired pp median **1.005-1.025x**
  (s587+s607 combined). Why: s487 priced the scalar
  guard at +183 ns/block in C form (guard_scalar
  0.42-0.44x of unguarded; guard_simd 0.94-0.96x),
  engine estimate ~1% pp / ~0.4% dec, and named the
  SIMD guard the actionable Rattle fix — never
  integrated. quantize_repack share 6.75% pp (s673)
  bounds it. Norm fuse adds 0-0.5% (hn_c cache-hot),
  s607 denom +0.1-0.5%. Gate: >=1.01 continue
  candidate; 1.003-1.01 bundle-only; <1.003 kill.
- H3 decode: paired dec median **1.000-1.010x**
  (s587 alone; s607 decode already fused).
  Gate: no regress <0.995.
- H4 load: if loadavg1m >= 2, ratios only; a range
  straddling 1.0 widely = inconclusive, park for
  quiet/Actions confirm, do not quote absolutes.

## Hypotheses checked

- H1 HELD: check.py ALL PASS [VM t1] — gen_sha
  `6f9867799d6f` all 5 --vnni modes, f16 auto
  `4a9dee8c4031`, Paris all modes. Build 1,048,384 B
  (shipped 1,048,352 B).
- H2/H3 INCONCLUSIVE under contention: paired
  pp128/gen128 7 rounds loadavg 4.87->1.10 [VM t1]
  pp median 1.0583 range 0.6484-1.3810, dec median
  1.0474 range 0.7579-1.2809 (`../results.txt`);
  retry pp128/gen32 9 rounds loadavg 1.02->3.37
  pp median 1.0186 range 0.9631-2.1601, dec median
  1.1641 range 0.9267-2.0787 (`../results2.txt`).
  Absolutes steal-dominated (ship pp med 21-32 vs
  ~120+ quiet class; dec rounds show auto-dispatch
  flips, cf. s673). Ranges straddle 1.0 widely =>
  per H4, no speed claim either way.
- H4 HELD as method: ratios only, absolutes
  unquotable, park honestly.
- Verdict: candidate PARKED for Jon, NO promotion.
  Exactness is the landed value (guard vectorized
  with identical predicate + norm fuse, zero gen
  drift); speed confirm owed quiet [VM t1] or
  [GH Actions t1] paired before any promotion
  claim. Kill gate not triggered (not measured
  <1.003; unmeasured under load).
