# s605 — norm quant guard

Correctness fence for s587 fusion (lane09: claim as
pair). Not a speed row: s673 norm_quant 0.62% decode /
norm 0.85% prefill, below the 3% standalone gate.
Deliverable: `guard_test.py` — exact model of the
scalar guard + quantize_block contract vs the fused/
vectorized forms, adversarial cases, negative controls.

## Hypotheses

Before running the harness:

- H1 predicate equivalence: vectorized guard
  (`x*0==0` per lane) accepts exactly the finite f32
  set the scalar guard accepts, over structured
  classes (zero, -zero, subnormal, tiny <2^-121,
  normal, max, inf, -inf, NaN payloads) + random
  bit patterns. Why: same IEEE predicate per element.
- H2 quantize contract preserved under fusion:
  amax==0 => d=0/qs=0/bsums=0; 0<amax<2^-121 =>
  guard fail; first-wins signed-max ties (incl.
  +amax before -amax and reverse); clamp at 127
  (the -127/max element); bsums = exact i16 block
  sums. Model-checked on adversarial + random blocks.
- H3 negative controls bite: dropping the finite
  guard lets a NaN block produce silent non-NaN acts
  (the s208 failure the guard exists for); dropping
  the tiny-amax guard overflows iscale to inf.
  Harness must demonstrate both, else it proves
  nothing.
- H4 engine identity (shared with s587 H1):
  gen_sha pins hold in candidate; guard change does
  not alter any accepted input's acts.

## Hypotheses checked

- H1 HELD: predicate == finite on 200,021 patterns
  (structured classes + random bits), guard_test.py.
- H2 HELD: zero/-zero, tiny-amax fail (3 cases),
  first-wins ties both orders, clamp 127, bsums
  exact, 2,000 random blocks qs in [-127,127].
- H3 HELD: NaN block without guard yields finite d
  and sane qs (silent); tiny amax iscale=inf.
- H4 HELD: candidate check.py ALL PASS, gen_sha
  pins unchanged (see s587).
- Verdict: DONE correctness fence; speed n/a
  (share <3% standalone per s673).
