# perf-attn-fma-s715 — attn FMA dot+V + denom-fuse bundle (s715)

Base `origin/main` 62dc947 (PR #402 s714 pricing),
shipped `engine-v20-residue`, rollback same (no pointer
flip in this row). Stack/slot2 stream (s701,
`engine-v20-stack`, `bench-s701.yml`) untouched.
Jon overnight: improve engine, promotion gates
identity/KL/paired, bits-change declared.

Filed by s714 (`perf-attn-pricing-s714/`): attn priced
out exact at pp128/gen128 f32 t1 (9.90% pp / 10.53%
decode, s699); remaining garnish = FMA dot+V
(+4-6% attn [VM t1] `archive/perf-attention-next`
pair_fma vs pair_fused, rel_l2 2.1-3.8e-7, bits
change) + s607 denom-fuse (exact, +0.1-0.5% pp,
already in unshipped `engine-v20-fusionw2` on the
pre-residue base). Combined priced +0.5-1.1% pp/decode.
Below standalone 1.02: stack/bundle garnish only,
never slot2 alone, no promotion flip here.

Candidate form (rule 13, no new engine fork):
`transform.py` anchor-asserted on shipped
`engine-v20-residue/engine.rt` ->
(1) denom-fuse: delete the 6 `probs/=denom` passes
(4 single + 2 pair, f32+f16 prefill-pair/head/
decode-simd sites; decode pair already fused),
splat `probs[s]/denom` in the V loop — same f32
division, `guard_denom` kept, exact alone;
(2) FMA: `mul_add` for every SIMD dot and weighted-V
accumulation inside the `attn_*` fns (f32+f16, pair +
non-pair fallbacks), `use core::simd::StdFloat;`
added. Scalar exact-order dot (`--attn w` dot half)
and `--attn exact` scalar attn untouched; note the
weighted-V FMA also moves `--attn w` output bits
(its dot stays exact-order) — declared below, stack
integrator must update the w bit-identity doc line
if this lands. No reciprocal-multiply (s607 exactness
rejection stands), no exp change, no TU change.

## Hypotheses

Written before any build/run (CLAUDE rule 12).
Claim commit precedes transform/build/bench.

- H1 identity drift declared [VM t1]: shipped pin
  pp128/gen128 gen_sha `6f9867799d6f` (f32) /
  `4a9dee8c4031` (f16 auto) reproduced on the shipped
  arm; candidate gen_sha MAY move (FMA single-rounding
  changes attn bits by construction) — new sha(s)
  recorded as the candidate pin, Paris PASS, gen
  n=128, rc=0 every `--vnni` mode. `--attn exact`
  candidate == shipped bit-identical (untouched
  scalar path). Why: denom-fuse is exact, FMA is the
  only bits change, rel_l2 ~3e-7 at attn output
  (perf-attention-next) rarely flips a greedy argmax
  in 128 steps, so sha may also coincidentally hold —
  either outcome is declared, neither is identity
  PASS in the exact sense. Kill: Paris fail, rc!=0,
  or exact-path drift (transform leaked).
- H2 KL vs residue [VM t1, s685 shape: alice pos
  16..47, full-vocab, `--vnni auto`, f32]: mean
  KL(candidate||residue) <= 1e-6 nats, max <= 1e-5,
  max |logprob diff| <= 1e-4, top1 agreement
  >= 31/32 with any flip at a shipped top1-top2 gap
  < 1e-4 (near-tie numerics). Why: FMA is strictly
  more accurate arithmetic; attn rel_l2 ~3e-7
  propagates to logit diffs ~1e-6, KL quadratic in
  diff. Falsified by mean KL > 1e-5 (an order over
  gate) — that would mean transform touched more
  than attn rounding. KL gate is load-independent.
- H3 paired speed [GH Actions t1, harness manifest,
  interleaved rotated rounds, pp128/gen128 primary,
  pp512/gen32 secondary]: candidate/shipped median
  pp128 1.004-1.011 and tg128 1.004-1.010 (FMA
  +0.4-0.6% both + denom-fuse +0.1-0.5% pp only,
  decode denom term zero by construction).
  **Bundle gate (s714, pre-registered): pp128 AND
  tg128 paired medians >= 1.005, else KILL** (park
  transform as priced-null evidence, no stack
  garnish). A/A: shipped-vs-shipped shape medians
  within 0.995-1.005 or the run is inconclusive
  (rerun once, more rounds; second inconclusive =
  kill, garnish below noise floor is not garnish).
  Runner CPU must report fma+avx2 or the FMA arm is
  meaningless (libcall check: candidate binary
  disassembly contains vfmadd, no fmaf libcall in
  attn path).
- H4 no regression surface: candidate build clean
  with pinned compiler 01736db1, same simplify-note
  count class as shipped; f16 path builds + Paris;
  transform anchor counts exact (denom sites 6,
  FMA sites counted in transform output) and
  transform is idempotent-refusing (second run
  asserts). Why: garnish that breaks a fallback
  path costs more than 0.5%.

Promotion packet if H1-H4 pass: stack garnish only —
transform applied on top of the slot2 stack by its
integrator, re-gated there (identity drift declared
+ KL + paired on the combined engine, never
multiplied from parts). This row does not flip the
shipped pointer; Jon decides promotion.
