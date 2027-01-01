# s874 vector-exp engine flag (s872 follow-up)

Adopt s872's vector exp in shipped `engine-v20-residue`
behind `--vexp` (default OFF; no promotion/default flip).
Scope: every SIMD-attention softmax loop (decode+prefill,
f32/f16/q8 KV, pair+single head) routes through one
`softmax_probs` helper; flag off = exact scalar loop, same
order (bit-identical); flag on = 16-lane deg-7 Taylor exp
(s872 polynomial, clamp x>=-80, range-reduce k=round(x*log2e)
via 1.5*2^23 magic round — no int<->float Simd cast, which
scalarizes in core; 2^k by exponent-bit insert; mul/add
Horner, no FMA) + vector denom reduce + scalar tail.
Fences: `--attn exact`/scalar fallback and `--attn online`
keep scalar exp; silu/sampler/score exp untouched. Not
bit-identical when on (exp approx + denom order); bounded
by KL below. UNPROVED like the rest of the attn path.

## Hypotheses (pre-registered 2027-01-01, before build/bench)

- H1 identity flag-off [VM EPYC-9D25 t1]: check.py ALL PASS,
  gen_sha `6f9867799d6f` all --vnni modes, Paris; flag-on
  gen ids may differ in low bits but Paris/top1 sane.
  Why: off-path is the shipped loop verbatim.
- H2 KL bound [VM t1, --score dump, alice pos16..47]:
  KL(p_off || p_vexp) mean <= 1e-6, max <= 1e-5 nats,
  top1 32/32. Why: s872 softmax KL mean 2e-9/max 2.3e-6
  at ctx2048 synthetic; deg-7 rel err ~7e-8, logit
  perturbation through 28 layers stays ~1e-6-ish.
- H3 paired decode ctx2048 [VM t1, AB/BA, prompt2048
  gen32, same binary --vexp off/on]: ratio 1.10-1.35.
  Why: 917k scalar expf/token ~12 ms (s872) of a decode
  step also reading ~469 MB f32 KV + 379 MB weights.
- H4 paired decode ctx512 [same]: ratio 1.03-1.15,
  clearing gate >=1.02. Why: exp ~3 ms/token vs weights
  ~19 ms + KV ~117 MB; Amdahl caps it well below ctx2048.
- H5 prefill not regressed flag-on (pp ratio >=0.99
  paired, same runs): prefill softmax is O(ctx^2/2) exps
  total, vectorized too; chunk overhead unchanged.

Gate: keep flag if H1+H2 hold and H3/H4 paired medians
>=1.02; else record kill/park. No default flip either way
(Jo promotion call). Bench serialized via flock, taskset
core3, loadavg recorded; absolutes unquotable if contended.

## Results [VM EPYC-9D25 t1, taskset core3, flock]

Identity: check.py ALL PASS flag-off (gen_sha
`6f9867799d6f` all --vnni modes, f16 `4a9dee8c4031`,
Paris; check.txt). Flag-on Paris ids identical; bench gen
sha identical off/on both ctx (`d58d6e2e9553`, n=18 EOS).
KL (kl.py, alice pos16..47): KL(off||vexp) mean 1.245e-02
max 6.008e-02, reverse 1.236e-02/6.093e-02, top1 30/32.
Perturbation baseline KL(off-simd||off-w) mean 2.506e-02
max 1.323e-01, top1 28/32. Paired bench (bench.py,
results.txt; loadavg 1.2-2.1 rising to 9.4 in last round,
absolutes unquotable): ctx512 dec median 1.0159
[0.527..1.043, first two vexp dec throttled 14/19 vs
27/29 tok/s], pp 1.0315; ctx2048 dec median 1.0782
[1.017..1.357], pp 1.1190.

## Hypotheses checked

- H1 HELD: flag-off bit-identical gates all pass.
- H2 FAILED as stated: logit KL 1.2e-02, not <=1e-6.
  Cause isolated: probs/denom verified exact vs scalar
  reference in-engine (max rel <1e-5, debug build) and
  vexp16 math rel err ~1e-7 (f32 simulation), yet logits
  move — Q8K activation quantization discontinuity
  amplifies any ~1e-7 attn perturbation (rounding flips).
  Bounded in the meaningful sense: vexp KL is half the
  existing --attn w-vs-simd numeric-variant KL, top1
  30/32 vs 28/32. Softmax-level KL remains s872's ~2e-9.
  Future KL gates in this engine must baseline against a
  numeric-variant perturbation, not zero.
- H3 HELD direction, below range: ctx2048 dec 1.0782
  (predicted 1.10-1.35), clears >=1.02 gate. Decode step
  is faster than assumed (~18 tok/s; weights/KV bandwidth
  + VNNI), so exp share is smaller than s872 pricing.
- H4 FAILED: ctx512 dec 1.0159 < 1.02 gate (predicted
  1.03-1.15); even dropping two throttled rounds median
  of rest 1.0168. Exp is ~1.6% of ctx512 decode.
- H5 HELD: pp medians 1.0315 ctx512 / 1.1190 ctx2048.

Verdict: PARK as opt-in long-ctx flag, no default flip,
no promotion. Gate passes at ctx2048 (dec+pp), fails at
ctx512; a future default-on row should dispatch on ctx
(threshold between 512 and 2048, unmeasured) and re-gate
quiet. Flag stays default-off in shipped engine dir.
