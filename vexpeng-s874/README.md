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
