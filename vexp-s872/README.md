# s872 vector-exp + integer-V spike (s869 follow-up)

Spike only: no shipped-engine edit. Standalone C kernel bench at
the s869 decode shape: ctx2048, d=128, nkv=8, group=2, 28
layers, q8_0 K+V (32-elem blocks, f16 scale + 32 biased bytes).
s869 verdict: after integer QK, softmax scalar `expf` + V
f32-dequant dominate attention (~13 of 21 ms [VM EPYC-9D25 t1]);
its next-row recommendation was integer-V / vector-exp. This
spike tests both, separately and combined, on top of s869's
winning QK arm (repacked-K integer dot, identical in all arms).

Arms (identical QK; only softmax-exp and/or V differ):
- base: scalar glibc `expf` + s778 V dequant (`kv8_load` FMA),
  i.e. s869's repack full-attention arm.
- vexp: AVX-512 vector exp (range-reduce k=round(x*log2e),
  r=x-k*ln2 hi/lo, deg-7 Taylor Horner, 2^k by exponent
  insert; x<=0 after max-subtract, clamped at -87) + V dequant.
- intv: scalar exp + integer V. V repacked transposed at write
  time ([chunk64][d128][64 ctx] biased bytes, chunk-major so
  reads are sequential); per (head, V-block b, ctx-chunk) the
  coefficients c_s = p_s*dv_{s,b} are quantized to i8
  (scale=amax/127 over the 64-chunk), then
  out[d] += scale_b,chunk * (dpbusd(Vt[d], pq) - 128*sum(pq)).
  Integer dots exact w.r.t. quantized operands; the only new
  error is pq quantization (V quantization error is common to
  all arms, gated in s778).
- both: vector exp + integer V.

Exactness/bounds: vector-exp error bounded by softmax
KL(p_base || p_vexp) per head (probs are what exp changes);
integer-V does not change probs, so it is bounded by output
error vs base (RMS relative to base output RMS, and max abs).
Combined arm must satisfy both bounds.

## Hypotheses (pre-registered 2027-01-01, before bench)

- H1 vexp full-attention speed [VM EPYC-9D25 t1, paired AB/BA,
  ctx2048]: vexp/base ratio 1.10-1.35. Why: 917k scalar expf
  per pass at ~15-25 cyc is ~4-6 ms of base's ~17.7 ms;
  16-wide polynomial exp is <0.5 ms. Amdahl: QK+V-dequant
  unchanged.
- H2 intv full-attention speed [same label]: intv/base ratio
  1.15-1.45. Why: V dequant is ~6-8 ms (16.4k kv8_load +
  32.8k FMA zmm per kv-head-layer set); intv is 1.83M zmm
  dpbusd + convert/FMA per pass (~1-2 ms compute) but reads
  V bytes once per pair-head (2x V traffic, 117 MB/pass), so
  L3 bandwidth, not op count, caps it.
- H3 both/base ratio 1.35-1.90, clearing the >=1.02 gate with
  margin; both faster than either single arm. Why: exp and V
  sections are disjoint, gains compose sub-additively as the
  pass becomes K/V-byte bound (~175 MB/pass read).
- H4 bounds: KL(p_base||p_vexp) mean <= 1e-6, max <= 1e-5 per
  head (deg-7 Taylor on |r|<=ln2/2 has ~1e-8 rel err, far
  below s869's Q-quant KL 1.4e-05); intv output rel-RMS
  <= 1.5% vs base (per-64-chunk i8 pq: step~chunk-pmax/127,
  noise mostly cancels over 2048 terms; synthetic scores
  ~N(0,1) — sharper real attention would worsen this, a fence
  for any engine row); int dots exact vs int64 reference.

Gate: spike passes if H3 paired median >= 1.02 and H4 holds.
Pass = recommend an engine row (opt-in flag: repacked K +
transposed V + vector exp, paired decode vs f32 KV ctx2048,
ppl/KL gate — still NOT proof q8+int beats f32 KV end-to-end,
per s869); fail = record which section killed it. No
promotion/default change either way. Known fence if intv
lands: transposed V makes the KV write path a 128-line scatter
per token/kv-head (vs 136 B contiguous), unpriced here.
