# s875 repacked-K int-QK (+vexp) vs f32 KV spike (s869/s872 follow-up)

Spike only: no shipped-engine edit, no default change. s869 proved
repacked-K integer QK beats q8-dequant (full-attn 1.17-1.21x) and
s872 proved vector exp on top (1.95x attn; integer V neutral,
rejected), but neither compared against the shipped f32 KV path
(s778 q8-dequant was 0.666 vs f32 decode). This spike prices the
combined opt-in candidate against f32 at the same decode shape:
ctx2048, d=128, nkv=8, group=2, 28 layers, synthetic N(0,1) Q/K/V.

Arms (same underlying rows; only KV layout/QK/exp differ):
- f32: shipped-like f32 K/V, pair-head FMA QK, scalar expf
  softmax (engine.rt `.exp()`), f32 V FMA.
- f32vexp: f32 KV + s872 vector exp. The honest bar: vexp needs
  no layout change, so int-QK must beat this, not just f32.
- cand: s869 repacked-K int QK (quantized Q, dpbusd, scales side
  array) + scalar exp + s778 q8 V dequant.
- candvexp: cand + vector exp (the proposed opt-in).
Write path priced separately per token (all layers): f32 append
(memcpy K+V rows) vs candidate append (quantize K into repacked
layout + q8-store V) + per-token Q quantization.

Bounds: KL(p_f32 || p_candvexp) per head (K-quant + Q-quant +
vexp error combined; V-quant does not move probs), output
rel-RMS vs f32 arm. Int dots exactness already proven s869
(3.67M dots, 0 mismatch); same kernel verbatim.

## Hypotheses (pre-registered 2027-01-01, before bench)

- H1 candvexp vs f32 speed [VM t1, paired AB/BA, ctx2048]:
  ratio 1.4-2.2. Why: f32 reads 470 MB/pass K+V + ~12 ms scalar
  exp (s872); candvexp reads ~128 MB, exp ~free, but pays V
  dequant ops f32 does not.
- H2 candvexp vs f32vexp ratio 1.15-1.60, clearing >=1.02 gate.
  Why: 3.7x fewer KV bytes and dpbusd QK vs 16 zmm FMA/row-pair;
  capped by V-dequant (~half cand time, s869) and L3 residency
  of the f32 cache at ctx2048.
- H3 cand (scalar exp) vs f32 ratio 1.0-1.4: scalar exp is ~half
  of both, diluting the KV-layout win (s872 lesson).
- H4 KL(p_f32||p_candvexp) mean <=2e-4, max <=2e-3 per head;
  output rel-RMS <=2% vs f32. Why: s869 Q-quant KL mean 1.4e-5,
  K-quant same order, vexp ~2e-9 (s872); V-quant rel err ~0.4%
  RMS per elem, averaged over probs.
- H5 write path: cand append+Q-quant 2-5x f32 append per token
  but <50 us/token all layers (<1% of attn pass), so it does not
  eat the H2 gain at ctx2048.

Gate: pass iff H2 paired median >=1.02 and H4 holds -> recommend
engine opt-in copy row (repacked K + vexp behind flag, paired
decode vs f32 ctx2048 + ppl/KL gate, no default flip). Fail ->
ship vexp-on-f32 only; q8 KV stays capacity-only per s778.
