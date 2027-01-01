# s869 integer QK dot spike vs f32-dequant q8 KV (s778 follow-up)

Spike only: no shipped-engine edit. Standalone C kernel bench at
the exact decode shape s778 lost on: ctx2048, d=128, nkv=8,
group=2 (pair heads share K), 28 layers, q8_0 K+V (32-elem
blocks, f16 scale + 32 biased bytes = 34 B, s778 layout).
s778 paired ctx2048 q8/f32-KV median 0.666: f32-domain dequant
(~6 vector ops/16 elems) outweighed the 3.76x KV byte cut; its
verdict named integer QK dot (quantized query, maddubs-class)
as the rescue row. This spike tests that rescue in isolation.

Arms (identical buffers, softmax, and V path; only QK differs):
- dequant: faithful s778 `kv8_load` (widen, magic subtract,
  scale) + f32 FMA against both pair queries.
- int: Q quantized per 32-block to i8 (scale amax/127, sum
  precomputed); per K block `vpdpbusd` (u8 biased K x i8 Q,
  AVX-VNNI ymm) with -128*sum(Q_block) bias correction, then
  score = sum_b dq_b*dk_b*dot_b. K never dequantizes.
- int-repacked (secondary): same, K bytes contiguous 128 B/row
  with scales in a side array (write-path repack), zmm dpbusd.

Exactness: integer dots are exact w.r.t. quantized operands
(i32 headroom: |dot_b| <= 32*127*127 = 516128 << 2^31, no
saturation in dpbusd i32 accumulate) — verified vs int64
reference. The only new error vs the dequant arm is Q
quantization; bounded empirically by score error and softmax
KL(p_dequant || p_int) per head. K/V quantization error is
common to both arms (already gated in s778: delta-NLL -0.104).

## Hypotheses (pre-registered 2027-01-01, before bench)

- H1 QK-only speed [VM EPYC-9D25 t1, paired AB/BA, ctx2048]:
  int/dequant ratio 1.5-2.5. Why: per K row pair-head dequant
  is 8 kv8_load (~6 ops/16) + 16 FMA; int is 8 ymm dpbusd +
  8 horizontal reduces + 4 scale loads. Reduce overhead and
  the 34 B stride cap it below the naive op-count ratio.
- H2 full decode-attention speed (QK+softmax+V-dequant, V and
  softmax identical) [VM EPYC-9D25 t1, paired AB/BA, ctx2048]:
  int/dequant ratio 1.15-1.45, clearing the >=1.02 gate. Why:
  QK is roughly half the attention bytes/ops; Amdahl on the
  unchanged V-dequant half bounds the gain even if H1 is 2x.
  Note this gate is vs s778 q8-dequant, NOT vs f32 KV: s778
  was 0.666 vs f32-KV decode, so even H2's top end does not
  by itself prove q8+int beats f32 KV end-to-end.
- H3 exactness: int dots bit-exact vs int64 reference on every
  row/head; score |err| vs dequant arm RMS <= 0.01, max
  <= 0.05 (scores ~N(0,1) after 1/sqrt(128) scale); softmax
  KL mean <= 1e-4, max <= 1e-3 per head. Why: Q rel. quant
  error ~0.2-0.4% like s778's K/V, dot of 128 mostly cancels.
- H4 repacked >= interleaved int QK-only by 1.1-1.4x (zmm
  dpbusd, no 34 B stride, scales vector-loadable), i.e. layout
  is worth a write-path change if this lands.

Gate: spike passes if H2 paired median >= 1.02 and H3 holds.
Pass = recommend an engine row (opt-in flag, paired decode vs
f32 KV at ctx2048, KL/ppl gate); fail = q8 KV stays capacity-
only per s778. No promotion/default change either way.
