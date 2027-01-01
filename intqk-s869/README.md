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

## Results [VM EPYC-9D25 t1, taskset core0, sibling-contended]

`run.sh` (gcc 13.3 -O3 AVX512+VNNI), two runs, `results.txt` /
`results2.txt`. Paired AB/BA medians, 21 rounds (A/A 11);
per-round loadavg 2.0-3.6, min/max ratios wild under
contention, medians replicate across runs and compose
(1.23 x 1.41 ~= 1.74). Synthetic N(0,1) Q/K/V (QK-normed
head approx); softmax glibc expf, V dequant identical arms.

Exactness: 3,670,016 int dots vs int64 reference, 0
mismatches. Score err vs dequant arm RMS 0.00536, max
0.0277; softmax KL(p_dequant||p_int) mean 1.43e-05, max
2.55e-05 over 448 heads (int and repack identical).

QK-only ctx2048: dequant 7.35-7.85 ms/pass, int 5.97-6.08
(ratio 1.23 both runs), repack 4.28-4.55 (int/repack
1.38-1.42; repack/dequant ~1.71-1.74). A/A median
0.99-1.04. First int version (hsum per block) was 0.79-0.81x
— slower than dequant; scaled-lane vector accumulation
(ggml-style, one reduce/head) is what makes int win.

Full attention (QK+softmax+V-dequant): dequant 21.1-21.8 ms,
int ratio 1.068-1.096, repack ratio 1.172-1.207. Softmax+V
is ~13 of the 21 ms: after int QK, V dequant + scalar exp
dominate attention, not QK.

## Hypotheses checked

- H1 FAILED as stated for drop-in layout: int QK 1.23x, below
  1.5-2.5 (34 B stride + ymm dpbusd + per-block scale
  converts); repack 1.71-1.74x inside the range. Layout, not
  the integer dot, is the lever.
- H2 PARTIAL: full-attn int 1.07-1.10x (below 1.15-1.45
  range, above >=1.02 gate); repack 1.17-1.21x in range.
- H3 HELD with margin: exact dots; RMS/max/KL all ~2-40x
  inside bounds. Q quantization is a non-issue at d128.
- H4 HELD (top of range): repack/int QK 1.38-1.42x. A
  write-path repack (contiguous bytes + scale side array)
  is worth it if this lands.

Verdict: spike PASS vs s778 f32-dequant q8 (gate >=1.02 on
full attention, both layouts; repack preferred). NOT proof
q8+int beats f32 KV end-to-end: s778 decode q8/f32 was
0.666 (contended) and this spike saves only ~3.4 ms/token
of attention (repack) while V-dequant+softmax remain.
Next row if Jo wants it: engine opt-in int-QK with repacked
K (foreign-C TU precedent: vnni), paired decode vs f32 KV
ctx2048 gate >=1.02 + ppl/KL gate; pair with integer-V or
vector-exp work, else expect attention gain to dilute.
No engine edit, no promotion in this spike.
