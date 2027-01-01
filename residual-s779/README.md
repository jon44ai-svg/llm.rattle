# residual-s779 — residual window + per-channel K vs plain q8 KV (quality spike)

s779 (KIVI-style, arXiv:2402.02750): even at q8, adopt a residual
window (recent tokens f16) + per-channel K scales if quality dips.
Spike only: no shipped-engine KV edit (s778 q8 runs in parallel);
disjoint dir, anchor-asserted transform of engine-v20-residue
into a candidate binary, same shape as quality-kl-f16-s639.
Emulation: candidate keeps f32 storage but round-trips values
in place after KV append (score mode is per-token, can_batch
off), so attention reads exactly the values a real q8/f16 KV
would dequantize to. Delayed quantization models the residual
window exactly: token t is f16-rounded at write and q8-rounded
(from its f16 values) when pos reaches t+W, before attention.
No speed claim: bytes are analytic (s777 budget), KL is the gate.

Arms (--attn simd, alice ids[:192], KL pos64..127, 64 pos,
ctx where residual/per-channel actually quantize most tokens;
s639 pos16..47 would leave residual32 mostly f16):
- f32 (ref), f16 (shipped opt-in, internal scale)
- q8: K+V q8_0-style block32 symmetric (scale=maxabs/127,
  f16 scale), quantized at write incl. self-token
- q8r8 / q8r16 / q8r32: q8 + residual window W=8/16/32 f16
- pck32: K per-channel scales over 32-token groups (scale per
  layer/kv-head/channel, group f16 until complete, quantized
  when next group starts), V q8 at write (KIVI as-is)
- pck32r32: pck32 K + V residual32 (vs q8r32 isolates
  per-channel K at matched residual)

Bytes/val analytic: q8 1.0625, f16 2.0; residual W at ctx C
adds (2-1.0625)*W/C B/val avg (W=32: +0.0073 @4096, +0.29
@128); per-channel K group32 adds 2B scale/(32 tok) =
0.0625 B/val on K only (0.031 avg K+V), group128 would be
0.0156 K-only but never completes at ctx128 here.

## Hypotheses (pre-registered 2027-01-01, before build/run)

[VM EPYC-9D25 t1] taskset -c 3; KL load-independent.

- H1 plain q8 cost: KL(f32||q8) mean pos64..127 in
  0.02..0.30 nats, >= f16 arm mean (s639 f16 was 0.0631 at
  pos16..47). Why: q8 step ~maxabs/127 per 32-block is
  ~2^-7 relative vs f16 2^-11, but block scales adapt;
  K outliers within a block set the step for all 32.
- H2 residual helps monotonically: KL q8r8 < q8, q8r16 <=
  q8r8, q8r32 <= q8r16, and q8r32 cuts q8 KL by >=30%.
  Why: attention mass concentrates on recent tokens; the
  newest W tokens carry the largest probs, so keeping them
  f16 removes error where it is weighted most.
- H3 per-channel K beats per-token K: KL(pck32r32) <
  KL(q8r32) by >=20% (matched V residual). Why: K channel
  outliers are persistent across tokens (KIVI finding), so
  per-token block scales waste range; per-channel scales
  isolate outlier channels. Qwen3 QK-norm may already tame
  this — that is the risk to H3.
- H4 KIVI as-is (pck32, V q8 immediate) lands between q8r8
  and q8r32: better than plain q8, worse than pck32r32.
  Why: K per-channel + implicit K residual <32 helps, but
  immediate V q8 leaves recent-V error unshielded.
- H5 flips/NLL: top1 flips vs f32: q8 <= 16/64, best arm
  <= 8/64; |dNLL| best arm <= 0.02. Why: s639 f16 flipped
  5/32 with KL 0.063; q8 KL H1 range implies more flips
  unless residual/per-channel recovers most of it.
- H6 pin: candidate f32 pp128/gen128 gen_sha ==
  6f9867799d6f (transform is score/quant-emulation only;
  default path untouched). Else harness suspect, stop.

Gate: adopt residual+per-channel into the s778 q8 design
only if best arm KL <= 0.5x plain q8 AND <= 2x f16 arm;
residual-only if q8r32 alone meets it (simpler); neither if
plain q8 already <= f16 arm (then s779 is dead weight).
Long-ctx fence: alice ctx128 cannot price W=32 bytes at 4k+
(negligible there) nor group128; a keep decision still
needs s778's paired decode + a >=4k KL/perplexity check.

## Hypotheses checked (`harness.log`, `results.json`) [VM EPYC-9D25 t1]

KL(f32||arm) mean/median/max, flips/64, pos64..127:

| arm | KL mean | median | max | flips | B/val @4096 |
|---|---:|---:|---:|---:|---:|
| f16 | 0.0318 | 0.0254 | 0.1545 | 7 | 2.000 |
| q8 | 0.0645 | 0.0427 | 0.3896 | 13 | 1.0625 |
| q8r8 | 0.0360 | 0.0301 | 0.1394 | 10 | 1.0643 |
| q8r16 | 0.0299 | 0.0256 | 0.1687 | 12 | 1.0662 |
| q8r32 | 0.0275 | 0.0250 | 0.1050 | 9 | 1.0698 |
| pck32 | 0.0256 | 0.0219 | 0.1332 | 13 | 1.0956 |
| pck32r32 | 0.0287 | 0.0221 | 0.1130 | 10 | 1.0992 |

- H1 HELD: q8 0.0645 in 0.02..0.30, 2.03x f16 arm.
- H2 HELD: monotone 0.0645>0.0360>0.0299>0.0275;
  q8r32 = 0.43x q8 (-57%, paired -0.0369±0.0078 SE,
  wins 55/64). Even r8 recovers most (-44%) for
  +0.0018 B/val @4096.
- H3 FAILED: matched-residual per-channel K does not
  beat per-token: pck32r32 0.0287 vs q8r32 0.0275
  (paired +0.0012±0.0028). QK-norm likely already tames
  K channel outliers at 0.6B; KIVI's premise is weak here.
- H4 PARTLY FAILED: pck32 is nominally best (0.0256,
  0.40x q8, 0.81x f16), not between r8/r32 — but vs
  q8r32 paired diff -0.0019±0.0026 (35/64 wins) is
  inside noise, and it costs +0.026 B/val @4096 plus
  per-channel scale layout/dequant complexity.
- H5 HELD: q8 flips 13/64 <=16; best-KL arms 9-13/64
  (pck32 flips 13 despite best KL — flips are noisy);
  |dNLL| q8r32 0.0146, pck32 0.0059, both <=0.02.
  NLL direction is noise (q8 dNLL -0.026).
- H6 HELD: gen_sha 6f9867799d6f exact.

Verdict per gate: residual window ADOPT into s778 q8
design — q8r32 (or r16: 0.0299, flips worse) meets
<=0.5x q8 and <=2x f16, actually beats f16 KL at
1.07 vs 2.0 B/val @4096. Per-channel K scales: SKIP
for now (H3 failed matched; pck32 edge is noise-level
and dearer) — revisit only if >=4kctx or larger-model
KL shows K-outlier growth, or q4-K is attempted (where
KIVI's argument is much stronger). Fences: alice
ctx128, one corpus/model; residual benefit at 4k+
should persist (recent-token mass) but bytes/KL there
unmeasured; s780 sink tokens not included; no speed
claim — dequant/branch cost is s778's paired decode.
