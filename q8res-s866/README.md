# q8res-s866 — q8_0 KV + residual-32 f16 window at ctx2048 (design/spike)

s866, branch jewel/night-s866-q8res, base origin/main 8c2a800.
Spike/copy only: no shipped-engine KV edit (s778/PR #524 owns
real q8 storage; this dir must not conflict with it), $0, no
promotion/default change. Priors: s779 (ctx128 KL: q8 0.0645,
q8r32 0.0275 = 0.43x q8, beats f16 0.0318; per-channel K
skipped, H3 failed) and s778 (real q8_0 K+V: quality-clean,
ctx2048 paired decode 0.67x f32 — speed gate missed, dequant
compute outweighs byte cut; capacity mode only). s780: q8 KL
grows with ctx (0.066 @pos16..47 -> 0.134 @pos256..287);
sink-4 exemption rejected. Open question s866 prices: does
residual-32 still rescue q8 quality at ctx2048, where 2016
of 2048 attended tokens are q8 and only the newest 32 f16?

## Design (what a real implementation would be; not built here)

- Storage: q8_0 blocks (34 B/32 vals, 1.0625 B/val) for
  positions < cur-32; f16 ring (2 B/val) holding newest 32
  positions per layer/kv-head, K and V. On eviction from the
  ring, quantize from the f16 values into the q8 block store
  (exactly the s779/s866 emulation semantics).
- Bytes/val avg @ctx2048: 1.0625 + 0.9375*32/2048 = 1.0771
  (vs q8 1.0625, f16 2.0, f32 4.0); KV footprint @2048 =
  1.0771/4 = 26.9% of f32, 53.9% of f16. Residual surcharge
  over plain q8 is +1.4% bytes @2048 (+0.7% @4096).
- Attention: two segments — q8 segment [0, cur-32) with s778
  dequant loads, f16 segment [cur-32, cur) with shipped f16
  loads, one online-softmax merge. Prefill: quantize prompt
  positions < n-32 directly, last 32 into ring.
- Speed expectation inherited, not re-litigated: s778 real q8
  decode 0.67x f32 @ctx2048; residual changes only 32/2048 =
  1.6% of attended tokens' read format plus a segment split,
  so it cannot plausibly lift 0.67x to the >=1.02 keep gate.
  Any speed case needs integer QK dot (s778 verdict), with or
  without residual. This spike therefore gates on quality +
  capacity only; paired decode below prices only the
  delayed-quantization write hook, declared as such.

## Method (emulation, declared)

Anchor-asserted transform of engine-v20-residue (copy of
s779 transform, dump window moved): candidate keeps f32
storage, round-trips KV in place after append (score mode
per-token), so attention reads exactly dequantized values.
Arms: f32 ref, f16 (shipped opt-in), q8, q8r16, q8r32.
Corpus: alice ids (archive/quality-kl/ggml_ids.txt, 319 ids)
tiled to 2049, teacher-forced --score, full-vocab
KL(f32||arm) pos1984..2047 (64 pos, ctx~2048), flips, NLL.
Caveat: tiled alice is periodic text; absolute KL may differ
on natural long ctx, arm ratios are the signal. Paired
decode ctx2048: prompt alice tiled 2016 + gen32, AB/BA
3 rounds, f32 vs q8r32-emulation (hook cost only; reads are
f32 bytes, prefill KV unquantized — NOT a real-storage
speed claim). [VM EPYC-9D25 t1] taskset -c 3.

## Hypotheses (pre-registered 2027-01-01, before build/run)

- H1 q8 KL @ctx2048: mean pos1984..2047 in 0.05..0.25 nats,
  >= f16 arm. Why: s780 growth 0.066->0.134 by pos256;
  error accumulates over more attended q8 tokens but
  attention dilution caps growth.
- H2 residual rescue persists: KL(q8r32) <= 0.60x KL(q8)
  paired mean and <= 1.5x KL(f16). Why: s779 ratio 0.43x at
  ctx128; recent-token attention mass persists at 2048, but
  2016 older q8 tokens dilute the rescue vs ctx128.
- H3 r32 vs r16: KL(q8r32) <= KL(q8r16), by >=5% or
  inconclusive-noise. Why: s779 r32/r16 = 0.92; bytes delta
  @2048 is 0.7% either way, so r32 only needs non-inferior.
- H4 flips/NLL: q8r32 flips <= q8 flips and <= 16/64;
  |dNLL| q8r32 vs f32 <= 0.02.
- H5 paired hook cost [VM EPYC-9D25 t1]: q8r32-emulation /
  f32 decode ratio ctx2048 median 0.97..1.03. Why: hook
  quantizes 2 tokens/layer/head/step vs attention over
  2048; if this fails, write-side cost is a real design tax.
- H6 pin: candidate f32 pp128/gen128 gen_sha ==
  6f9867799d6f, else harness suspect, stop.

Gate: recommend q8+r32 as the quality/capacity design (for
s778's opt-in mode, if Jo keeps it) iff H2 holds; kill
residual if KL ratio > 0.80 (complexity not paying); between
= report, Jo/s778 decides. No speed claim either way (s778
0.67x stands; residual cannot rescue it, see Design).

## Method correction (after run 1, hypotheses unchanged)

Run 1 used alice ids tiled to 2049 as pre-registered. It is
INVALID for KL: the model memorizes the 319-token period
(f32 NLL pos1984..2047 = 0.00012, all-arm KL ~1e-5, flips
0/64; `harness-run1-tiled.log`, `results-run1-tiled.json`).
Ratios there (q8r32/q8 0.367) are noise on a degenerate
distribution and are not used. Paired decode from run 1
(timing only, corpus-independent) is kept. KL rerun:
corpus = first 8300 chars of docs/DEAD-ENDS.md (in-repo
prose, ~2100 tokens at measured 3.9 chars/tok), --raw
--prompt --score; hook verified active in prompt-score mode
(769-token probe: f32/q8/q8r32 mean_nll 4.3314/4.3391/
4.3298 differ). Same arms, window, hypotheses, gate.

## Hypotheses checked (`harness.log`, `results.json`) [VM EPYC-9D25 t1]

KL(f32||arm) pos1984..2047, DEAD-ENDS prose (2496 tok),
paired decode from run 1 (loadavg 2.4-2.7, contended):

| arm | KL mean | median | max | flips | NLL |
|---|---:|---:|---:|---:|---:|
| f16 | 0.0139 | 0.0080 | 0.1347 | 5/64 | 3.6666 |
| q8 | 0.0257 | 0.0183 | 0.1953 | 3/64 | 3.6982 |
| q8r16 | 0.0212 | 0.0118 | 0.2575 | 3/64 | 3.6790 |
| q8r32 | 0.0116 | 0.0083 | 0.0894 | 3/64 | 3.6733 |

f32 NLL 3.7179. Paired KL: q8r32-q8 -0.0140+-0.0038SE
(wins 54/64, ratio 0.454); q8r32-f16 -0.0023+-0.0015
(35/64, ratio 0.838); q8r32-q8r16 -0.0095+-0.0037
(46/64, ratio 0.550). Paired decode ctx2048 AB/BA
q8r32-emulation/f32 median 0.950 (rounds 0.980/0.882/
0.950, f32 ~9.1-9.4 tok/s contended) — hook cost only.

- H1 FAILED (favourably): q8 KL 0.0257 below 0.05..0.25
  range; >= f16 held (1.85x). No KL growth vs s779 ctx128
  (0.0645) on this corpus — corpus/window variance (top4
  share 0.30) dominates any ctx trend; do not claim q8
  improves with ctx.
- H2 HELD: q8r32/q8 = 0.454 <= 0.60, q8r32/f16 = 0.838
  <= 1.5. Residual rescue persists at ctx2048 and beats
  f16 KL at 1.077 vs 2.0 B/val.
- H3 HELD strongly: r32/r16 = 0.550 (r16 max KL worse
  than plain q8: one outlier pos2010). r32 over r16.
- H4 PARTLY FAILED: flips 3/64 <= q8 and <= 16 held;
  |dNLL| = 0.045 > 0.02, direction favourable (noise,
  window NLL variance huge: pos2045 nll 11.3).
- H5 FAILED/inconclusive: paired median 0.950 below
  0.97..1.03 under sibling contention (loadavg ~2.5 on
  4 cores); hook cost <= ~5% cannot be separated from
  contention here. Not a real-storage speed number.
- H6 HELD: gen_sha 6f9867799d6f exact.

Verdict per gate: ADOPT q8+residual-32 as the quality/
capacity design for s778's opt-in q8 mode if Jo keeps it
(H2 held; +1.4% bytes over plain q8 @2048, KL 0.45x q8,
0.84x f16, footprint 26.9% of f32 / 53.9% of f16).
Per-channel K stays skipped (s779 H3). Speed: unchanged
kill — s778 real q8 0.67x f32 @ctx2048, residual touches
1.6% of attended tokens, cannot reach >=1.02; integer QK
dot is the only speed path. Fences: one corpus/model,
64-pos window, emulation not real storage, paired timing
contended; implementation (ring + split attention) is a
follow-up row on top of s778/PR #524, not this spike.
