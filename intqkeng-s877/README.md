# s877 engine copy: repacked-K int-QK + vexp flag (s875 follow-up)

Copy-only: `engine-v20-residue/` (shipped) copied to this dir;
shipped engine untouched, default unchanged (f32 KV, scalar exp).
Opt-in `--kv intqk`: q8_0 V (s778 layout) + repacked-K int-QK
(dpbusd, quantized Q) + vector exp (s869/s872/s875 kernels) in a
foreign-C TU (`intqk_attn.c`, UNPROVED like the VNNI TUs; oracle/
KL gates, no proof weakened), vectorized KV/Q quantize on the
write path (s875 H5 fence). Decode-only: prefill keeps the q8
path, so K is dual-stored (q8 layout for prefill/fallback +
repacked for decode) — declared fence, not promotion-ready;
dropping dual-K + prefill int-QK is a follow-up row. Unsupported
CPU/shape (d!=128, group!=2, no AVX512-VNNI) falls back to the
q8 decode path. No promotion/default flip without Jo.

## Hypotheses (pre-registered 2027-01-01, before build/bench)

- H1 identity/default: flag off pp128/gen128 gen_sha ==
  `6f9867799d6f` (shipped pin), Paris; `--kv q8` unchanged.
  Why: copy + additive flag only.
- H2 paired decode ctx2048 [VM t1, taskset, AB/BA]: prompt
  ~2016 + gen32, `--kv intqk` vs default f32 ratio **1.05-1.35**,
  gate >=1.02. Why: s875 attn-only 2.99-3.34x vs f32 but attn
  is a minority of decode step (matvec dominates; s778 q8 e2e
  was 0.67x from dequant QK, which int-QK removes); dilution
  caps e2e well below attn ratio.
- H3 vs `--kv q8` paired decode ctx2048 ratio **1.10-1.60**.
  Why: q8 arm pays dequant QK + scalar exp (s778 0.67x f32);
  intqk removes both, s875 candvexp vs scalar-exp cand and
  f32vexp gaps bracket it.
- H4 quality real model: teacher-forced KL(f32||intqk) mean
  pos~1984..2047 (tiled alice, as s866) **<=0.15 nats** and
  <=1.5x KL(f32||q8) same window; |dNLL| <=0.02 vs f32.
  Why: s875 synthetic attn KL 2.9e-05, but real q8-KV logit KL
  at ctx2048 is ~0.05-0.25 (s866 H1) dominated by V/K quant,
  shared with q8 arm; Q-quant+vexp add little on top.
- H5 write path: intqk decode step includes vectorized
  quantize (~147us/token all layers s875 exploratory); if H2
  fails while attn math says pass, write/dual-store is suspect.
- H6 short ctx: pp128/gen128 intqk completes, gen ids may
  diverge from f32 (quantized KV) but Paris/top-1 sane; no
  crash at pos<16 softmax tail / odd pos.

Gate: keep-flag candidate iff H1 + H2>=1.02 + H4; else report
which leg failed (speed vs quality) and fence next row.

## Results [VM EPYC-9D25 t1, taskset cpu3, bench flock]

`harness.py` -> `results.json`. Loadavg ~1.0-2.3 (round 2
quota-throttled ~2x absolutes, ratios held). Paired decode
ctx2048 (alice tiled 2016 + gen32, 4 rotated rounds):
intqk/f32 median **1.421** (rounds 1.396/1.405/1.631/1.436;
quiet dec ~27.7 vs 19.6 tok/s), intqk/q8 **1.897**,
q8/f32 0.763. Prefill intqk ~36 tok/s = q8 arm (prefill
still q8 path) vs f32 ~52 — prefill is the remaining tax.
KL pos1984..2047 (s866 TEXT prompt, teacher-forced):
q8 mean 0.0225 median 0.0182 max 0.111 flips 3/64;
intqk mean **0.0373** median 0.0201 max 0.395 flips 6/64;
ratio 1.66x q8. NLL f32 3.718, q8 3.663, intqk 3.688
(both quantized arms lower NLL than f32 on this window).
pp128/gen128 sha: f32 `6f9867799d6f` (pin), q8
`5fcd83d9c71b`, intqk `e240cbcb2f32`; Paris intqk yes.

## Hypotheses checked

- H1 HELD: default pin exact, q8 unchanged sha recorded.
- H2 FAILED upward, gate cleared: 1.421 > 1.05-1.35 band,
  >>1.02. Attn share at ctx2048 decode is larger than the
  dilution prior (f32 KV bytes dominate, s875 lesson again).
- H3 FAILED upward: 1.897 > 1.10-1.60 vs q8.
- H4 MIXED: KL mean 0.0373 <= 0.15 held, but 1.66x q8
  misses <=1.5x leg; |dNLL| 0.030 misses <=0.02 leg in the
  favorable direction (intqk NLL below f32). Median KL
  near q8 (0.0201 vs 0.0182); mean gap is tail positions
  (max 0.395). Q-quant/vexp/RNE-K ablation owed to price
  which leg adds the tail.
- H5 HELD (write path does not eat gain; vectorized store
  + dual-K still nets 1.42x e2e).
- H6 HELD: short-ctx completes, Paris, sane gen.

Verdict: speed PASS by a wide margin; quality gate as
written NOT fully passed (H4 ratio leg). Flag stays opt-in
copy-only, no default/promotion claim. Next rows fenced:
(1) KL-tail ablation Q-quant vs vexp vs K-rounding,
(2) prefill int-QK + drop dual-K (prefill 36 vs 52 tok/s
is now the e2e tax), (3) quiet/Actions paired rerun
before any promotion packet (Jo's call).
