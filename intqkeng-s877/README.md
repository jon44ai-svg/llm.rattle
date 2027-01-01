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
