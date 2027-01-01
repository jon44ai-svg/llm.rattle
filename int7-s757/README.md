# s757 int7 activations — spike (2027-01-01)

Row gate: hypotheses first; exact gen_sha/Paris; paired [VM t1] vs
shipped; keep only >=1.02 or record kill. Spike dir only, no engine
change, no promotion.

## Analysis (before run)

Shipped `engine-v20-residue/vnni_decode.c:matvec512_q8k` already feeds
`vpdpbusd` in its native order: **unsigned weights** (Q4_K nibble
0..15, Q6_K 0..63) x **signed int8 activations** (Q8_K qs in
[-127,127], ggml `quantize_row_q8_K`: iscale=-127/max). There is **no
activation sign correction to drop** — the Elasticsearch simdvec case
(signed x signed needing an unsigned operand) does not occur here.

The only corrections present are weight-affine, driven by activation
block sums (bsums), and int7 activations do not remove either:
- Q4_K: `M += mn * bsum4[j]` (the `-dmin*mn` weight-min term).
- Q6_K: `acc - 32*bsum6[j]` (the -32 weight centering).

Variants:
- A shipped int8 (iscale -127/max), full corrections.
- B int7 signed (iscale -63/max, qs in [-63,63]), same kernel/ops,
  corrections kept with int7 bsums. Algebraically exact for its own
  quantized acts; not bit-identical to A.
- C int7 + drop corrections (wrong math) — speed ceiling for what
  dropping bsums terms could ever buy; not a candidate.

Exactness: B changes every qs byte (step ~2x), so gen_sha/Paris
bit-exactness fails by construction, before any run.
Quality: quant step doubles (127->63 levels/side) => quant-noise
variance ~4x, RMS ~2x vs int8 (shipped matvec rel RMS ~0.35% vs
scalar dequant, engine.rt perf-intdot note; expect ~0.7%).
Overflow headroom: acc/S bounds halve, but shipped bounds already fit
i32 with >10x margin (Q4 S <= 8*63*32*15*127 ~ 30.7M), so no wider
accumulation or fewer mullo is unlocked.

## Hypotheses

- H1 speed B/A [VM t1]: 1.00 +/- 0.01 paired (identical instruction
  mix; only qs values/clamp differ) — below 1.02 keep gate.
- H2 speed C/A [VM t1]: <=1.03 (drops 1 mullo+1 add per Q4 subblock,
  1 sub per Q6 subblock, vs 8/4 dpbusd + weight streaming per
  subblock; decode is bandwidth-bound) — even the wrong-math ceiling
  is at/below gate.
- H3 quality: int7/int8 activation-quant rel-RMS ratio 1.9-2.1 on
  Gaussian and heavy-tailed synthetic acts; dot rel-RMS ratio similar.
- H4 exactness: B output != A output on essentially every row
  (max rel diff >> 0); C additionally biased (correction magnitude
  comparable to signal). Kill B/C under row gate regardless of H1/H2.

## Method

`spike.c` replicates matvec512_q8k op mix/layout (lane=row16,
register-broadcast acts) for Q4 (rows 4096, cols 1024) and Q6
(rows 8192, cols 1024), variants A/B/C, interleaved paired timing
[VM t1], scalar-reference check per variant's own math, synthetic
quality (Gaussian / Laplace / outlier-mix acts, 256-blocks).
