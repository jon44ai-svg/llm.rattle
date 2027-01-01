# s856 small-T (1..32) crossover: kill the 32-pad

Shipped: prefill chunk pads n=1..32 to t_count=32
(`((n+31)/32)*32`, engine.rt chunk loop), so every matmat runs
2x lane16 over zero pad lanes. Candidate (spike/flag): exact
t_count=n routed to the shipped VNNI TU dispatch
(`vnni_prefill_matmat_bs`, rungs 16/8/4/2/1 + pad {3,5,6,7}),
quantize/transpose already generic in t_count; portable
fallbacks still assert t_count%32==0, so flag must require
vnni_pre_ok on every chunk weight (and min_t lowered for n<4).
No Quill/KV/qwen4/proved surfaces touched. $0, [VM t1].

## Hypotheses (written before any run, rule 12)

Metric: paired interleaved ABBA wall time, one Qwen3-0.6B layer
matmat set (Q4: 2048x1024, 1024x1024 x2, 1024x2048,
3072x1024 x2, 1024x3072) via shipped TU, shipped T=32 vs
candidate T=n, [VM t1]; exact = candidate cols bitwise equal
to shipped cols 0..n (zero pad acts). Gate: ratio >=1.02 at
some T in 1..32 else kill.

- H1: ratio >>1.02 for n<=16 (predict 1.8-6x at n=4..8,
  >8x at n=1): shipped streams weights twice at B=16 for
  <=16 real tokens; exact streams once at B<=16 (pad rung
  worst case B=8 for n=5..7). Weight bytes dominate.
- H2: n=17..31 ratio 1.02-1.6, worst at n=31 (16+8+4+2+1 =
  5 weight passes vs shipped 2 passes B=16; predict ~1.0-1.15,
  may fail gate) and n=17 (16+1, predict ~1.5). Crossover
  (ratio<1.02) if any is at n=29..31, not small n.
- H3: n=32 ratio =1.00+-0.02 (identical dispatch, A/A check).
- H4: exactness holds bitwise all n (same lane kernels,
  integer S/M, same epilogue association; pad lanes zero).
