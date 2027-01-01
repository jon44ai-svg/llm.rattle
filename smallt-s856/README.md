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

## Hypotheses checked ([VM t1] EPYC-9D25, contended, results.txt)

Paired ABBA, 9 pairs x 30 reps, median ratio shipped/candidate.
Note: shipped pad act rows nonzero in bench (per-token
independence => cols 0..n unaffected, same kernels/timing);
engine zeroes them. n=32 exact/ratio rerun after bench
out-buffer bug fix: results-n32.txt; weakest n=29 rerun
results-n29.txt.

- H1 held, stronger: n=1 25.2x, n=2 26.2x, n=4 6.92x,
  n=8 5.17x, n=16 2.26x. B=16 lane is compute-bound, so
  pad lanes cost ~full price, not just weight streaming.
- H2 held: n=17 1.59x, n=24 1.39x, n=29 1.08x (rerun 1.15x),
  n=31 1.15x. Every n=1..31 median >=1.075 > 1.02 gate;
  no crossover below gate; weakest 29-31 (16+8+4+1 etc).
- H3 held: n=32 ratio 0.993, exact.
- H4 held: bitwise exact all n=1..32.

Gate PASS (>=1.02 at some T; in fact all T<32). Shipped as
flag, default unchanged: `--smallt exact` (pad default).
Exact only when n<32 and every layer weight vnni_pre_ok;
else shipped pad. Portable fallbacks keep %32 assert.

Engine e2e [VM t1] Qwen3-0.6B Q4_K_M, gen8, ids identical
pad vs exact: n=1 prefill 309.5->32.8ms, n=3 312.0->45.6ms;
n=40 (auto chunk 64, no exact) ids identical, ~equal ms.
Promotion to default is Jo's call; tail-chunk exact
(prompt>chunk, tail<32) already covered by same n<32 branch.
