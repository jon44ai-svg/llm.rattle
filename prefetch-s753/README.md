# s753 prefetch distance sweep, shipped decode kernel shape

Refill H ref #10 (HF AVX512-VNNI ggml Q4_K vec_dot patch):
L2 prefetch-distance tuning. Prior local evidence is against:
s130 no distance wins, s485 touch micro 1.06-1.17 contended,
DEAD-ENDS #5 (HW prefetcher tracks sequential repacked
stream; reopen needs paired >1.02). This row retests on the
*current shipped shape* — `engine-v20-residue/vnni_decode.c`
`matvec512` lane=row zmm `vpdpbusd`, sequential `w` stream
(64B per gc step) — which postdates s130. Spike only: no
engine file touched, no promotion; keep-direction only if
gate clears, integration would be a separate Jo-gated row.

Slice: verbatim-logic copy of matvec512 (Q4 J=8/C=8, Q6
J=16/C=4, same epilogue association) + optional
`_mm_prefetch(w+off+DIST, hint)` issued once per gc step,
DIST in {0(=shipped),512,1K,2K,4K,8K,16K,32K} bytes,
hint in {T0,T1(L2),T2} at best distances. Shapes (decode):
Q4 3072x1024, 1024x3072, 2048x1024 (cache-resident) and
Q6 151936x1024 head (~155MB stream, DRAM-bound; ~26% of
decode bytes per s746/s755, Q4 ~74%).

## Hypotheses

Written before any build/bench. Paired interleaved rotated
rounds in-process vs DIST=0, median ratio, taskset 1 CPU
[VM EPYC-9D25 t1] (host from /proc/cpuinfo at run time);
night lanes may contend => absolutes unquotable, paired
ratios only, loadavg recorded.

- H1 identity: every (DIST,hint) arm BIT-identical to
  DIST=0 on all 4 shapes. Why: prefetch is a hint, no
  arithmetic/order change.
- H2 Q4 cache-resident [VM t1]: best DIST ratio vs shipped
  0.99-1.01x. Why: weights L2/L3-resident across tokens,
  HW prefetcher already covers the sequential stream
  (DEAD #5); software prefetch only adds issue slots.
- H3 Q6 head stream [VM t1]: best DIST (expect 4K-16K, T1)
  ratio 1.00-1.03x — the only shape where DRAM latency
  could bind and an L2 prefetch ahead of HW tracking
  could help; s755 R4 head win showed head is
  prefetcher-sensitive. Distances <=1K ~1.00 (HW already
  there), 32K <= best (evicts before use / TLB pressure).
- H4 hint: T1 >= T0 (T0 pollutes L1 with lines not used
  for ~DIST/64 gc steps), T2 <= T1 on head.
- H5 gate: byte-weighted (Q4 74% / Q6 head 26%) best arm
  >=1.02x vs shipped => KEEP-direction (separate
  integration row, Jo promotion); <1.02 => KILL, DEAD #5
  stands final for current shipped shape too. Prior:
  kill ~75% (H2/H3 ranges weight to ~1.005).
