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

## Hypotheses checked

[VM EPYC-9D25 t1] taskset cpu1/2/3, 4 sessions (1: 13-arm
sweep 15 rounds; 2: 31 rounds shorter blocks; 3: focused
+ A/A; 4: T0 distance refine), loadavg 1.4-2.7 (night
lanes contending => absolutes unquotable, paired medians
only; occasional ~0.3x outlier rounds = contention bursts,
medians robust). Full numbers: results.txt. Reproduce:
`clang -O3 -march=native -o /tmp/prefetch_micro
prefetch_micro.c && taskset -c 1 /tmp/prefetch_micro
0,8,13` (arm indices in results.txt headers). Prefetch
instructions verified in disasm (prefetcht* present).

- H1 identity: **held.** Bit-identical, all arms x 4
  shapes x 4 sessions (memcmp full outputs).
- H2 Q4 best 0.99-1.01: **failed, upside.** 4K T0 means
  over 4 sessions: 3072x1024 1.055, 2048x1024 1.044,
  1024x3072 0.986 (only shape <=1; longest cols, ab
  rebuild + 12 blocks dilutes / stream already tracked).
  Q4 mean 1.028. But the HF L2 form (T1) is actively
  harmful resident: 512B-32K T1 = 0.80-0.96 across Q4
  shapes; T2 same. Hint, not distance, is the mechanism.
- H3 head best 1.00-1.03 at 4-16K T1: **direction held,
  magnitude failed upside.** 4K T0 head mean 1.165
  (sessions 1.199/1.214/1.182/1.067; quieter session4 d0
  24.2GB/s vs ~21.7 contended, ratio compresses as d0
  recovers — magnitude owed quiet). T1 head also wins
  (8K 1.02-1.10) but less than T0; 8K NTA ~1.16-1.22
  contended, untested quiet. Distance: 2K<4K<=6K on
  head session4 (1.049/1.067/1.091), 12K falls off
  (1.027 head, 0.93-0.98 Q4) as predicted for too-far.
- H4 T1>=T0: **failed, inverted.** T0 >> T1 everywhere;
  T1/T2 only win on the DRAM head and lose 4-20% on
  resident Q4. On this EPYC, prefetcht1/t2 apparently
  costs more (L2 fill path) than it saves resident.
- H5 gate >=1.02: **held => KEEP-direction.** Best single
  arm 4K T0 byte-weighted 0.74*1.028+0.26*1.165 =
  **1.064x** contended paired; even session4-only
  (quietest d0) weights to ~1.039. A/A d0b 0.994-1.015
  all shapes, so effect is not order bias. DEAD #5
  reopened for T0 form on current shipped shape only;
  T1/T2 forms stay dead. No engine file touched, no
  promotion. Next row (separate, Jo-gated): integrate
  `_mm_prefetch(w+4096,_MM_HINT_T0)` in matvec512
  (+ price ymm/R4 paths), exact gen_sha by construction
  (H1), quiet paired engine decode gate >=1.02 vs
  shipped before any promotion; per-shape opt-out for
  cols=3072-class if engine bench confirms 0.986.
