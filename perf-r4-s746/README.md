# s746 R4-style row-interleaved Q4_K/Q6_K decode layout

Refill H ref #3: ikawrakow/ik_llama.cpp R4 repacked kernels
(4 rows interleaved, shared activation, scales interleaved with
quants) vs stock ggml layout.

## What shipped already does (baseline, read 2027-01-01)

`engine-v20-residue/vnni_decode.c` `matvec512_q8k` is already a
16-row interleave: `w[g16][block][gc64][lane16][4k]`, lane=row,
one zmm `vpdpbusd` per (gc, 16 rows), activation 4-byte group
register-broadcast per dpbusd, scales/mins interleaved per
(g16,block,j,lane). So a literal R4 (4 rows/AVX2 register) is a
step backwards on AVX-512. The portable R4 *idea* not yet in
shipped: interleave several row-groups in one stream so one
activation broadcast feeds several independent dpbusd chains.

## Candidate (smallest, experiment dir only, rule 13)

R4x16: layout `w4[g64][block][gc64][s4][lane16][4k]` (64 rows
per group; scales/mins/d likewise `[g64][block][j][s4][lane]`),
kernel loops g64 -> block -> j -> chunk, broadcasting each
activation group once for 4 dpbusd (one per s4), 4 independent
acc/S/M/out chains. Arithmetic per row is unchanged: same
integer acc, same scale/min correction, same f32 epilogue
association as shipped => bitwise-identical output by
construction (verified, not assumed). Requires rows%64==0
(all Qwen3-0.6B decode shapes qualify incl. head 151936);
otherwise shipped path. No shipped-engine file touched
(s748 bias lane owns vnni_decode.c next; s716 KV lane separate);
integration, if gated in, is a follow-up row. UNPROVED foreign
C, same status as shipped TU; no proof weakened, no promotion.

## Hypotheses

Written before any build/bench of the candidate. Host
[VM EPYC-9D25 t1], taskset cpu3, paired interleaved AB/BA
in-process rounds, median ratio candidate/shipped, loadavg
recorded (other night lanes running => absolutes unquotable,
paired ratios only).

- H1 identity: candidate output BIT-identical to shipped
  kernel on every benched shape (Q4_K 3072x1024, 1024x3072,
  2048x1024; Q6_K 151936x1024 head), random in-range
  weights/scales/acts. Why: only stream order + broadcast
  sharing change; per-row integer/f32 ops identical.
- H2 small/medium Q4 shapes [VM EPYC-9D25 t1]: paired ratio
  **1.03-1.10x**. Why: weights L2/L3-resident across reps,
  kernel is load-port/latency bound (1 zmm load + 1 broadcast
  load per dpbusd, serial acc chain per j); sharing the
  broadcast 4 ways and 4 independent chains should relieve
  both.
- H3 Q6 head 151936x1024 [VM EPYC-9D25 t1]: paired ratio
  **0.99-1.03x**. Why: 155MB unpacked stream is DRAM-bound;
  candidate moves identical bytes, so ~1.00 unless broadcast
  loads were stealing bandwidth/ports.
- H4 weighted decode estimate (per-token byte shares:
  28 layers Q4 ~440MB-equiv vs head Q6 ~155, i.e. ~74/26):
  **>=1.02x keep** per row gate; <1.02 => kill-record, no
  integration. Predicted weighted 1.02-1.08x from H2/H3.
- H5 shipped-engine identity untouched: Paris + pp128/gen128
  gen_sha `6f9867799d6f` from a fresh build of unmodified
  `engine-v20-residue` in this worktree; model
  Qwen3-0.6B-Q4_K_M.gguf sha256
  ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a
  (on-disk, verified 2027-01-01). Candidate gen_sha follows
  from H1 bitwise equality if integrated unchanged.

## Hypotheses checked

[VM EPYC-9D25 t1] taskset cpu3, bench flock, loadavg 2.7-3.2
(other night lanes on 4 vCPU): absolutes unquotable, paired
interleaved AB/BA medians only. Full numbers: results.txt.
Reproduce: `clang -O3 -march=native -o /tmp/r4_micro r4_micro.c
&& taskset -c 3 /tmp/r4_micro`.

- H1 identity: **held.** Bitwise identical on all 4 shapes,
  every session (memcmp of full output vectors).
- H2 Q4 shapes 1.03-1.10x: **direction held, magnitude
  inconclusive.** Long-arm medians 1.1338/1.1859/1.1822,
  above the predicted band, but steal ranges span 1.0 and
  contended shipped throughput (10-12 GB/s) is ~half the
  least-contended arms (18-21 GB/s) — contention plausibly
  amplifies the win (fewer activation re-reads / streams to
  evict). Quiet magnitude still owed.
- H3 Q6 head 0.99-1.03x: **failed (upside).** Long-arm
  median 1.2581 [1.0208..1.6719], short-arm medians
  1.1511/1.1856/1.2169 — consistently >1.03, so the head
  kernel was not purely DRAM-bound as assumed; broadcast
  sharing / chain parallelism matter even at 155MB. Same
  contention caveat on magnitude.
- H4 weighted >=1.02 keep: **held as direction, magnitude
  unproven.** All 16 shape-session medians >1.01, 15/16
  >=1.03; byte-weighted long-arm ~1.17x contended. Verdict:
  KEEP candidate (do not kill); integration is follow-up
  s848, gated on quiet/Actions paired engine decode
  >=1.02 vs shipped with exact gen_sha — this row does not
  integrate or promote, and vnni_decode.c stays untouched
  for the s748 bias lane.
- H5 shipped identity: **held.** Fresh build of unmodified
  engine-v20-residue, gen_sha `6f9867799d6f` pp128/gen128
  --vnni auto, Paris correct, tensors=197, model sha256 as
  predicted. Candidate gen_sha follows from H1 if s848
  integrates the kernel unchanged.
