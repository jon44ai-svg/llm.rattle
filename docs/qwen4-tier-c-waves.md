# Qwen4 tier C waves — bench + optimization toward ggml

Created 2027-01-01 on Jon's "Create waves", after tier C pricing.
Parent row: **s730**. Rows: wave 0 = s738, C1 = s739, C2 = s740,
C3 = s741, C4 = s742. Dependencies: s738 → s739 → s740 → s741 → s742.

**Status update (Jon, 2027-01-01): implement through C4, then ONE
final $1 benchmark pod (paired bench + MMLU-Pro). Interpretation:
the wave-0 (s738) intermediate pod is superseded — no wave-0 pod,
no per-wave pods; C1 (s739) starts now with no pod/spend, and the
single final pod comes after C4.** The original recommendation
below is kept for the record. Each wave pre-registers `## Hypotheses` before its pod/code
and `## Hypotheses checked` after (rule 12); a failed gate gets at
most one Jon-authorized replication, never re-dispatch-until-pass.

## Baseline (main `4d42cb8`, Paris PASS both engines)

[runpod-cpu3g-16 AMD EPYC 9655P AVX-512+VNNI, r1, A/A unmeasured]
candidate t1 pp ~1.47 / decode 0.236 tok/s (4.24 s/tok, wall 153.1 s,
RSS 7.25 GB, shelf 0 evictions); ggml t1 pp128 12.66 / tg128 2.43,
t8 51.03 / 12.22. Ratio ~0.12× pp / ~0.10× decode, **direction-only**
— Paris is a correctness gate, not a benchmark (Jon, 2027-01-01).

Candidate is pure Rattle scalar, single-threaded by construction: no
`std::thread`, no SIMD, no foreign C; `matvec_packed` dequantizes per
element in f32 (Q8_0/Q4_K block-hoisted only); no `--threads` flag.
Decode ≈2.2 GMAC/token (routed experts ~1.01 G, shared ~0.13 G,
output head 0.51 G streamed via `pread` in ~1 MiB row blocks every
token, dense attn/delta-net/HC the rest) at ~0.5 GMAC/s —
scalar-dequant-bound, not bandwidth-bound (active bytes ~1.8 GB/tok
≈0.42 GB/s vs ggml t8 ~22 GB/s). Head alone is plausibly 0.9–1.7 s
of the 4.24 s/tok. Load/first-step 101.6 s is unsplit in evidence
(resident load vs shelf-miss `pread` vs prefill compute) — wave 0
timers resolve it.

In-tree fast paths: `kernels-qwen4/kq4.c` Q8_0 AVX2 integer dot
1.57–1.98 GMAC/s (4–6× scalar f32, contended absolutes, ratio held),
matmat/matvec 2.36–2.38× — **not linked**, linking is Jon's
trust-surface call. Shipped residue has Rattle `std::simd` int-SIMD
Q4_K/Q6_K matvec/matmat, `thread::scope` row-parallel precedent, and
foreign-C VNNI TUs (Jon-approved 2026-12-28 for shipped engine).
Rattle-native SIMD is the priced default; foreign C only on Jon's call.

Repricing calibration: tier A priced 900–2,300 agent-min, landed
~120; tier B landed far under 700–2,100. Optimization is less
asset-rich, so ~0.35–0.5× applied to old tier-C 2,300–6,700.

## Waves

| wave | row | agent-min | Jon-min | pod $ | expected decode ratio |
|---|---|---:|---:|---:|---|
| 0 paired bench + profile | s738 | 150–300 | ~5 | ~0.37–0.48 | measures ~0.10× t1 claimably |
| C1 threading/residency | s739 | 240–480 | 5–10 | ~0.27 | t8 ~0.25–0.40× |
| C2 SIMD + Q8 activations | s740 | 480–960 | 10–20 | ~0.53 | t1 ~0.30–0.55×, t8 ~0.50–0.80× |
| C3 toward 0.7× | s741 | 600–1,200 | 15–30 | ~1.00–2.00 | t8 ~0.60–0.85× |
| C4 parity attempt | s742 | +1,200–3,000 | 30–60 | ~2+ | ≥1.0 decode possible, pp unlikely |

Wave 0→C3 total: **1,470–2,940 agent-min, Jon 35–65 min, pod
~$2.20–3.30** (old tier-C price 2,300–6,700 agent-min).

### Wave 0 (s738) — proper paired benchmark first

Work: candidate `--bench` mode (timed pp/tg excluding load, repeat
rounds in one process so ~100 s load is paid once), harness-labelled
workflow (host CPU stamp, interleaved ABAB rounds, A/A arms),
per-component timers (head / experts / dense / shelf-miss / load
split — doubles as profiling pod), hypotheses pre-registered.

Shape: **pp128 / tg32, 5 interleaved rounds, t1 both engines + ggml
t8 reference** (candidate t8 doesn't exist until C1), plus one
candidate tg128 round as shape sanity. Candidate tg128 t1 ≈9.0
min/round, pp128 ≈87 s/round; 5 tg128 rounds alone = 45 min decode
re-measuring a known 0.10×. Recommended pod ~35–45 min ≈ $0.37–0.48
at $0.64/hr. Claim limits up front: ratio claimable at pp128/tg32
shapes only; tg128 ratio inferred until C1 makes it cheap; host
loadavg was 55–93 host-visible in Paris session 2, so interleaving +
A/A IQR gate apply. ggml A/A included; candidate A/A is the
interleaved rounds themselves.

Gate: labelled paired ratio with A/A spread + component profile
naming top-2 decode costs. **Kill/park: A/A IQR >3% after 5 rounds →
report inconclusive and stop**; do not buy more rounds chasing
precision at 0.236 tok/s — re-bench after C1 when rounds are 3–5×
cheaper. Pod cap needed: Jon approval (see recommendation).

### C1 (s739) — threading + residency hygiene

## Hypotheses (C1, pre-registered 2027-01-01 before implementation)

H-C1.1 Bitwise: `--threads N` (N=2,4) synthetic output is bitwise
identical to t1/default (row-parallel split only; per-row
accumulation order unchanged), on both the standard fixture and a
larger-geometry synthetic bench fixture; Paris ids on synthetic
unchanged. Any diff fails the wave.
H-C1.2 Scaling: on the larger synthetic fixture [VM EPYC 9D64],
t4 wall-time speedup vs t1 >= 2.5x (decode-dominated gen run,
median of 3). Below that after one fix attempt = report blocker
with evidence, merge only green correct code. (Real-model t8
3-5x remains a final-pod claim, not a C1 local claim.)
H-C1.3 Head resident: `output.weight` loaded once as resident
packed bytes (Rattle std has no file mmap — checked
library/std+os; `mapped` is an allocator), eliminating per-token
head `pread` stream; plan reclassifies stream->resident
(+540,344,320 B real geometry), output bitwise unchanged.
Tied-head gather-class stream path retained (parallel per block).
H-C1.4 Shelf index: sorted (tensor, base_elem) index gives
O(log n) exact-pin lookup with linear-scan fallback for
containing slices; hits/misses/evictions counts and output
identical to linear scan, incl. tiny-shelf eviction fixture.
H-C1.5 Parallel resident load (threads>1): resident bytes
identical, load wall not slower on synthetic; t1 load path
unchanged. Small matvecs stay serial (spawn-cost threshold), so
t1/default path is default-identical.
Gates: check.py H1-H6 PASS, check_residency.py PASS (plan
expectations updated for head-resident), real shard1 `--plan`
only (RAM gate closed), no promotion, shipped residue and
Qwen3.8 untouched, foreign-C kq4.c not linked.

## Hypotheses checked (C1, 2027-01-01, [VM AMD EPYC 9D64])

H-C1.1 PASS bitwise: big-geometry synthetic (hidden=384,
vocab=3072) t1==t2==t4 stdout identical, t4 tiny-shelf (64 KiB,
evictions) == t1; standard fixture default==t2==t4
(`engine-qwen4/bench_threads.py`). Shelf stats identical across
t (hits=600 misses=48 evictions=0).
H-C1.2 NOT MET LOCALLY — environment-capped, not code-proven:
t2 median 1.24x, t4 0.99x (gen24, median of 3, interleaved).
This VM cell has ~1.5 CPU quota (4 parallel python burns take
3.4x the wall of 1; nproc=4 is not quota), so t4 >=2.5x is
physically impossible here. One fix attempt done: spawn
threshold swept 16K/64K/256K elems (t2 best 1.25x @16K, t4 best
1.10x @256K, kept 64K as real-model matvecs are ~1M elems where
spawn amortizes). Scaling verdict deferred to the final pod
(t8); spawn-per-matvec vs persistent pool is a C2-era decision
if pod t8 scaling <2.5x. Merged as green correct code per Jon's
implement-through-C4 direction; no local scaling claim.
H-C1.3 PASS: head resident; real shard1 `--plan` exact:
resident 760 tensors 2,706,838,016 B, shelf 120 /
18,119,393,280, gather 2 / 12,060,602,368, stream 0.
H-C1.4 PASS: sorted index + linear fallback; check_residency
ALL PASS incl. tiny-shelf eviction + tied head; stats unchanged.
H-C1.5 PASS (correctness): parallel load exercised on big
fixture (22 MB resident > 4 MiB threshold) at t2/t4, bitwise;
load-wall delta unmeasured at synthetic scale.
Gates: check.py H1-H6 PASS, check_residency.py ALL PASS.
Actuals: ~55 agent-min vs 240-480 estimated (asset-rich:
residue thread::scope precedent transferred directly); Jon 0;
pod $0. Files: engine_qwen4.rt (+--threads, head resident,
shelf index, parallel load), bench_threads.py (new),
check_residency.py plan expectations, this doc, board.
C2 blockers/notes: borrow structure was NOT a blocker (shared
&[u8]/&[f32] + disjoint raw-ptr y chunks); SIMD work must keep
per-row order or re-gate KL; persistent thread pool candidate
if pod shows spawn overhead at ~1,000 matvecs/token.

Work: `--threads N` row-parallel `matvec_packed` via `thread::scope`
(residue precedent; main cost is restructuring `&mut Store` borrow so
shelf/resident bytes are shareable), head resident or mmap instead of
per-token `pread` stream, parallel resident load, shelf-lookup index
(currently linear scan over up to 8,700 entries per matvec, ~10–30
ms/tok), s734 quiet kernel re-bench folded into pod gate.

Expected: t1 unchanged (~0.10×); **t8 decode 3–5×** → ~0.25–0.40× vs
ggml t8, pp similar (sync across ~1,000 matvecs/token is the risk).
Gate: **bitwise identical** to t1 (same per-row accumulation order;
synthetic fixture + Paris ids); any diff fails the wave. Pod gate
~25 min ≈ $0.27 (tg32/pp128 ×5 t8 + t1 control + tg128).
**Kill/park: t8 scaling <2.5× after one fix round** → profile
sync/bandwidth before C2; no SIMD on a broken threading base.

### C2 (s740) — SIMD kernels (the big lever)

## Hypotheses (C2, pre-registered 2027-01-01 before implementation)

Design: Rattle-native `std::simd` only, foreign-C `kq4.c` NOT
linked. Q4_K experts: Q8_K activation quantization (256-block,
ggml numerics, residue `matvec_q`/`q4k_block_sm_simd` precedent
transferred, bsums for the min term) when cols%256==0 and the
row range is 256-aligned. Q8_0 head/dense: per-32 Q8 activation
quantization (ggml q8_0xq8_0 numerics: d=amax/127 per 32) when
cols%32==0 and 32-aligned. BF16: widen (u16<<16 bits, per-lane
from_bits — no public vector bits-reinterpret in Rattle simd) +
F32 FMA dot. F32: F32 FMA dot (8-lane, 4 accumulators). IQ4_NL
matvec stays scalar (PLE table is gather, not matvec-hot).
Dispatch: SIMD only when rows*cols >= 65536 (quantize/alloc
overhead amortizes; same threshold as C1 spawn) and alignment
holds, else scalar exact path. `--simd on|off` / `--exact`
selects; default on. C1 row-parallel wrapper preserved:
activations quantized once per matvec, shared read-only across
row chunks, so tN output == t1 output bitwise within a mode.
Persistent thread pool: NOT in C2 unless cheap+bitwise-safe —
spawn-per-matvec risk stays named for the final pod (C1 note);
SIMD shrinks per-matvec work, making spawn relatively worse,
so pool is a C3 candidate if pod t8 scaling <2.5x.

H-C2.1 Kernel gain: in-engine `--bench-matvec` synthetic
real-shape kernels [VM EPYC 9D64 t1, quota ~1.5 CPU,
contended absolutes, interleaved scalar/SIMD rounds, median]:
Q4_K 512x2048 and Q8_0 8192x2048 each >=2.0x GMAC/s vs scalar
`matvec_packed` (SIMD time includes activation quantization).
Below 2x after one fix attempt = kill/report per wave gate.
BF16/F32 2048x2048 reported, no kill bound (dense share small).
H-C2.2 Numerics synthetic: big fixture (hidden=384, vocab=3072;
head/dense SIMD-active, Q4_K cols=384 falls back scalar —
expert SIMD numerics are kernel-bench + final-pod gated, named
gap) simd-on vs --exact: greedy gen ids identical, step argmax
identical every position, max|dlogit| <= 0.05 over all emitted
logits, per-position max|dlogit| reported (s736 residual not
masked: no averaging away), KL(simd||exact) per position mean
<= 1e-3 (proxy only; real KL vs ggml baseline mean 0.0967,
tolerance no >2x regress, is final-pod only).
H-C2.3 Exact path preserved: `--exact`/`--simd off` output
bitwise == pre-C2 scalar (standard fixture default run:
rows*cols <64K everywhere, so default is also bitwise there);
check.py H1-H6 PASS unchanged, check_residency.py ALL PASS
(both modes same-path bitwise comparisons).
H-C2.4 Threading preserved: big fixture simd-on t1==t2==t4
bitwise; --exact t4 == t1 bitwise.
H-C2.5 Real shard1 `--plan` only, unchanged from C1 (resident
760/2,706,838,016 shelf 120/18,119,393,280 gather 2 stream 0).
No promotion, shipped residue/Qwen3.8 untouched.

## Hypotheses checked (C2, 2027-01-01, [VM AMD EPYC 9D64 t1,
quota ~1.5 CPU, contended absolutes])

H-C2.1 PASS kernel gain (`--bench-matvec`, median of 5
interleaved rounds, quantization included in SIMD time):
Q4_K 512x2048 scalar 0.396 -> SIMD 7.265 GMAC/s = 18.33x
(max|diff| 0.142 on max|ref| 39.24, 0.36% rel);
Q8_0 8192x2048 0.903 -> 6.506 = 7.20x (0.832/246.25, 0.34%);
BF16 2048x2048 0.233 -> 13.715 = 58.85x; F32 2048x2048
0.233 -> 8.264 = 35.47x. Repeat run: 16.83x/7.12x/59.02x/
34.31x -- ratios stable, absolutes contended. No fix attempt
needed; kill bound (>=2x) cleared by 3.5-9x margin.
H-C2.2 PASS synthetic numerics (big fixture, simd vs --exact,
27 positions): gen ids + step argmax identical every position;
max|dlogit| 0.0431 <= 0.05 bound, per-position 0.031-0.043
(printed in bench_simd.py output, no position masked);
KL(simd||exact) mean 5.63e-05, max 8.40e-05 <= 1e-3 proxy
bound. Named gap stands: Q4_K experts scalar-fallback at
cols=384 synthetic, so expert SIMD numerics rest on kernel
bench rel-diff 0.36% + final-pod KL vs ggml (baseline mean
0.0967, no >2x regress) + Paris ids there.
H-C2.3 PASS: check.py H1-H6 PASS unchanged, check_residency
ALL PASS; standard fixture default == --exact == --simd off
bitwise (all matvecs below 64K dispatch threshold).
H-C2.4 PASS: big fixture simd t1==t2==t4 bitwise, --exact
t4==t1 bitwise. (Chunk rows never re-apply the size
threshold, so kernel choice cannot flip with thread count.)
H-C2.5 PASS: real shard1 --plan exact vs C1 (resident
760/2,706,838,016 shelf 120/18,119,393,280 gather 2/
12,060,602,368 stream 0). No promotion; residue/Qwen3.8
untouched; kq4.c not linked (H13 grep gate).
Design notes: acts allocated per matvec (Vec<Q8K>/Vec<Q8A>,
quantized once, shared across C1 row chunks); persistent
thread pool NOT added in C2 -- spawn-per-matvec risk grows as
SIMD shrinks matvec time, pool is first C3 candidate if final
pod t8 scaling <2.5x. Tied-head stream blocks: last partial
block keeps caller shape decision (no kernel flip).
Actuals: ~35 agent-min vs 480-960 estimated (residue
matvec_q precedent transferred directly, as in C1); Jon 0;
pod $0. Files: engine_qwen4.rt (SIMD kernels + --simd/--exact
+ --bench-matvec), bench_simd.py (new), README, this doc,
board.
C3 notes: kernel GMAC/s suggests decode becomes
bandwidth/shelf/spawn-bound, not compute-bound, at t8;
grouped-expert prefill matmat + SoA repack + pool are the
levers; AVX-512/VNNI foreign TU remains Jon trust call.

Work: Rattle `std::simd` integer-dot matvec for Q4_K experts + Q8_0
head/dense with **Q8 activation quantization** (ggml's own numerics;
residue `matvec_q` precedent), BF16 widen path, F32 FMA; scalar
exact path kept behind a flag. Foreign-C route (`kq4.c` link or VNNI
TU reuse) only on Jon's trust call.

Expected: t1 decode **3–6×** → t1 ratio ~0.30–0.55×; with C1, t8
~0.50–0.80× if bandwidth/sync cooperate; pp ~0.25–0.45× (still
token-major). Gate: activation quantization is **not bitwise** —
teacher-forced KL vs ggml within s733 tolerance (~0.2 top-logit;
Paris KL mean 0.0967 baseline, do not regress beyond ~2×) + Paris
ids + synthetic max|dlogit| bound; s736 residual (~0.15) must not be
masked — KL before/after per position. Pod gates 2 × ~25 min ≈
$0.53. **Kill/park: t1 gain <2×, or KL regresses past tolerance with
no component named** → park SIMD route, keep C1 result.

## Hypotheses (C3, s741, pre-registered 2027-01-01 before code)

Jon authorized C1→C4 then one $1 final pod (paired bench +
MMLU-Pro); C3 only here, no pod/spend. Subset by expected
value/risk: (1) persistent thread pool replacing
spawn-per-matvec (~1,000 spawns/token at real geometry; SIMD
shrinks matvec time so spawn/sync share grows — first C3
candidate named in C2 notes), Rattle-native
`std::sync::{Arc,Mutex,Condvar}` + `thread::spawn`, job =
raw-pointer row-chunk descriptor, main thread runs chunk 0;
parallel threshold 64K→32K MACs (pool sync ≪ spawn).
(2) Grouped-expert prefill matmat: `--prefill` FFN sub-block
batches tokens — router/selection per token, then per expert
pin once + gate/up/down matmat over its tokens (weight row
unpacked once, dotted vs each token's Q8 acts; shared-expert
and dense FFN same matmat over all tokens). Per-token expert
contributions accumulated in original slot order via slot
buffer, so arithmetic order per token is unchanged.
(3) Activation scratch reuse: Q8K/Q8A Vecs owned by Store,
resized not reallocated per matvec.
Skipped in C3, with reasons: SoA scale-split repack (18 GB
shelf transform + residency/checkpoint interplay, gain
unproven vs 18.3× int-dot kernel — C4 lever); expert
prefetch/overlap (shelf all-resident on final pod, overlap
complexity vs pool win); HC/delta-net/QSA glue fusion (small
share once matvecs are SIMD, high bitwise risk — C4);
AVX-512/VNNI (not expressible as Rattle-native `std::simd`
lane widths beyond AVX2 forms used; foreign TU remains Jon
trust call, not taken). No promotion; residue/Qwen3.8
untouched; kq4.c not linked.

H-C3.1 Pool bitwise + overhead [VM AMD EPYC 9D64, quota ~1.5
CPU, contended absolutes]: big fixture simd t1==t2==t4 and
--exact t4==t1 bitwise (stdout identical); gen bench
median-of-5 interleaved C3-vs-C2 binary at t2/t4: C3 not
slower than C2 spawn version by >5% (quota caps scaling;
real t8 spawn saving is final-pod gated). Kernel bench
(--bench-matvec, serial) ratios within noise of C2
(Q4_K ≥8×, Q8_0 ≥4× floors, vs C2 18.3×/7.2×).
H-C3.2 Grouped prefill bitwise + speed: --prefill ==
token-major decode bitwise on standard fixture (37-token
prompt, check.py) and big fixture simd t1/t4 + --exact;
prefill wall (37-token prompt, big fixture, median-of-5
interleaved vs C2 binary --prefill) ≥1.10× faster synthetic
(real pp gain pod-gated; synthetic experts are 4/2 vs real
256/8, grouping win understated).
H-C3.3 Scratch reuse: no per-matvec Vec allocation in matvec
(code inspection); covered bitwise by H-C3.1/2.
H-C3.4 Numerics unchanged: kernels untouched, so big-fixture
simd-vs-exact max|dlogit| ≤ 0.05 and KL proxy mean ≤ 1e-3
(same bounds as H-C2.2; expect ≈ C2's 0.0431 / 5.6e-05).
H-C3.5 check.py H1-H6 PASS, check_residency.py ALL PASS,
real shard1 `--plan` unchanged (resident 760/2,706,838,016
shelf 120/18,119,393,280 gather 2/12,060,602,368 stream 0).

## Hypotheses checked (C3, 2027-01-01, [VM AMD EPYC 9D64,
quota ~1.5 CPU, contended absolutes])

Implemented: persistent pool (Arc/Mutex/Condvar, generation
counter, main runs chunk 0, threshold 32K MACs), grouped
prefill (per-expert pin-once gate/up/down matmat with 4-token
accumulator tiles, slot-order accumulation; shared/dense
matmat over all tokens; head matmat chunked 64), activation
scratch reuse. Plus hidden=512 fixture in bench_c3.py (cols
%256==0 so expert SIMD/matmat dispatch; C1/C2 big fixture
cols=384 never exercised expert SIMD).
H-C3.1 PASS pool: bitwise simd t1==t2==t4 + exact t4==t1
(big + 512 fixtures, bench_simd/bench_threads/bench_c3);
C3 stdout == C2 stdout bitwise decode+prefill. Interleaved
median-of-5 vs C2 spawn binary [512 fixture]: decode
prompt4/gen24 t1 1.02×, t2 1.07–1.17×, t4 1.40–1.50×;
prefill t4 1.44–1.52× (two runs). Absolute t4 still slower
than t1 locally (quota 1.5 CPU: bench_threads t2 1.19×,
t4 1.07× vs t1) — pool removes spawn overhead, quota caps
scaling; t8 saving pod-gated. Kernel bench unchanged:
Q4_K 17.3×, Q8_0 7.2×, BF16 58.8×, F32 37.1× (floors met).
H-C3.2 bitwise PASS (prefill==decode simd t1/t4, exact t4,
37-token, both fixtures; check.py H4), speed leg FAILED
synthetic: prefill t1 C2/C3 = 0.99–1.01× vs ≥1.10× hoped.
Synthetic weights are cache-resident and compute-bound, so
grouping's mechanism (expert/head weight bytes read once per
group/chunk instead of per token from shelf/DRAM; real head
~520 MB/token prefill, expert group ≈4 tokens at pp128) is
invisible locally and remains pod-gated — not claimed.
H-C3.3 PASS: acts scratch in Store, take/resize/quantize/
restore; no per-matvec allocation (inspection + bitwise).
H-C3.4 PASS numerics identical to C2: max|dlogit| 0.043120,
KL mean 5.63e-05 max 8.40e-05 (kernels untouched).
H-C3.5 PASS: check.py H1–H6, check_residency ALL PASS
(incl. H13 kq4.c not linked), real shard1 --plan exact
(resident 760/2,706,838,016 shelf 120/18,119,393,280
gather 2/12,060,602,368 stream 0). No promotion;
residue/Qwen3.8 untouched.
Skipped → C4 levers: SoA scale-split repack, expert
prefetch/overlap, HC/delta-net/QSA glue fusion, attn
projection batching in prefill (qkv/z/wq/wk/wv still
per-token), AVX-512/VNNI foreign TU (Jon trust call).
Actuals: ~15 agent-min vs 600–1200 estimated (C1/C2
precedent transfer again); Jon 0; pod $0.

### C3 (s741) — toward 0.7×

Work: grouped-expert prefill matmat (chunk touches ~all
experts/layer; kernels-qwen4 matmat 2.36–2.38× is the mechanism),
SoA scale-split repack at load (s440 form), AVX-512/VNNI path for
Q4_K + Q8_0 head (foreign TU — Jon trust call, precedent exists),
expert prefetch/overlap with dense compute, HC/delta-net/QSA glue
fusion, load-time repack parallelization.

Expected: decode ~0.60–0.85× t8, pp ~0.35–0.60× (prefill is where
ggml's lead lives — dense precedent 0.713 at promotion). Gates:
paired ratio claimable (5 interleaved rounds, A/A IQR ≤3%, one
replication), KL tolerance held, scalar-path identity unchanged.
Pod gates ~$1.00–2.00 across the wave. **Kill/park: decode paired
ratio <0.7 after C3's first sub-wave → report, Jon re-decides**
rather than grinding.

## Hypotheses (C4 + final-pod tooling, s742, pre-registered
2027-01-01 before code)

Jon authorized C1→C4 then ONE final $1 pod (paired bench +
MMLU-Pro). This wave: C4 green subset + final-pod tooling prep
ONLY; no pod/spend here (parent dispatches the pod after merge).
Correctness first, no grinding: priced +1200–3000 agent-min but
C1/C2/C3 actuals were 55/35/10, so timebox to the levers below.

C4 subset chosen by expected value/risk, all bitwise-targeted:
(1) Attn-projection prefill batching: linear qkv/z/beta/alpha
and full idx_k/wq/wk/wv/idx_q become matvec_batch over the
prompt's mixed_batch (weight bytes read once per layer instead
of per token; per-token arithmetic unchanged). HC mix matvecs
(down/up/inject) batched the same way over xn_batch.
(2) Head only at final position in score/bench prompt paths
(step_token want_logits flag): prompt tokens skip hc_head+head
(~520 MB Q8_0 read/token at real geometry); gen/emit protocol
unchanged. (3) Glue fusion, bitwise: delta-net S update + oh
read fused into one pass (oh accumulation order over i
unchanged); shelf last-hit cache (validated contains-check,
cleared on eviction) cutting decode shelf_find scans.
Skipped with reasons (honest, not silently dropped): SoA
scale-split repack (18 GB shelf transform + residency/checkpoint
interplay; gain unproven vs C2 int-dot kernel, high risk inside
the final-pod budget — not feasible/safe this wave); expert
prefetch/overlap (shelf all-resident on final pod, so no disk
latency to hide; overlap complexity vs pool win); AVX-512/VNNI
(not Rattle-native std::simd; foreign TU is Jon's trust call,
not taken); head/decode tiling beyond C3 chunk-64 matmat +
final-position head (decode head is one matvec, pool row-split
already). No promotion; residue/Qwen3.8 untouched; kq4.c not
linked.

H-C4.1 Bitwise: prefill==decode (check.py H4 incl. 37-token),
big/512 fixtures simd t1==t2==t4 + --exact t4==t1, C4 stdout ==
C3 stdout on decode+prefill; numerics = C2/C3 (max|dlogit|
≤0.05, KL proxy mean ≤1e-3). Any diff fails the wave.
H-C4.2 Speed synthetic [VM EPYC 9D64, quota ~1.5 CPU, contended
absolutes, median-of-5 interleaved vs C3 binary]: prefill and
decode not slower than C3 by >5% at t1/t4. Real pp/decode gain
(projection/head weight bytes read once) is DRAM-mechanism and
pod-gated, not claimed synthetic (C3 H-C3.2 lesson).
H-C4.3 Score-batch tooling: `--score-batch prompts.jsonl --out
scores.jsonl [--shelf-bytes N][--threads N][--heartbeat]
[--resume]`: load once, per-question state reset, shelf
persists, head only final position, one JSON line per question
{qid,n_prompt,letter_logits[10],argmax_id,top1_logit,
logsumexp,top20,wall_s,shelf stats}, append+fsync per line,
--resume skips done qids. Synthetic gate: final-position
letter logits/top20/logsumexp == gen path at last prompt pos;
identical question twice (and after a different question)
identical output except wall_s/shelf counters (state reset).
H-C4.4 Bench tooling: candidate `--bench` in one process,
load excluded: pp128 (prefill, head final only) / tg32 /
tg128 (greedy decode, head per gen token) rounds at t1 and t8
(--threads selects; pod script runs both), per-round wall +
tok/s lines. Synthetic gate: runs, round count exact, tg
argmax chain == gen path for same prompt.
H-C4.5 MMLU-Pro subset+metrics scripts unit-tested synthetic:
eligibility (exactly 10 options, answer_index 0–9, nonempty,
question+options chars ≤1500, tokenized ≤512 replace-next),
allocation n=100 (math11 physics11 chem9 law9 eng8 other8
econ7 health7 psych7 business7 bio6 phil4 cs3 history3),
per-category sort by sha256("mmlu-pro-qwen4-v1|20270101|"+qid),
smooth weighted round-robin interleave, nested prefixes
(50 ⊂ 75 ⊂ 100); metrics: paired accuracy diff, discordant
b/c, McNemar exact, Wilson CIs, agreement/kappa, letter KL,
per-category counts only, non-comparability statement.
H-C4.6 check.py H1–H6 PASS, check_residency.py ALL PASS, real
shard1 `--plan` unchanged (resident 760/2,706,838,016 shelf
120/18,119,393,280 gather 2/12,060,602,368 stream 0) if the
shard is present locally; else named unrun.

## Final pod (pre-registered before pod; parent dispatches)

HARD CAP $1.00 total, refuse hourly >$0.70, cpu3g-16 EU-RO-1,
wrap-up at $0.80 or 75 min, terminate-don't-stop, deletion
verified, evidence checkpointed incrementally (results.json +
scores.jsonl append+fsync). Order: download+sha model → build
candidate+ggml → Paris sanity candidate → tokenize/freeze
MMLU prompts via ggml server (apply-template enable_thinking
false, append "Answer:", letter ids [357,417,351,414,458,426,
469,462,353,604] detokenize " A".." J" asserted, suffix ids
[15666,25]) → stop server → candidate score-batch adaptive
n∈{100,75,50} by first-3 projection, hard stop at
deadline−(ggml+bench+reserve) → ggml MMLU paired set
(/completion prompt=ids n_predict1 n_probs2048 temp0
cache_prompt true, fallback n_probs248320 if a letter missing)
→ paired speed pp128/tg32 ×5 interleaved t1+t8 + tg128 anchor
r1 → report. Squeeze order if time runs short (drop in this
order): tg128 anchor, t1 speed rounds (t8 priority), ggml
bench rounds 5→3, MMLU n 100→75→50 (paired set shrinks for
both, never candidate-only). Never squeeze: Paris sanity,
deletion verification, evidence fetch reserve.
Bench hypotheses: candidate/ggml paired ratios reported per
round with A/A spread; no ratio claimed beyond the rounds run;
t8 decode is the headline, pp128 second, tg128 anchor only.
Eval hypotheses: paired letter accuracy on the frozen subset
only; McNemar exact on discordant pairs; Wilson CIs; letter-KL
(candidate||ggml over 10 letters); NOT comparable to published
MMLU-Pro numbers (subset, letter-logit scoring, no CoT) — the
claim is candidate-vs-ggml parity on identical prompts, nothing
more. Paris ids must match session-2 exact or eval/bench
numbers are reported as suspect, not silently trusted.

## Hypotheses checked (C4 + tooling, 2027-01-01, [VM AMD EPYC
9D64, quota ~1.5 CPU, contended absolutes])

Implemented: attn-projection prefill batching (linear
qkv/z/beta/alpha, full idx_k/wq/wk/wv/idx_q as matmat over
mixed_batch), HC-mix batching (down/up/inject matmat), router
matmat in grouped prefill, head only at final position in
score/bench prompt paths, delta-net S-update+oh glue fusion
(one S pass), shelf last-hit cache (validated, cleared on
eviction), candidate `--score-batch` + `--bench`
(pp128/tg32/tg128-anchor, t-switching in one process,
`--bench-stdin` interleave protocol), MMLU-Pro subset/metrics
scripts + synthetic tests, final pod script + `runpod-final`
workflow ($1.00 cap math: hourly ≤$0.70, ≤68 min, wrap-up
≤$0.80, slack ≤$0.95). Skipped, reasons in hypotheses: SoA
scale-split repack, expert prefetch/overlap, AVX-512/VNNI
foreign TU (Jon trust call), head tiling beyond chunk-64 +
final-position. No pod/spend in this wave; no promotion;
residue/Qwen3.8 untouched; kq4.c not linked.
H-C4.1 PASS bitwise: check.py H4 prefill==decode (37-token),
bench_c3 script vs saved C3 binary stdout identical
decode+prefill (hidden=512), pool t1==t2==t4, bench_simd
numerics = C2/C3 (max|dlogit| 0.043120 ≤0.05, KL mean
5.63e-05 ≤1e-3), bench_threads bitwise t1==t2==t4 incl.
tiny-shelf.
H-C4.2 PASS not-slower synthetic (median-of-5 interleaved
C4 vs C3 binary, bench_c4.py): decode t1 0.979×, prefill t1
0.990×, prefill t4 1.057× (ratio C3/C4; >0.95 bound held).
Real pp/decode gain pod-gated, not claimed.
H-C4.3 PASS score-batch synthetic (bench_c4.py): letter
logits/top20/logsumexp/argmax == gen path at last prompt
position; identical question after a different question
identical except wall_s/shelf (state reset); --resume skips
done qids full + partial; append+fsync per line in code.
H-C4.4 PASS bench synthetic: rounds/threads exact
[(1,4),(1,1),(2,4),(2,1)], tg128 anchor round 1 only, tg
argmax chain == gen path, --bench-stdin ready/trigger
protocol; synthetic pp128 t4 413.9 tok/s, tg32 t4 205.8
tok/s (hidden=512 fixture, no real claim).
H-C4.5 PASS MMLU scripts synthetic (test_mmlu.py, CI python
job): alloc 100 exact, hash order, nested prefixes,
eligibility + tokenized>512 replace-next, prompt exact,
metrics diff/b/c/McNemar/Wilson/kappa/KL/per-category/
non-comparability, adaptive choose_n + bench_summary.
H-C4.6 PASS: check.py H1–H6, check_residency ALL PASS (incl.
H13 kq4.c not linked), real shard1 `--plan` exact (resident
760/2,706,838,016 shelf 120/18,119,393,280 gather
2/12,060,602,368 stream 0).
Actuals: ~15 agent-min vs +1200–3000 priced for C4 parity
(C1/C2/C3 precedent transfer + tooling reuse); Jon 0; pod $0.
Final pod remains parent-dispatched under the $1 cap with
bench/eval hypotheses above pre-registered.

### C4 (s742) — parity / north-star honesty

Decode ≥1.0× vs ggml t8 on an AVX-512 host is plausible but not
promised (needs VNNI + repack + prefetch all landing, against
ggml's own AVX-512/VNNI denominator). Prefill ≥1.0× is unlikely on
any priced horizon (dense engine sits at 0.713 after days of work).
North-star (pp **and** decode >1.0, replicated) is not honestly
priceable; success not guaranteed. **Starts only on Jon's explicit
call after C3 numbers.**

## Transfer to Jon's 3450U

C1 threading and C2 AVX2 SIMD transfer; VNNI/AVX-512 work does not
(3450U: AVX2, no VNNI, 4C/8T, 16 GB). The model doesn't fit
resident — resident 2.17 GB + shelf ~8 GB (f≈0.44) leaves ~320
MB/token expert-miss disk traffic, so local decode is shelf-bound,
estimated ~1–3 tok/s after C1+C2, **unmeasured**. RunPod ratios do
not transfer as absolutes; ggml on the 3450U is also far slower than
on EPYC 9655P. A 3450U claim needs a Jon-run bench (Jon 15–45 min
setup + per-run minutes), priced separately if wanted.

## Unknowns

Load-101.6 s split and per-component decode split (wave-0 timers
resolve; synthetic-scale profile would mislead — shapes differ),
thread-sync overhead at ~1,000 matvecs/token, host-noise A/A spread
on RunPod, whether Rattle `std::simd` int-dot compiles to competitive
AVX2 on this trunk (residue precedent yes for Q4_K dense shapes;
expert 512-row shapes are narrower).

## Recommended first approval (NOT yet approved)

**Wave 0 + C1 together** (bench first, then threading, re-bench
claimable): 390–780 agent-min, Jon ~10 min, **pod cap $1.50 / 120 min
total across both pods**, expected actual ~$0.65–0.75. Same guard
pattern as Paris: refuse hourly >$0.70, terminate-don't-stop,
deletion verified, one pod per gate, failure reports back. The
wave-0 component profile reprices C2/C3 with evidence instead of
arithmetic. **Jon cap decision pending — no wave starts without it.**


## Hypotheses checked (final pod, 2027-01-01, run 53055307587)

Dispatched runpod-final on main `e444508` with defaults
(cpu3g-16, EU-RO-1, max 68 min, refuse hourly >$0.70) under Jon's
$1.00 hard cap, one pod, no retry. Pod `gzqm2sbhbktigm`
(rattle-final-53055307587-1) created 2026-12-31T23:26:47Z,
status RUNNING, $0.64/hr. **The container never accepted exec:**
every exec attempt returned 409 "Pod container is starting, retry
shortly". `runpod_ctl.py wait --timeout-s 600` exited 1 after
~127 s because `pod_exec` hard-caps busy retries at 12 attempts
(~2 min) regardless of the wait timeout — the pre-registered
sequence (download+sha, build, Paris sanity, MMLU-Pro freeze/score,
ggml paired MMLU, paired pp128/tg32 x5 t1+t8 + tg128 anchor)
never started. Fetch retried the same 409 for another ~2 min
(continue-on-error, no results.json; artifact holds pod.json
only). Delete step: DELETE -> 204, pod confirmed gone (404) at
23:31:02Z; separate cleanup job found no pod by exact name.
Lifetime ~4.3 min at $0.64/hr = **~$0.045 estimated (excl. disk)
of the $1.00 cap**. No second pod / no retry without Jon.

Bench/eval hypotheses: **UNTESTED — no numbers.** Paris sanity,
paired ratios (pp/tg, t1/t8, A/A IQR), MMLU-Pro paired accuracy /
Wilson / McNemar / kappa: none measured; host CPU label unknown
(exec never ran, so no host stamp). C4 correctness/speed claims
remain exactly as locally gated in H-C4.1..6 checked above;
nothing here confirms or refutes them on real weights.

Fix in this PR (no spend): `pod_exec` gains `busy_deadline_s`;
`cmd_wait` passes its remaining `--timeout-s` budget so a slow
container start is waited out up to the caller's timeout instead
of the fixed 12-attempt cap. Other callers keep the 12-attempt
default (fetch must not burn cap minutes retrying a dead pod).
Evidence: `qwen4-final-s742/runpod-2027-01-01/` (README, pod.json).
Estimate-vs-actual: expected ~58 min pod / ~$0.62 of $1 cap;
actual ~4.3 min / ~$0.045, zero measurements. Next step is Jon's
call: authorize a fresh pod (remaining cap math is his to set)
or park tier C at local gates.

## Fresh final pod (Jon 2027-01-01 01:46 IST)

Jon tapped "Fresh pod within remaining ~$0.95". Authorization: ONE
pod, total tier-C final spend incl. failed pod ~$0.045 <= $1.00,
this pod <= $0.95, refuse hourly > $0.70, wrap-up $0.75/~70 min,
hard terminate by ~85 min, terminate-don't-stop, deletion
verified, no retry pod/host without Jon. Hypotheses: final-pod
bench/eval hypotheses pre-registered in PR #459 and recorded
untested in PR #460 are reused unamended; only the budget is
amended ($0.95 remaining). Sequence per pod_final.py: download+sha
-> candidate Paris sanity -> MMLU-Pro candidate (n by measured
per-question projection, nested 100/75/50) -> ggml MMLU same subset
-> paired speed pp128/tg32 interleaved x5 t1+t8 + tg128 anchor,
A/A IQR >3% inconclusive. Labels [runpod-cpu3g-16 <CPU> tN].

## Fresh final pod result (run 53057834595) — FAILED pre-bench

Hypotheses checked: **untested again**. Pod cpu3g-16 EU-RO-1
$0.64/hr created 2026-12-31T23:49:34Z, host AMD EPYC 9655P
AVX-512+VNNI, download+sha256 all 3 shards ok in 249.2 s, then
`build_candidate` failed: `git fetch origin 01736db1...` from
openrattleorg/rattle prompted for username. Verified after:
upstream repo is **empty** (API 409 "Git Repository is empty",
main branch 404) — it was wiped/emptied after the Paris pods.
This also puts CI's compiler-pin checkout at risk. Pod lifetime
~5 min, spend ~$0.055 est; total final-pod spend ~$0.10 of
$1.00 cap; deletion verified (delete step + cleanup job success).
Evidence: `qwen4-final-s742/runpod-2027-01-01-fresh/`.
Fix before any retry (Jon decision): vendor OpenRattle stdlib +
compiler or a sha-pinned prebuilt candidate binary in an
llm.rattle release asset; local tree survives at
~/workspace/openrattle-01736db1. No bench/MMLU numbers exist.

Update 2027-01-01: fix landed — PR #465 (codeload tarball +
balance pre/post, Jewel) then PR #467 (vendored sha-pinned
release assets supersede codeload; docs/OPENRATTLE-VENDOR-S743.md).
Final bench retry remains Jon/Jewel call (additional $1 per
PR #465); no quill pod spend.
