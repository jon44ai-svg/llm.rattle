# Qwen4 tier C waves — bench + optimization toward ggml

Created 2027-01-01 on Jon's "Create waves", after tier C pricing.
Parent row: **s730**. Rows: wave 0 = s738, C1 = s739, C2 = s740,
C3 = s741, C4 = s742. Dependencies: s738 → s739 → s740 → s741 → s742.

**Status: waves created only. No implementation, no pod, no spend
authorized. Jon cap decision pending** (recommended first approval
below). Each wave pre-registers `## Hypotheses` before its pod/code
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
