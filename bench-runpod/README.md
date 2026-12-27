# bench-runpod — Runpod CPU pods as a bench lane: probe (s309, 2026-12-27)

Handoff Step 1 ("RunPod CPU pods as an llm.rattle bench lane", 2026-12-27):
two short probes on Runpod `cpu3c` (Compute-Optimized, "3 GHz" tier), each
deployed only on Jon's explicit go. Labels: `[runpod-cpu3c-4 tN]` (4 vCPU pod),
`[runpod-cpu3c-8 tN]` (8 vCPU pod). **Never compare these absolutes with VM,
AWS or Colab numbers**, and not even between the two pods (different hosts,
different CPU SKUs).

## Verdict: OUT

- **4 vCPU** ($0.12/hr): OUT by the handoff rule "4 vCPU is 2 physical cores
  (SMT pairs)". Noise on that host was low (A/A IQR 1.0–2.1%).
- **8 vCPU** ($0.24/hr, 4 physical cores): OUT by "A/A per-round paired-ratio
  IQR > 3%" — 4.0–26.7% at t1/t2/t4, with single runs ~10× slow.
- Host-to-host: CPU model differed (EPYC 9655 vs 9655P) → CPU lottery as well.

Runpod cpu3c is not a nightly lane candidate. R2–R4 (adapter, 7-day trial,
nightly switch) should not start for this flavor. `cpu5c` ("5 GHz", $0.035/vCPU,
EU-RO-1/EUR-IS-1 only) was not probed.

## Setup (both pods)

| item | value |
|---|---|
| image | `runpod/base:3.1.1-ubuntu2404` (Ubuntu 24.04.5, glibc 2.39, Python 3.12.3) |
| cloud / DC | SECURE, EU-RO-1, 20 GB container disk, no Jupyter/SSH; commands via the Runpod MCP `exec-pod` |
| safety | `stopAt` create+60 min (API offers stop, not auto-terminate); pod deleted at end, `list-pods` checked clean |
| compiler | release `rattle-compiler-qwen3-2026-12-27`, zip sha256 `35d46ee2…f6c4`, binary `42eebc14…06bf` — OK |
| model | `Qwen3-0.6B-Q4_K_M.gguf` sha256 `ac2d9771…524a` — OK |
| ggml | llama.cpp prebuilt b13368 tarball sha256 `20bc773e…ba83` — OK; backend `libggml-cpu-zen4.so` |
| openrattle | `01736db1beb1a38876fbae7bb98eecb1c5528c08` |
| engine | `engine-v17/engine.rt` sha256 `5a2c35ff…3307`; unproved `-O3` build rc=0, zero simplify notes; binary `145e20f7bbd096a758e3f4c78c22c1c720c2ebde79e68d08ef82bb0dc2f207f8` on both pods (differs from the VM build `fbfcc975…`, gen_sha gates pass) |
| llm.rattle HEAD | pod 1 `acb2d495`, pod 2 `21cd0da3` (engine.rt identical) |
| correctness | Paris QA gen32 orig-drop "The capital of France is **Paris**." gen_sha `1b5d1aac0789`; bench gen_sha `6f9867799d6f` on every v17 run, both pods |

Not checked: the handoff names `llamacpp-ref/compare.py`, which is not in the
repo; ggml was checked only by tarball sha256, backend and rc=0.

## Method (`rp_bench.py`)

15 rounds per section, order rotates each round, one untimed warm-up per
contender, per-run `/proc/stat` steal over the pinned CPUs. v17 = repack
`--chunk 128`, pp128 gen128 (`ids_pp128.txt`); ggml = `llama-bench -m … -p 128
-n 128 -r 1 -t N -ngl 0 -o json`. **engine-v17 is single-threaded**, so v17 A/A
(same binary twice) runs at t1 only; at t2/t4 the A/A pair is ggml vs the same
ggml. Pinning: one thread per physical core, picked from `thread_siblings_list`
(pod 1 t4 = both SMT siblings of 2 cores, info only). The script's CPU sets are
pod 1's; pod 2 used `sed` to swap them for `17` / `17,39` / `17,39,74,81`.
No load gate (host loadavg is host-wide inside the container). Raw per-run
logs stayed on the pods and were deleted with them; the numbers below are the
script's summary output.

## Pod 1: cpu3c 4 vCPU — `x5msnnnyu433lf`

Created 17:55:46 UTC, deleted ~18:05 UTC, cost ~$0.014 (balance delta).

- CPU AMD EPYC 9655 96-Core (Zen 5), max 4509 MHz; flags avx2 avx_vnni
  avx512f avx512bw avx512vl avx512_vnni avx512_bf16 (no amx).
- cgroup `cpu.max` = `max 100000` (no quota); cpuset `39,59,135,155`;
  siblings 39↔135, 59↔155 → **2 physical cores × 2 SMT**, both siblings ours.
- Host loadavg 30–60; steal 0.000% every run.

Throughput [runpod-cpu3c-4 tN], tok/s median (min–max):

| t | contender | pp128 | decode/tg128 |
|---|---|---|---|
| t1 (cpu39) | v17 A | 112.22 (108.48–115.58) | 46.04 (43.57–47.70) |
| t1 | v17 A2 | 112.90 (108.70–114.88) | 46.30 (43.82–47.62) |
| t1 | ggml | 245.01 (236.78–248.92) | 70.93 (67.50–72.57) |
| t2 (39,59) | ggml G | 415.07 (403.99–439.17) | 94.74 (86.96–98.13) |
| t2 | ggml G2 | 415.20 (400.31–438.36) | 95.30 (88.08–99.00) |
| t4 (SMT) | ggml G | 529.33 (510.01–552.96) | 108.75 (104.18–112.93) |
| t4 (SMT) | ggml G2 | 523.38 (509.49–532.76) | 108.29 (103.65–111.68) |

A/A paired ratio, median / IQR% of median: t1 v17 pp 1.0030 / 1.38%, dec
1.0000 / 1.30%; t2 ggml pp 0.9988 / 1.02%, tg 1.0027 / 2.11%; t4 ggml pp 0.9952
/ 1.01%, tg 0.9940 / 1.39%. rattle/ggml t1 paired median pp **0.4630** (IQR
1.87%), decode **0.6502** (IQR 2.24%).

No hypotheses were written before pod 1 (rule 12 postdates it).

## Pod 2: cpu3c 8 vCPU — `mx0ytgti2dl3c4`

Created 18:25:31 UTC, deleted ~18:41 UTC, cost ~$0.064 (balance delta).
Live price re-checked before create ($0.03/vCPU).

### Hypotheses

Written by the coordinator session at 18:29:49 UTC, after the pod was up and
while the t1 section was running, before any result was read (quoted, not
edited):

1. Cores: 4 real cores plus their SMT pairs, on the same EPYC 9655; clears the
   rule the 4 vCPU size failed.
2. pp: quiet, A/A spread ~1%, close to linear scaling, ~3.5× t1→t4 —
   compute-bound and cores reserved.
3. tg: noisier, ~2% at t4, maybe over the 2% line; ~2× t1→t4 — decode is
   memory-bandwidth bound on a shared 96-core host.
4. rattle/ggml t1 ≈ 0.46 pp / 0.65 tg if same CPU; a different CPU would make
   numbers incomparable (CPU lottery).

### Results

- CPU **AMD EPYC 9655P**, max 4509 MHz, same AVX-512 flag set.
- `cpu.max` `max`; cpuset `17,39,74,81,113,135,170,177`; siblings 17↔113,
  39↔135, 74↔170, 81↔177 → **4 distinct physical cores**, both siblings ours.
- Host loadavg 70–128; steal 0.000% every run.

Throughput [runpod-cpu3c-8 tN], tok/s median (min–max):

| t | contender | pp128 | decode/tg128 |
|---|---|---|---|
| t1 (cpu17) | v17 A | 98.19 (83.06–100.61) | 32.09 (29.97–34.01) |
| t1 | v17 A2 | 97.40 (95.21–100.13) | 31.84 (30.01–33.44) |
| t1 | ggml | 208.41 (202.04–228.21) | 48.75 (45.62–52.33) |
| t2 (17,39) | ggml G | 334.06 (307.87–345.89) | 51.81 (49.72–66.40) |
| t2 | ggml G2 | 335.13 (51.02–378.77) | 54.43 (14.82–69.43) |
| t4 (17,39,74,81) | ggml G | 593.96 (55.70–663.24) | 79.19 (72.18–105.20) |
| t4 | ggml G2 | 593.04 (55.53–677.22) | 78.60 (12.80–99.74) |

A/A paired ratio, median / IQR%: t1 v17 pp 1.0026 / **3.99%**, dec 0.9975 /
**7.74%**; t2 ggml pp 1.0102 / **5.85%**, tg 1.0222 / **11.18%**; t4 ggml pp
1.0207 / **13.86%**, tg 1.0019 / **26.71%**. rattle/ggml t1 paired median pp
**0.4613** (IQR 6.93%), decode **0.6524** (IQR 5.09%).

### Hypotheses checked

| # | predicted | measured [runpod-cpu3c-8] | verdict | what it changes |
|---|---|---|---|---|
| 1 | 4 real cores + SMT, EPYC 9655 | 4 distinct cores; CPU **9655P** | partly held | cores: size rule cleared; CPU differs → label every run by CPU model |
| 2 | pp A/A ~1%, ~3.5× t1→t4 | IQR 4.0 / 5.9 / 13.9%; ggml t4/t1 2.85× | failed | reserved cores ≠ quiet; drop "compute-bound means quiet" |
| 3 | tg noisier, ~2% at t4, ~2× | noisier yes; IQR 26.7% at t4; 1.62× | direction held, size failed | decode gate on shared hosts needs A/A, not a fixed % guess |
| 4 | rattle/ggml t1 ≈ 0.46 / 0.65 | 0.461 / 0.652 | held | paired same-pod ratios transfer across hosts/SKUs; absolutes (−13 to −31%) do not |

Reflection:

1. The rattle/ggml ratio moved <0.5% between pods (within the handoff's ≤2%
   host-to-host rule) while every absolute fell; only paired same-run ratios
   are portable claims.
2. Noise tracked host load (loadavg 30–60 quiet, 70–128 noisy). Likely channel
   is shared memory bandwidth / package power — **inferred, not measured**.
3. Steal stayed 0.000% while runs slowed ~10×: in a container, steal is not a
   contention signal. A lane gate must be an A/A check, not steal or loadavg.
4. Pod 1's low noise was host luck; one quiet pod proves nothing. The
   handoff's second-pod rule is what caught it.

## Cost

Two pods, ~26 min total, ~$0.078 (prepaid balance $5.1975 → $5.1190). Both
deleted; the account's only remaining pods are three pre-existing stopped GPU
pods.

## Files

- `rp_bench.py` — runner used on both pods (CPU sets as for pod 1).
