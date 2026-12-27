# perf-roofline — STREAM-like bandwidth roofline + cache sizes (s118, 2026-12-27)

Machine: **VM, AMD EPYC 9D25 126-Core (KVM guest), 4 vCPU presented,
~1.5-CPU shared quota**, AVX2 + AVX-VNNI + AVX512-VNNI (full AVX-512:
f/dq/cd/bw/vl). gcc 13.3.0 `-O3 -march=native`. Every bandwidth below is
labelled **[VM t1]** (1 thread, pinned cpu3 — same CPU as bench-fair5) or
**[VM t2]** (2 threads, pinned cpu1+cpu3, aggregate). GB/s = 1e9 B/s,
STREAM-counted bytes (copy/scale 16 B/elem, add/triad 24 B/elem;
write-allocate traffic is extra, uncounted — no NT stores in the binary,
checked by disassembly).

**Provisional numbers**: another bench may have run in parallel on this
VM and the quota throttles in bursts (individual samples dip to
~5–20 GB/s [VM t1]/[VM t2]; see min column in the raw files). Headlines
are medians of 21 samples per point. Three back-to-back runs of `run.sh`
gave DRAM triad medians of 35.5 / 29.6 / 40.3 GB/s [VM t1] and
45.9 / 45.9 / 49.9 GB/s [VM t2] — that spread is contention, not the
hardware. The tables below are the third (cleanest) run; **re-run
sequentially on a quiet VM before quoting absolutes**. Also note
bench-fair5 ran on a host presenting as EPYC 9D64 while this VM presents
9D25, so ratios against bench-fair5 below are indicative across VM hosts,
not same-window pairs — never compare across machines for a verdict.

## Cache topology (sysfs + lscpu, recorded in env.txt / results-*.txt)

- L1d 48 KiB, L1i 32 KiB, L2 1 MiB — each **shared by a vCPU pair**
  (shared_cpu_list 0-1 and 2-3), despite lscpu reporting 1 thread/core.
  That is why t2 pins cpu1+cpu3 (distinct L1/L2 domains); cpu2+cpu3
  would share L1/L2 and understate t2 cache bandwidth.
- L3 32 MiB, shared by cpus 0-3. Line size 64 B throughout.

## Results, median GB/s (21 samples; min/max in results-t1.txt / results-t2.txt)

Per-array size; each thread owns its own a/b/c arrays, so triad working
set per thread is 3× the array size and residency is per-core at both
thread counts. t2 aggregate working set is 2× the per-thread figure.

| array KiB | triad WS/thread | residency | copy [VM t1] | scale [VM t1] | add [VM t1] | triad [VM t1] | copy [VM t2] | scale [VM t2] | add [VM t2] | triad [VM t2] |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 24 KiB | L1d | 179.34 | 241.76 | 227.77 | 227.33 | 350.95 | 397.27 | 455.19 | 452.73 |
| 64 | 192 KiB | L2 | 89.68 | 88.89 | 90.10 | 90.29 | 179.20 | 177.40 | 178.89 | 179.60 |
| 512 | 1.5 MiB | spills L2 → L3 | 70.70 | 67.94 | 54.64 | 54.40 | 125.55 | 119.85 | 108.46 | 109.27 |
| 4096 | 12 MiB | L3 | 55.47 | 56.78 | 55.40 | 55.56 | 89.35 | 88.78 | 101.48 | 102.23 |
| 16384 | 48 MiB | spills L3 | 49.52 | 50.10 | 45.11 | 44.32 | 68.44 | 74.10 | 59.80 | 57.35 |
| 65536 | 192 MiB | DRAM | 38.18 | 39.54 | 39.49 | 40.25 | 49.38 | 50.73 | 51.12 | 49.89 |

Checksum verified after warmup and after timing at every size
(a=1, b=3, c=10 per element exactly; PASS in both raw files), so no
kernel was optimized away. Copy is a plain vector loop, not memcpy
(`-fno-tree-loop-distribute-patterns`; verified no memcpy/memmove call
in the binary — without the flag gcc substitutes memcpy and copy
measured glibc instead, e.g. 140.47 GB/s [VM t1] at 8 KiB).

## Interpretation

**Decode is not DRAM-bandwidth-bound on this VM — for ggml or for us.**
Qwen3-0.6B Q4_K_M is 372.65 MiB ≈ 0.391 GB (bench-fair5); decode streams
essentially all of it per token (tied embedding is read in full by the
output head; only the input embedding row is spared, KV reads add a
little). At the DRAM triad rate of 40.25 GB/s [VM t1] that is a ceiling
of **~103 tok/s [VM t1]** (76–103 tok/s [VM t1] across the three
contended runs above). Against that: ggml decode 37.89 tok/s [VM t1]
(bench-fair5, 9D64 host — indicative only) is an effective
~14.8 GB/s [VM t1], ~37% of the triad ceiling [VM t1]; engine-v17
decode 28.45 tok/s [VM t1] is ~11.1 GB/s [VM t1], ~28% of ceiling
[VM t1]. The CLAUDE.md ggml vec_dot bar (~11.4 GB/s Q4_K, ~13.8 GB/s
Q6_K) is likewise only ~28% / ~34% of DRAM triad [VM t1]. So raw
bandwidth does not forbid beating ggml decode by a wide margin here —
even 2× ggml decode would need only ~29.6 GB/s [VM t1] effective. What
binds decode is per-byte kernel work (dequant + dot arithmetic, small
matvec latency/overhead), not the memory system. Two honest caveats:
triad counted bytes understate actual traffic (write-allocate adds
~8 B/elem), so the counted ceiling is if anything conservative for
read-mostly weight streaming; and a repacked weight layout larger than
the file (cf. orig-drop RSS ~873 MB [VM t1] in bench-fair5) raises
bytes/token above 0.391 GB and lowers the ceiling proportionally.

**Prefill is compute-bound, full stop.** At chunk 128 the weight traffic
amortizes to ~3.05 MB/token, a bandwidth ceiling of ~13,000 tok/s
[VM t1] at 40.25 GB/s [VM t1]; ggml pp128 at 122.01 tok/s [VM t1]
(bench-fair5) uses ~0.37 GB/s [VM t1] of weight traffic. Bandwidth only
starts to bind near chunk 1 (i.e. decode). Prefill gains must come from
arithmetic throughput and kernel efficiency (vector width, VNNI — s133),
not from streaming weights faster. What cache bandwidth does buy
prefill is tile reuse: L2 triad 90.29 GB/s [VM t1] / 179.60 GB/s
[VM t2] and L3 triad 55.56 GB/s [VM t1] / 102.23 GB/s [VM t2] are the
rates a weight tile re-read across a chunk can be fed at.

**Threading decode buys little bandwidth here.** DRAM triad scales
40.25 → 49.89 GB/s from [VM t1] to [VM t2] (1.24×), ceiling
~103 → ~128 tok/s, before any synchronisation cost (perf-threads found
per-matvec sync on this VM expensive). Cache-resident sizes scale
better (L2 triad 90.29 [VM t1] → 179.60 GB/s [VM t2], ~2.0×; L3 triad
55.56 [VM t1] → 102.23 GB/s [VM t2], ~1.8×), so the weak DRAM scaling
is the memory path / quota, not the cores. On this VM, single-thread
kernel efficiency is worth more than a second decode thread.

**Cache cliffs are where sysfs says they are.** Triad falls
227.33 (L1) → 90.29 (L2) → 54.40 (L2 spill) → 55.56 (L3) → 44.32
(L3 spill) → 40.25 GB/s (DRAM), all [VM t1]. Per-core L3 bandwidth
(55.56 GB/s [VM t1]) is only ~1.4× DRAM, so keeping a hot subset in L3
helps modestly; the 0.391 GB weight set cannot reside there anyway.

## Method / files

- `roofline.c` — copy/scale/add/triad, per-thread arrays, barrier-synced
  samples charged at the slowest thread, median of 21, ~256 MiB counted
  traffic per sample per thread, threads self-pin to successive CPUs in
  the caller's affinity mask, cache topology read from sysfs into the
  output, exact checksum gate.
- `run.sh` — builds (gcc -O3 -march=native), records env.txt
  (date/loadavg/quota/lscpu), runs `taskset -c 3 ./roofline 1` [VM t1]
  and `taskset -c 1,3 ./roofline 2` [VM t2] into results-t1.txt /
  results-t2.txt. Whole run ~11 s.
- Caveats: ~1.5-CPU shared quota + possible parallel bench (medians and
  the 3-run spread above are the mitigation; final absolutes need a
  quiet sequential re-run); hypervisor-reported frequency not trusted,
  so no per-cycle claims; f64 STREAM kernels measure the memory system,
  not dequant arithmetic — that gap is exactly the interpretation above.
