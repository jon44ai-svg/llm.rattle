# s783 Mirror ggml CPU FA: pack KV heads / reorder loops vs rat attention

## Context / audit
- ggml b13368 CPU FA (`ggml-cpu/ops.cpp`): decode (q=1, ctx>=512)
  split-KV path -> `..._f16_one_chunk` per q-head, kv-inner online
  softmax, KV reloaded per q-head in group. Tiled path (prefill,
  q>=Q_TILE) packs Q/K/V tiles into wdata buffers (K_f32/V32 tile
  buffers) + simd_gemm over KV tiles.
- Rat shipped (engine-v20-residue): two-pass pair decode (group2,
  KV loaded once per pair, scores materialized, softmax, weighted V).
  s781: online-softmax single-pass pair KILL (0.87 ctx512 / 0.82
  ctx2048 paired [VM t1], gate 1.02). s784: pair/GQA reuse KEEP
  behind --attn gqa (group>2 fix; group2 already reused).
- So the untested ggml-mirror lever is tile-packing + loop reorder,
  NOT online softmax (killed) and NOT pair reuse (kept). Spike:
  synthetic C replica of rat pair decode (nq16/nkv8/d128/group2,
  AVX-512 f32x16, 4-acc dot, 8-acc V, mul/add no FMA, expf softmax),
  exact arithmetic order per head in every arm => bitwise-equal
  outputs asserted. No engine/KV-dtype/proved change in spike.
- Arms: A rat pair ([kv][tok][d] K and V, tok-inner).
  B packed/reordered: K,V pre-packed [kv][tokblock][chunk8][tok4][16]
  (chunk-major tile pack, ggml-tile analogue); scores block2-interleaved,
  V block4 chunk-major; per-head add order unchanged.
  C control: same unroll/reorder as B on unpacked rat layout
  (isolates pack vs reorder/ILP).
  Pack cost excluded: in-engine pack is incremental at KV-write
  (one tok slice/head/token, same bytes written); whole-cache repack
  per token would kill by construction and is not proposed.
- Paired interleaved AB/BA rounds, median ratio, [VM EPYC-9D25 t1],
  ctx512 and ctx2048. Gate: keep only if B/A >= 1.02 at BOTH ctx
  and bitwise exact; else kill-record (no engine change).

## Hypotheses (before any run)
- H1 exactness: B and C outputs bitwise equal to A at ctx512/2048.
  Why: only load addresses / interleave change; per-head dot tree,
  softmax, V accumulation order identical.
- H2 ctx512 [VM EPYC-9D25 t1]: B/A median 1.03-1.15. Why: KV
  4MB/layer-equiv fits L3 across iters; reduce_sum latency / load
  scheduling is exposed, block interleave hides it.
- H3 ctx2048 [VM EPYC-9D25 t1]: B/A median 1.00-1.08, below H2.
  Why: 16MB KV streams from L3/DRAM, bandwidth-bound; single
  sequential packed stream helps prefetch/TLB only modestly.
- H4 attribution: C/A within 0.02 of B/A at both ctx (reorder/ILP
  is the mechanism, packing itself ~neutral on this prefetcher).
  If B>>C, packing is the mechanism and KV-layout change is owed;
  if C~B>=1.02, keep is a loop-unroll, no layout change needed.

## Hypotheses checked
Bench: bench_fa_pack.c (gcc -O3 -mavx512f -ffp-contract=off),
taskset -c 0, chunk-interleaved paired rounds (results2/3.txt;
results.txt = first coarse-round run, same verdict). VM contended
(load ~1, steal bursts; medians of 7 paired rounds quoted).
| H | predicted | measured [VM EPYC-9D25 t1] | verdict |
|---|---|---|---|
| H1 | bitwise exact | exact asserted ctx512+2048, all runs | held |
| H2 | ctx512 B/A 1.03-1.15 | median 0.8411 (run2), 0.9112 (run3) | failed |
| H3 | ctx2048 B/A 1.00-1.08 | median 1.0025 (run2), 1.0087 (run3) | held (low end) |
| H4 | C/A within 0.02 of B/A | ctx512 C/A 0.7510/0.9614; ctx2048 0.9474/0.8761 — C worse than B at 2048, both <1 | failed: reorder alone hurts; packing recovers part, not enough |

Gate FAIL (B/A >=1.02 at neither ctx): KILL tile-pack/reorder for
decode. Rat tok-inner pair loop is already prefetcher-optimal;
block interleave adds register pressure/addressing without hiding
reduce latency (out-of-order core already does), and packed
chunk-major addressing costs more than the single-stream gain.
Consistent with s781 online kill + s784 pair-reuse keep: rat decode
attention structure (two-pass, pair, tok-inner) is not the gap;
ggml's tiled pack pays off for prefill q-tiles (GEMM reuse across
q rows), which decode q=1 cannot exploit. No engine change.
