# engine-v17 — v15 + decode GQA pair_fused + think-token mask fix (2026-12-27)

Machine/threads: **VM, single thread `taskset -c 3` (cross-check
`-c 2`) [VM t1]**, unproved Rattle build (`--unproved -O3`,
~4 s; this build checks no proof, no theorem covers it), real
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`. Derived from
`../archive/engine-v15/engine.rt` (6,253 lines, sha256 `b50d9b10…99f6`)
by anchor-asserted `transform.py` (6,451 lines, sha256
`5a2c35ff…3307`; binary 747,392 B vs v15 739,200 B, sha256
`fbfcc975…105f`). Nothing published, no Colab, writes only in
this dir, v16 (HOLD) not included.

## What changed vs v15

1. **Decode attention GQA pair_fused** (perf-attention-next
   recipe): `attn_prefill_pair` adapted to a single token as
   new `attn_decode_pair` (183 lines incl. doc, extracted and
   transformed by `transform.py`, not hand-copied), dispatched
   from `attn_decode_simd` when `group == 2`; per-head loop
   unchanged as group!=2 fallback. Query heads 2kv/2kv+1 share
   each K/V load; per-head arithmetic order identical to v15
   (4-acc SIMD dot, scalar softmax, 8-acc weighted-V).
   `scalar_dot` (`--attn w`) pair-shared exactly as prefill
   (exact-order dot per head, K element shared). Fused divide:
   `probs[s] /= denom` pass deleted, `probs[s] / denom` /
   `probs_b[s] / denom_b` (same f32 division) splatted in the
   V loop. `attn_decode_simd` gains `scores_b`/`probs_b`
   params; caller already allocated both. No new allocation,
   no layout change, **no FMA** (`mul_add` absent, asserted).
   Prototype paired 1.193 ctx128 / 1.204 ctx512 / 1.169
   ctx2048 [VM t1], projected decode +1.7% at ctx~191.
2. **Think-token mask fix** (qa-thinkfix): `tok.think_start`/
   `tok.think_end` (151667/151668) threaded into
   `generatable`/`build_mask` alongside stops 151645/151643.
   No other special unmasked (im_start 151644 etc. stay masked).
3. Labelling only otherwise: header, usage, `v17 attn=` banner.

## Gates — all PASS

- **Simplify: PASS.** `build.log` zero `simplify` notes at all
  (incl. `attn_decode_pair`/`attn_decode_simd`/`generatable`).
- **Bit-identical vs v15: PASS** (`bash run_checks.sh` ->
  `check.txt`, CHECK PASS; volatile timing/rss/banner lines
  stripped, rest diffed vs same-named v15 logs):
  - Q1 Paris both modes x {simd, `--attn w --debug`}: text
    "The capital of France is **Paris**.", gen_sha
    `1b5d1aac0789`, w-debug checksum
    `-18227157389004.9257812500` — identical to v15.
  - pp128 gen128 `--attn w --debug` both modes: checksum
    `-1477719662488382.5000000000`, gen_sha `dec864eb86fb`
    identical; bench (simd) gen_sha **`6f9867799d6f`** single
    value across every bench round/contender below.
  - Tail13 both modes: checksum `-8442352725495.5458984375`,
    gen_sha `3a362b0f6531` identical.
- **Think regression: PASS.** Q3 JS vs TS `--think --gen 8`
  (`run_q3_think_gen8.txt`): gen
  `151667,198,32313,11,279,1196,374,10161`, first id 151667
  `<think>`. Q1 empty-think unchanged (above).

## Timings [VM t1] paired interleaved vs v15, order rotates

Sibling contention throughout (loadavg ~0.9–1.5, per-round in
bench logs). **Paired same-round ratio is the claim; absolutes
are phase-dependent.** Prefill is the control (untouched).

Main, pp128 gen128, 7 rounds, both modes, cpu3 (`bench.txt`,
loadavg 1.18->1.09):

| contender | pp tok/s median [range] | paired pp | dec tok/s median [range] | paired dec |
|---|---|---:|---|---:|
| v15rep | 59.62 [58.03–61.14] | 1.000 | 28.58 [27.94–29.91] | 1.000 |
| v17rep | 60.26 [58.97–60.87] | 1.002 | 29.96 [27.82–30.19] | **1.014** [0.996–1.062] |
| v15orig | 66.00 [60.82–67.11] | 1.000 | 28.91 [26.19–31.14] | 1.000 |
| v17orig | 61.86 [52.05–68.29] | 0.936 | 30.97 [29.18–31.74] | 1.071 [0.937–1.197] |

Orig paired dec 1.071 is **magnitude-untrusted** (its prefill
control is 0.936 — steal phase); direction only. Repack
prefill control 1.002 is clean.

Cross-checks (repack only):

| probe | paired pp (control) | paired dec | absolutes dec v15 -> v17 [VM t1] |
|---|---:|---:|---|
| pp128 gen128 cpu2, 7 rounds (`bench_cpu2.txt`) | 1.000 | 0.987 [0.962–1.064] | 28.68 -> 28.95 |
| pp128 gen256 cpu3, 5 rounds (`bench_probe256.txt`, gen_n=241 EOS, ctx->369) | 1.004 | 0.942 [0.937–1.023] | 29.05 -> 27.43 |
| pp128 gen256 cpu2, 5 rounds (`bench_probe256cpu2.txt`) | 1.014 | 1.022 [0.941–1.098] | 29.51 -> 29.58 |
| pp512 gen64 cpu3, 5 rounds (`bench_probe512.txt`) | 1.008 | 1.000 [0.934–1.062] | 26.00 -> 26.40 |

- **Pooled repack pp128 gen128 decode (cpu3+cpu2, n=14):
  paired median 1.013** — consistent with the +1.7%
  projection; per-bench noise is ±~2.5%, so neither 1.014
  nor 0.987 alone is the claim.
- gen256 cpu3 was bimodal (3/5 v17 runs uniformly ~+2 ms/step
  at every pos bucket with normal prefill; cpu2 rerun 1.022);
  pooled gen256 n=10 paired median ~1.006. Longer-ctx gain
  not yet pinned on this noisy VM.
- pp512 probe inconclusive by construction: EOS at gen 18
  (17 decode steps, ~0.64 s sample). gen_sha `d58d6e2e9553`
  single-valued; gen256 gen_sha `f4af38b3e0c9` single-valued.
- RSS unchanged: repack max 513,916 vs 513,848 KiB (pp128),
  orig 872,892 vs 872,876 KiB [VM t1].

## Verdict: SHIP v17 (both slices)

- Pair_fused: simplify PASS, bit-identical incl. `--attn w`
  checksum, pooled decode **+1.3% pp128 gen128 repack
  [VM t1]** (n=14), prefill control ~1.000, RSS flat. Zero
  precision risk (no FMA). Caveat: long-ctx decode gain
  unpinned (gen256 pooled ~1.006, pp512 EOS-short); rerun
  quiet / on 3450U AVX2 + NEON before trusting transfer.
- Think mask fix: gen[0]=151667 regression PASS, empty-think
  and pp128 trajectories bit-identical to v15.

## Reproduce

```bash
cd ~/workspace/llm-rattle-tier0/engine-v17
bash build.sh            # transform.py + unproved -O3 build -> build.log
bash run_checks.sh       # 8 v15-diff logs + Q3 think -> check.txt (CPU=3)
CPU=3 ROUNDS=7 GEN=128 PP=128 MODES=both python3 bench.py 2>&1 | tee bench.txt
CPU=2 ROUNDS=7 GEN=128 PP=128 MODES=rep LOGTAG=_cpu2 python3 bench.py > bench_cpu2.txt 2>&1
CPU=3 ROUNDS=5 GEN=64 PP=512 MODES=rep LOGTAG=_probe512 python3 bench.py 2>&1 | tee bench_probe512.txt
CPU=3 ROUNDS=5 GEN=256 PP=128 MODES=rep LOGTAG=_probe256 python3 bench.py > bench_probe256.txt 2>&1
CPU=2 ROUNDS=5 GEN=256 PP=128 MODES=rep LOGTAG=_probe256cpu2 python3 bench.py > bench_probe256cpu2.txt 2>&1
taskset -c 3 ./engine_v17 ~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf \
  --prompt "What is the capital of France?" --gen 32
```

Files: `transform.py`, `build.sh`/`build.log`, `engine.rt`,
`engine_v17` (ELF, only here), `run_checks.sh`, `check.py`/
`check.txt`, `bench.py`, `bench*.txt`, raw `run_*.txt` logs,
`ids_pp128.txt`, `ids_pp512.txt` (pp128 ids x4), `ids_q1.txt`.
