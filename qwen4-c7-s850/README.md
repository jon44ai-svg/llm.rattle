# Qwen4 tier C7 — 3450U target prep (s850, local only)

Plan: `docs/qwen4-tier-c5-c10-plan.md` C7. This dir is the prep
package; **the bench itself is Jon's run on his PC** (Ryzen 5 3450U
4C/8T, AVX2, no VNNI/AVX-512, 16 GB, Windows/WSL2). No pod spend,
no Jon numbers claimed here, shipped engine untouched, foreign-C
not taken. Board s850 ends **blocked awaiting Jon-run**.

## Hypotheses

Written before running local experiments (CLAUDE rule 12). Local
legs only; Jon-run hypotheses are pre-registered below for his run.

- H-C7.1 sizing: at RSS cap 12 GiB, resident 2.71 GB (head incl)
  leaves shelf ~9.1 GiB at bench cap 256 tok (f≈0.54 of the
  18.12 GB expert pool), ~7.7 GiB at 8k ctx, ~3.5 GiB at 32k —
  because candidate state is f32 for all 40 layers
  (184,320 B/tok), not the C6 ideal (26,880 B/tok, KV f16 +
  indexer, full layers only: 0.266/0.882/3.343 GiB @8k/32k/128k).
  128k does not fit 16 GB under actual state (22.6 GiB alone).
  Falsifier: make_state shapes differ from the formula.
- H-C7.2 RSS cap: `--rss-cap-bytes` rejects pre-load with named
  `rss-cap-exceeded` (estimate = resident + shelf cap + state +
  256 MiB slack) and `rss-cap-invalid` for 0/bad; no flag =
  byte-identical behaviour. Falsifier: reject after resident load,
  or gen ids change with a generous cap.
- H-C7.3 package dry-run: `jon_run.py --dry-run` (stubs) walks
  preflight→model→build→plan→Paris→bench→export and emits
  `c7-3450u-log/1` summary + tarball Quill can parse. Falsifier:
  any parser/schema step fails on stub protocol shapes (bench
  JSON field names checked against engine source).
- H-C7.4 (Jon-run, pre-registered, NOT run here): Paris gen ids
  == pod verdict `[760,6511,314,9338,369,11751,13,248046]` at
  [3450U t4] shelf 8 GiB; peak RSS ≤ 12 GiB cap (estimate
  10.9 GiB); pp128/tg32 paired ratio vs ggml same machine t4/t1
  unknown direction (EPYC ratio does not transfer; plan guess
  decode 1–3 tok/s shelf-bound, kill/park < 0.5 tok/s);
  A/A IQR/median reported, >3% = inconclusive per harness rule.

## Deliverables

- `sizing.py` — shelf/KV calculator (ideal vs actual state, shelf
  options 4/6/8/9 GiB, ctx 256/512/8k/32k/128k, miss-traffic
  crude estimate). `python3 sizing.py [--ctx N --shelf-gib S]`.
- `model-manifest.json` — pinned HF rev + 3 shards size/sha256
  (the manifest Jon approved 2026-12-31, verified VM + pod).
- `jon_run.py` — stepped Jon-run orchestrator (below).
- `check_c7.py` — CI gate (synthetic): sizing vs C6 numbers,
  manifest, dry-run export, named rejects in candidate source.
- Candidate: `--rss-cap-bytes N` in `engine-qwen4/engine_qwen4.rt`
  (pre-load named reject; `--plan` + cap prints `rss-estimate`).

## Sizing verdict (16 GB, RSS cap 12 GiB)

| cap tokens | ideal state | actual state | max shelf | f of pool |
|---|---|---|---|---|
| 256 (bench) | 0.07 GiB | 0.13 GiB | 9.1 GiB | 0.54 |
| 8,192 | 0.266 GiB | 1.49 GiB | 7.74 GiB | 0.46 |
| 32,768 | 0.882 GiB | 5.71 GiB | 3.52 GiB | 0.21 |
| 131,072 | 3.343 GiB | 22.58 GiB | — | does not fit |

Recommended: bench/Paris shelf **8 GiB** (RSS est 10.9 GiB),
8k shelf 7 GiB, 32k shelf 3 GiB only — park any 32k/128k claim
until state compaction (full-layers-only + f16 KV; follow-up row
candidate, not added: board todo >100). AVX2 audit: candidate
SIMD is Rattle `std::simd` f32x8 (AVX2 width), no CPUID/VNNI/
AVX-512 path in source; compiler target flags unverified — if
Paris dies SIGILL on the 3450U, record it and retry `--simd off`
(labelled), that itself is a C7 finding. WSL2 default memory cap
is 50% RAM (8 GiB) — below the RSS cap; preflight rejects with
the `.wslconfig` fix. Model on WSL ext4, not `/mnt/c`.

## Jon steps (WSL2 Ubuntu, ~10 min hands-on)

```sh
# 0. Windows: %UserProfile%\.wslconfig  ->  [wsl2]\nmemory=12GB\nswap=0
#    then: wsl --shutdown   (close other Windows apps before bench)
# 1. In WSL:
git clone https://github.com/jon44ai-svg/llm.rattle ~/llm.rattle
cd ~/llm.rattle
python3 qwen4-c7-s850/sizing.py            # sanity: table above
# 2a. Model already on PC? copy 3 shards to ~/models (USB/LAN), then:
python3 qwen4-c7-s850/jon_run.py
# 2b. Or download 32.9 GB pinned rev (100 Mbps≈44 min, 500≈9 min):
python3 qwen4-c7-s850/jon_run.py --download-model
# 3. Optional MMLU letter subset (adds ~15-40 min wall):
python3 qwen4-c7-s850/jon_run.py --mmlu 25
# 4. Send back the printed ~/c7-3450u-log.tar.gz
```

Steps inside jon_run: preflight → model sha256 → vendored
OpenRattle f7dca19 build + ggml b13368 (sha-pinned) → `--plan`
RSS gate → Paris t4 → pp128/tg32 ×5 rounds t4,t1 interleaved vs
llama-bench (order alternates; A/A spread in summary) → optional
MMLU. Heartbeat every 10 s, peak RSS sampled, summary written
incrementally (kill-safe; rerun resumes model/build/MMLU freeze).
Expected wall excl. model download: build 2–5 min, Paris 2–8 min,
bench 20–60 min (shelf-bound, wide range honest), total
~30–75 min. Kill criteria: MemAvailable collapse / swap thrash /
no progress 10 min → Ctrl-C, send partial tarball, labelled.

Log export `c7-3450u-log/1`: `summary.json` (preflight cpu/flags/
RAM, shard sha, plan+rss-estimate, Paris gen ids+peak RSS, bench
units+medians+ratios+A/A, optional MMLU paired letter accuracy)
+ raw logs. Quill parses summary.json; ratios only from Jon's
file, labelled [3450U t4/t1].

## Hypotheses checked (local legs)

Evidence: `results.txt` [VM EPYC-9D64 t1 contended, synthetic].

- H-C7.1 HELD [accounting]: sizing reproduces C6 ideal
  0.266/0.882/3.343 GiB exact; actual-state formula matches
  make_state shapes; max shelf 9.1/7.74/3.52 GiB @256/8k/32k,
  128k no-fit. State compaction is the 32k+ lever, not shelf.
- H-C7.2 HELD [VM synthetic fixture, vendored f7dca19 build]:
  cap 1000 → `rss-cap-exceeded` pre-load rc=1 (also under
  `--plan`); cap 0 → `rss-cap-invalid`; generous cap and no-flag
  gen ids identical. Estimate line prints full breakdown.
- H-C7.3 HELD [VM dry-run]: stubs walk all steps, Paris exact,
  4 bench units, ratio/A/A computed, tarball + schema valid;
  `check_c7.py` 22/22 PASS (CI python job).
- H-C7.4 NOT RUN — Jon's machine, pre-registered above.

## Parked: Jon-run leg (needs Jon, ~10 min hands-on + 30–75 min wall)

Gate when run: Paris ids == pod verdict, RSS ≤ cap, paired
pp128/tg32 [3450U t4/t1] with A/A, optional MMLU-25 letter
accuracy candidate vs ggml. Kill/park: decode < 0.5 tok/s →
park 3450U resident claim, C8 smaller quant first (plan C7).
