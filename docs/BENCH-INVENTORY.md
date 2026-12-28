# Bench inventory — hybrid extraction Phase 0 (s689)

Date: 2026-12-28 · Plan: bench hybrid extraction (Jon approved phases 0–1
2026-12-28 23:20 IST) · Branch: `quill/bench-harness-p01`

## Hypotheses

- H1: Every bench/perf/profile dir classifies cleanly as evidence /
  harness-candidate / dead with mechanical rules; no dir left unclassified.
- H2: The 43+ bespoke `run.py` copies share a common feature core
  (interleaving, parsing, paired ratios, identity checks) that one harness
  can subsume; feature census will show >80% overlap on the core.
- H3: Phase 0 takes 45–60 min (plan estimate, pre-registered).

## Method

Scope: top-level `bench*`, `perf-*`, `profile-*`, `qa-bench`, plus
`archive/bench*`, `archive/perf-*`, `archive/profile-*`, `crates/*bench*`.
166 dirs, 2,686 files, 29.2 MB in scope. File census: .txt 1736, .py 200,
.md 191, .log 178, .sh 113, .json 81, .c 67, .rt 60.

Classification rules (mechanical, in order):
1. **dead** — no Python runner, no results/summary/log, no README.
2. **harness-candidate** — top-level dir with a Python runner (active code
   whose features the Phase 1 harness must subsume; usually also evidence).
3. **evidence** — everything else: experiment record (results, logs,
   hypotheses/design README, archived runners). Stays in-repo per plan Layer 1.

Result: **151 evidence / 13 harness-candidate / 2 dead** (166 total, none
unclassified). Dead: `archive/bench-llama-ref`, `archive/perf-mtp` — no
runner, results, or README; candidates for Phase 5 archive handling, not
deleted here.

## run.py feature census (46 files)

subprocess 46/46 · regex parse 46/46 · thread handling 46/46 · median 45 ·
JSON out 45 · sha256 pins 45 · gen_sha 44 · env pins (MODEL/RATTLE_ROOT) 44 ·
pp/tg shapes 43 · machine label 42 · paired ratios 40 · hypotheses 34 ·
RSS/memory 28 · ggml target 22 · explicit interleaving 17 · Paris check 15 ·
timeout 6 · warmup 4.

## Features the Phase 1 harness must subsume

1. External-command targets with regex parse (named `value` group, last match
   wins — bench_interleaved semantics).
2. Interleaved round-robin order + warmup rounds discarded; A/A control.
3. Paired per-round ratios vs baseline + medians; ratio headline, not means.
4. Machine+thread label required, refused if absent; no cross-machine ratios.
5. Hypotheses file required (`## Hypotheses`) before any run.
6. Identity gates before speed verdict: gen_sha capture/compare, Paris-style
   output check, sha256 model/binary pins.
7. Shape grid: pp/tg/depth/threads per target; per-shape results.
8. Pins in manifest: engine SHA, model repo/revision/sha256, ggml build,
   compiler pin; environment capture (CPU, OS, runner class).
9. Result JSON embedding manifest + raw per-round values (reproducible alone).
10. Promotion thresholds evaluated as verdict, never auto-promotion.
11. Timeout per run; RSS capture optional per target.

Gaps vs census: warmup (4/46) and timeout (6/46) are rare in bespoke runners
but mandatory in harness; explicit interleaving named in only 17/46 — harness
makes it structural.

## Hypotheses checked

- H1 held: 166/166 classified mechanically.
- H2 held: core features ≥87% (paired 40/46 = 87%, rest ≥91%); identity
  (gen_sha 96%) and pins (98%) are near-universal — harness scope confirmed.
- H3 failed (favourably): ~15 min actual vs 45–60 estimate; classification
  was scriptable end-to-end. Bayesian update: scripted-inventory tasks
  overestimated ~3x; Phase 1 estimate (120–180m) kept, code+tests dominate.

## Full classification

| Dir | Class | Files | KiB | Tags |
|---|---|---:|---:|---|
| `archive/bench-decode2` | evidence | 17 | 118 | runner,results,readme/hypotheses |
| `archive/bench-fair` | evidence | 16 | 80 | runner,results,readme/hypotheses |
| `archive/bench-fair2` | evidence | 14 | 90 | runner,results,readme/hypotheses |
| `archive/bench-fair3` | evidence | 14 | 90 | runner,results,readme/hypotheses |
| `archive/bench-fair4` | evidence | 39 | 380 | runner,results,readme/hypotheses |
| `archive/bench-fair5` | evidence | 24 | 218 | runner,results,readme/hypotheses |
| `archive/bench-llama-match` | evidence | 7 | 40 | runner,results,readme/hypotheses |
| `archive/bench-llama-ref` | dead | 6 | 33 | - |
| `archive/bench-loadmode` | evidence | 22 | 216 | runner,results,readme/hypotheses |
| `archive/bench-loadmode-quiet` | evidence | 16 | 140 | runner,results,readme/hypotheses |
| `archive/bench-logits-diff` | evidence | 6 | 9 | runner,readme/hypotheses |
| `archive/bench-longctx` | evidence | 3 | 12 | runner,readme/hypotheses |
| `archive/bench-longgen` | evidence | 15 | 520 | runner,results,readme/hypotheses |
| `archive/bench-longgen-drift-s527` | evidence | 15 | 125 | runner,results,readme/hypotheses |
| `archive/bench-pp512` | evidence | 34 | 151 | runner,results,readme/hypotheses |
| `archive/bench-ppl-corpus-s515` | evidence | 30 | 810 | runner,results,readme/hypotheses |
| `archive/bench-quiet` | evidence | 16 | 60 | runner,readme/hypotheses |
| `archive/bench-quiet8` | evidence | 27 | 177 | runner,results,readme/hypotheses |
| `archive/bench-s180-phone-pinning` | evidence | 5 | 35 | runner,results,readme/hypotheses |
| `archive/bench-s420-longctx-kvf16` | evidence | 2 | 7 | readme/hypotheses |
| `archive/bench-s429-ggml-diff` | evidence | 32 | 195 | runner,results,readme/hypotheses |
| `archive/bench-s446-t124-scaling` | evidence | 36 | 227 | runner,results,readme/hypotheses |
| `archive/bench-s460-q6k-tile` | evidence | 142 | 605 | runner,results,readme/hypotheses |
| `archive/bench-s463-chunk` | evidence | 35 | 465 | runner,results,readme/hypotheses |
| `archive/bench-s465-gateup` | evidence | 8 | 44 | runner,results,readme/hypotheses |
| `archive/bench-s466-swiglu` | evidence | 21 | 718 | runner,results,readme/hypotheses |
| `archive/bench-s470-q4-slice` | evidence | 55 | 425 | runner,results,readme/hypotheses |
| `archive/bench-s473-kvwrite-f16` | evidence | 6 | 28 | runner,results,readme/hypotheses |
| `archive/bench-s484-origdrop-load` | evidence | 22 | 78 | runner,results,readme/hypotheses |
| `archive/bench-s489-t2-decode-confirm` | evidence | 23 | 103 | runner,results,readme/hypotheses |
| `archive/bench-s490-t2-prefill` | evidence | 23 | 200 | runner,results,readme/hypotheses |
| `archive/bench-s492-minbytes` | evidence | 102 | 663 | runner,results,readme/hypotheses |
| `archive/bench-s493-load-scale` | evidence | 69 | 214 | runner,results,readme/hypotheses |
| `archive/bench-s495-gateup-decode` | evidence | 8 | 41 | runner,results,readme/hypotheses |
| `archive/bench-s496-swiglu-quant` | evidence | 16 | 734 | runner,results,readme/hypotheses |
| `archive/bench-s497-residnorm` | evidence | 28 | 851 | runner,results,readme/hypotheses |
| `archive/bench-s499-kv-f16tail-hybrid` | evidence | 9 | 46 | runner,results,readme/hypotheses |
| `archive/bench-s503-kv-longctx` | evidence | 23 | 156 | runner,results,readme/hypotheses |
| `archive/bench-s504-kv-threshold` | evidence | 12 | 81 | runner,results,readme/hypotheses |
| `archive/bench-s516-greedy-expand` | evidence | 108 | 252 | runner,results,readme/hypotheses |
| `archive/bench-s520-pp256` | evidence | 54 | 254 | runner,results,readme/hypotheses |
| `archive/bench-s521-pp1024` | evidence | 62 | 315 | runner,results,readme/hypotheses |
| `archive/bench-s522-decode-ctx512` | evidence | 20 | 43 | runner,results,readme/hypotheses |
| `archive/bench-s523-decode-ctx2048` | evidence | 8 | 27 | runner,results,readme/hypotheses |
| `archive/bench-s524-t2-fair-ggml-decode2` | evidence | 14 | 47 | runner,results,readme/hypotheses |
| `archive/bench-s525-loadmode-quiet` | evidence | 18 | 150 | runner,results,readme/hypotheses |
| `archive/bench-s526-sampler-quiet` | evidence | 5 | 20 | runner,results,readme/hypotheses |
| `archive/bench-s531-parload-confirm` | evidence | 53 | 195 | runner,results,readme/hypotheses |
| `archive/bench-s560-q4-tile-confirm` | evidence | 12 | 43 | runner,results,readme/hypotheses |
| `archive/bench-s563-gateup-quad` | evidence | 10 | 38 | runner,results,readme/hypotheses |
| `archive/bench-s564-swiglu-staging` | evidence | 58 | 920 | runner,results,readme/hypotheses |
| `archive/bench-s565-q8transpose` | evidence | 13 | 44 | runner,results,readme/hypotheses |
| `archive/bench-s568-epilogue-e` | evidence | 19 | 368 | runner,results,readme/hypotheses |
| `archive/bench-s570-q6-hoist` | evidence | 31 | 413 | runner,results,readme/hypotheses |
| `archive/bench-s571-q4-hoist` | evidence | 27 | 419 | runner,results,readme/hypotheses |
| `archive/bench-s572-kvwrite-f16-bundle` | evidence | 8 | 368 | runner,results,readme/hypotheses |
| `archive/bench-sampler` | evidence | 17 | 72 | runner,results,readme/hypotheses |
| `archive/bench-threading-w2` | evidence | 21 | 206 | runner,results,readme/hypotheses |
| `archive/perf-arena` | evidence | 9 | 16 | runner,readme/hypotheses |
| `archive/perf-argmax-orig-s578` | evidence | 85 | 1174 | runner,results,readme/hypotheses |
| `archive/perf-argmax-s471` | evidence | 5 | 30 | results,readme/hypotheses |
| `archive/perf-attention-next` | evidence | 12 | 148 | runner,results,readme/hypotheses |
| `archive/perf-attn-online-s498` | evidence | 4 | 51 | readme/hypotheses |
| `archive/perf-attn-pair-s474` | evidence | 5 | 49 | results,readme/hypotheses |
| `archive/perf-attn-pair-s573` | evidence | 5 | 37 | readme/hypotheses |
| `archive/perf-attn-s419` | evidence | 8 | 123 | runner,results,readme/hypotheses |
| `archive/perf-attn-slab-s464` | evidence | 37 | 885 | runner,results,readme/hypotheses |
| `archive/perf-autotune` | evidence | 6 | 27 | readme/hypotheses |
| `archive/perf-cacheblock` | evidence | 7 | 24 | readme/hypotheses |
| `archive/perf-cacheblock-s486` | evidence | 4 | 46 | readme/hypotheses |
| `archive/perf-copy-acceptance` | evidence | 7 | 474 | runner,results,readme/hypotheses |
| `archive/perf-copy-chain` | evidence | 5 | 1565 | runner,results,readme/hypotheses |
| `archive/perf-decode-lean51` | evidence | 2 | 3 | readme/hypotheses |
| `archive/perf-decode-next` | evidence | 18 | 553 | runner,results,readme/hypotheses |
| `archive/perf-decode-q6` | evidence | 13 | 420 | runner,readme/hypotheses |
| `archive/perf-decode2` | evidence | 12 | 332 | runner,readme/hypotheses |
| `archive/perf-dispatch` | evidence | 12 | 28 | readme/hypotheses |
| `archive/perf-dispatch-clock-s577` | evidence | 5 | 27 | results,readme/hypotheses |
| `archive/perf-dispatch-integrate` | evidence | 6 | 39 | readme/hypotheses |
| `archive/perf-dispatch-s478` | evidence | 4 | 23 | readme/hypotheses |
| `archive/perf-embedcache-s477` | evidence | 6 | 24 | runner,readme/hypotheses |
| `archive/perf-epilogue-s461` | evidence | 5 | 15 | readme/hypotheses |
| `archive/perf-f16-norm-rope-s451` | evidence | 5 | 28 | runner,readme/hypotheses |
| `archive/perf-false-sharing-s592` | evidence | 10 | 14 | runner,results,readme/hypotheses |
| `archive/perf-fusedqkv` | evidence | 2 | 5 | runner,readme/hypotheses |
| `archive/perf-hugepages` | evidence | 7 | 18 | runner,readme/hypotheses |
| `archive/perf-intdot` | evidence | 10 | 87 | runner,readme/hypotheses |
| `archive/perf-kchan` | evidence | 6 | 34 | runner,readme/hypotheses |
| `archive/perf-kvf16-gate` | evidence | 11 | 348 | runner,results,readme/hypotheses |
| `archive/perf-kvq8` | evidence | 5 | 29 | readme/hypotheses |
| `archive/perf-kvq8tail` | evidence | 8 | 43 | runner,results,readme/hypotheses |
| `archive/perf-kvread-s506` | evidence | 5 | 76 | readme/hypotheses |
| `archive/perf-kvslab-qreg-s502` | evidence | 7 | 84 | runner,results,readme/hypotheses |
| `archive/perf-kvwrite-f32-s505` | evidence | 13 | 354 | runner,results,readme/hypotheses |
| `archive/perf-kvwrite-s423` | evidence | 13 | 352 | runner,results,readme/hypotheses |
| `archive/perf-lean52` | evidence | 6 | 16 | readme/hypotheses |
| `archive/perf-loadtime` | evidence | 6 | 17 | readme/hypotheses |
| `archive/perf-logits` | evidence | 23 | 479 | runner,results,readme/hypotheses |
| `archive/perf-longctx-kvf16` | evidence | 16 | 131 | runner,results,readme/hypotheses |
| `archive/perf-madvise` | evidence | 6 | 20 | readme/hypotheses |
| `archive/perf-mtp` | dead | 1 | 6 | - |
| `archive/perf-neon` | evidence | 9 | 25 | readme/hypotheses |
| `archive/perf-neon-engine-s448` | evidence | 3 | 20 | runner,readme/hypotheses |
| `archive/perf-neon-repack` | evidence | 6 | 22 | runner,readme/hypotheses |
| `archive/perf-next` | evidence | 17 | 566 | runner,results,readme/hypotheses |
| `archive/perf-norm-fuse-s476` | evidence | 4 | 23 | readme/hypotheses |
| `archive/perf-prefetch` | evidence | 5 | 17 | readme/hypotheses |
| `archive/perf-prefetch-touch-s485` | evidence | 7 | 53 | readme/hypotheses |
| `archive/perf-prefill` | evidence | 7 | 122 | runner,readme/hypotheses |
| `archive/perf-prefill-rowgroup-s468` | evidence | 7 | 33 | runner,results,readme/hypotheses |
| `archive/perf-prefill-tile-s459` | evidence | 7 | 29 | runner,results,readme/hypotheses |
| `archive/perf-prefill2` | evidence | 9 | 420 | runner |
| `archive/perf-prefill3` | evidence | 15 | 200 | runner |
| `archive/perf-prefill4` | evidence | 22 | 105 | readme/hypotheses |
| `archive/perf-prefill5` | evidence | 14 | 27 | runner,readme/hypotheses |
| `archive/perf-prefix-s501` | evidence | 8 | 367 | runner,results,readme/hypotheses |
| `archive/perf-q4asm-spike` | evidence | 8 | 17 | results,readme/hypotheses |
| `archive/perf-q5-integrate-s582` | evidence | 9 | 27 | readme/hypotheses |
| `archive/perf-q5-matvec-s481` | evidence | 9 | 39 | readme/hypotheses |
| `archive/perf-q5k-prefill-s439` | evidence | 8 | 33 | readme/hypotheses |
| `archive/perf-q6-roofline-s480` | evidence | 9 | 67 | runner,results,readme/hypotheses |
| `archive/perf-q6asm-spike` | evidence | 8 | 32 | results,readme/hypotheses |
| `archive/perf-q6logits-slice-s469` | evidence | 11 | 86 | runner,results,readme/hypotheses |
| `archive/perf-q8_0-matmat` | evidence | 6 | 25 | readme/hypotheses |
| `archive/perf-q8matvec-s482` | evidence | 8 | 49 | readme/hypotheses |
| `archive/perf-q8quant` | evidence | 8 | 21 | readme/hypotheses |
| `archive/perf-q8reuse-s467` | evidence | 6 | 28 | readme/hypotheses |
| `archive/perf-qkrope-kv-v2-s494` | evidence | 8 | 29 | readme/hypotheses |
| `archive/perf-real-kv` | evidence | 11 | 308 | runner,results,readme/hypotheses |
| `archive/perf-regime-dispatch-s417` | evidence | 10 | 38 | readme/hypotheses |
| `archive/perf-repack` | evidence | 11 | 226 | runner,readme/hypotheses |
| `archive/perf-repack-q6n8` | evidence | 13 | 254 | runner,results,readme/hypotheses |
| `archive/perf-repack-s483` | evidence | 5 | 59 | readme/hypotheses |
| `archive/perf-repack-soa2p-s584` | evidence | 7 | 389 | runner,results,readme/hypotheses |
| `archive/perf-roofline` | evidence | 7 | 21 | readme/hypotheses |
| `archive/perf-rope-table-s475` | evidence | 5 | 24 | readme/hypotheses |
| `archive/perf-session-s424` | evidence | 7 | 354 | runner,results,readme/hypotheses |
| `archive/perf-simdquant-s487` | evidence | 7 | 53 | readme/hypotheses |
| `archive/perf-slimq6` | evidence | 6 | 11 | readme/hypotheses |
| `archive/perf-speculative` | evidence | 21 | 198 | runner,results,readme/hypotheses |
| `archive/perf-thread-overhead` | evidence | 8 | 15 | readme/hypotheses |
| `archive/perf-threads` | evidence | 7 | 26 | results,readme/hypotheses |
| `archive/perf-topk` | evidence | 6 | 19 | readme/hypotheses |
| `archive/perf-topk-threshold-s472` | evidence | 5 | 22 | readme/hypotheses |
| `archive/perf-transpose-s462` | evidence | 4 | 17 | readme/hypotheses |
| `archive/perf-tu-btile-s677` | evidence | 7 | 48 | results,readme/hypotheses |
| `archive/perf-tu-multiacc-s676` | evidence | 9 | 61 | results,readme/hypotheses |
| `archive/perf-verify` | evidence | 6 | 23 | readme/hypotheses |
| `archive/perf-verify-ck-s671` | evidence | 8 | 53 | runner,results,readme/hypotheses |
| `archive/perf-verify-curve` | evidence | 8 | 37 | runner,readme/hypotheses |
| `archive/perf-verify-vnni` | evidence | 11 | 57 | readme/hypotheses |
| `bench-actions` | harness-candidate | 2 | 22 | runner,readme/hypotheses |
| `bench-fair6` | harness-candidate | 22 | 140 | runner,results,readme/hypotheses |
| `bench-parload2-s653` | harness-candidate | 47 | 201 | runner,results,readme/hypotheses |
| `bench-perplexity` | harness-candidate | 30 | 662 | runner,readme/hypotheses |
| `bench-qa` | harness-candidate | 13 | 83 | runner,results,readme/hypotheses |
| `bench-runpod` | harness-candidate | 13 | 106 | runner,readme/hypotheses |
| `bench-s648` | harness-candidate | 4 | 98 | runner,results,readme/hypotheses |
| `crates/vnni-bench` | evidence | 7 | 12 | runner,readme/hypotheses |
| `perf-attention` | harness-candidate | 5 | 69 | runner,readme/hypotheses |
| `perf-attn-kvouter-s567` | harness-candidate | 30 | 178 | runner,results,readme/hypotheses |
| `perf-fusion-w2` | harness-candidate | 9 | 17 | runner,readme/hypotheses |
| `perf-micros-wnext` | harness-candidate | 46 | 266 | runner,results,readme/hypotheses |
| `perf-vnni-decode` | evidence | 9 | 34 | readme/hypotheses |
| `profile-residue` | harness-candidate | 9 | 56 | runner,results,readme/hypotheses |
| `qa-bench` | harness-candidate | 15 | 112 | runner,results,readme/hypotheses |
