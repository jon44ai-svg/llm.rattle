# Colab e2e — engine-v19-kvauto-decode2 notebook (s672)

Closes s660 pending item. Route: colaboratory.googleapis.com MCP
proxy only (Jon 2026-12-28: "Use proxy to skip .google.com");
no google.com subdomains. Base main 375f6d1, shipped engine now
engine-v20-vnni, so notebook parameters ENGINE_DIR/ENGINE_BIN are
overridden to engine-v19-kvauto-decode2/engine_decode2 at execution
(recorded deviation; repo notebook unchanged, outputs cleared).

## Hypotheses

Written before any Colab run (rule 12).

- H1 completion [Colab t1]: all notebook code cells complete on a
  free CPU runtime; download/clone hashes verify. Why: same assets
  verified on VM/GH Actions; notebook is the maintained run path.
- H2 identity [Colab t1]: Paris QA correct; pp128/gen128 gen_sha
  f32 = 6f9867799d6f. Why: decode2 identity exact on VM (s457/s660),
  kernel-only transform, pinned compiler/model hashes.
- H3 speed [Colab t1]: pp128 and decode medians reported as
  measured, expected order 40-120 tok/s pp / 20-60 decode on free
  2-core CPU; no ggml ratio unless same-session interleaved (notebook
  default has no LLAMA_BENCH, so none quoted). Why: Colab CPU model
  unknown until env cell; absolutes not comparable to [VM t1].
- H4 build gate [Colab t1]: unproved -O3 build simplify notes <=1
  (decode2 allowance). Why: CI unproved job green on decode2.

## Results [Colab t1]

Runtime: CPU STANDARD eligible spec, Intel Xeon @2.20GHz,
2 vCPU (1 core/2 threads), 12 GiB RAM, AVX2/FMA, no VNNI.
Route googleapis MCP only; runtime left alive for Jon.
Notebook cloned llm.rattle main 375f6d1; ENGINE_DIR overridden
to decode2 (shipped now engine-v20-vnni).

- Cells 3/5/7/9 pass: params, env, compiler+model sha256 ok,
  clones at pinned commits.
- Cell 11 as written FAIL: assert zero simplify; actual 1 note
  (attn_head_prefill_simd_f16, decode2 allowance <=1). Adapted
  assert n<=1: built 866160 B in 6.9s.
- Cell 13 Paris PASS [Colab t1].
- Cell 15 bench 5 rounds: orig median pp128 32.51 / decode
  12.52 tok/s [Colab t1]; repack 28.04 / 12.82 [Colab t1];
  gen_sha 6f9867799d6f all 10 runs. No ggml, no ratio.
- Extra kv legs: f16 gen_sha 4a9dee8c4031 (31.24/12.31
  [Colab t1] single), auto 6f9867799d6f (32.70/12.50 single).
- Cell 17 as written FAIL: perf-roofline run.sh pins taskset
  -c 3, invalid on 2-vCPU runtime. Adapted pin cpu0: roofline
  checksum PASS (64KiB copy 70.65 GB/s [Colab t1]), dispatch
  avx2-maddubs checksums match, VNNI absent/skipped.
- Cells 19/22 skip by design (candidates off, proved off);
  cell 24 summary printed engine-only [Colab t1] table.

## Hypotheses checked

| # | Predicted | Measured | Verdict | What it changes |
|---|---|---|---|---|
| H1 | all cells complete, hashes verify | hashes/clones ok; cell11 zero-simplify assert and cell17 cpu3 pin fail as written, pass adapted (allowance/cpu0) | failed as written | notebook needs simplify-allowance + pin-to-available-cpu fixes for 2-vCPU Colab |
| H2 | Paris + gen_sha f32 6f9867799d6f | Paris PASS; f32/auto 6f9867799d6f, f16 4a9dee8c4031 [Colab t1] | held | s660 Colab identity closed |
| H3 | pp 40-120 / decode 20-60 [Colab t1], no ggml ratio | orig 32.51/12.52, repack 28.04/12.82 [Colab t1]; no ggml | failed (slower) | free Colab Xeon 2.20GHz 1-core HT, no VNNI; absolutes not comparable to [VM t1] |
| H4 | simplify notes <=1 | 1 note | held | allowance correct; notebook assert is the bug |
