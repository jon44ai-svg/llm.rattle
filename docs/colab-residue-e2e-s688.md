# Colab e2e — engine-v20-residue notebook (s688)

Jon go-ahead 2026-12-28 22:56 IST (after execution-risk notice):
run the residue notebook flow on a fresh free Colab CPU runtime.
Route: colaboratory.googleapis.com MCP only; no google.com
subdomains. Base main 8862979; shipped engine-v20-residue
(PR #366); notebook defaults ENGINE_DIR=engine-v20-residue,
ENGINE_BIN=engine_residue, EXPECTED_GEN_SHA=6f9867799d6f —
no parameter override needed (unlike s672 decode2).

## Hypotheses

Written before any Colab run (rule 12).

- H1 completion [Colab t1]: notebook code cells complete on a
  free CPU runtime; compiler/model hashes verify; clone at
  main. Known deviations from s672, adapted + recorded:
  cell 11 zero-`simplify` assert (allowance n<=1 if a note
  appears), cell 17 perf-roofline `taskset -c 3` pin invalid
  on 2 vCPU (adapt to an available cpu). Why: same assets
  verified on VM/GH Actions; notebook is maintained run path.
- H2 identity [Colab t1]: Paris QA correct; pp128/gen128
  gen_sha f32 = 6f9867799d6f; extra kv legs f16 =
  4a9dee8c4031, auto = 6f9867799d6f. Why: residue bitwise
  == v20 (s685 KL 0.0), identity ALL PASS at promotion
  (s687), pinned compiler/model hashes.
- H3 speed [Colab t1]: pp128/decode medians same order as
  s672 decode2 orig 32.51 pp / 12.52 decode tok/s [Colab t1]
  on a different free-runtime instance; expected pp
  25-45, decode 10-16 tok/s; residue-vs-decode2 delta NOT
  claimed (different instance, no same-session pairing);
  no ggml ratio (notebook default has no LLAMA_BENCH).
  Why: free Colab CPU ~2.2GHz Xeon 1-core HT class in s672;
  absolutes not comparable to [VM t1] or [GH Actions t1].

## Results [Colab t1]

Runtime: CPU STANDARD, Intel Xeon @2.20GHz, 2 vCPU
(1 core/2 threads), 12 GiB RAM, AVX2/FMA, no VNNI.
Route googleapis MCP only; runtime left alive for Jon
(session s688-residue, state /content/llm-rattle-bench).
Notebook cloned llm.rattle main 8862979; shipped defaults
used, no parameter override.

- Cells 3/5/7/9 pass: params residue, env, compiler+model
  sha256 ok, clones llm.rattle 8862979 / openrattle
  01736db1 pinned.
- Cell 11 as written FAIL (new, worse than s672): plain
  `rattle build --unproved` cannot link residue —
  `engine_residue::vnni_decode_supported` calls a function
  no object defines (foreign-C VNNI TUs). Notebook build
  cell was synced for pointers (s687) but not for the
  foreign-TU link. Adapted: engine's own build.sh
  (OPENRATTLE_ROOT/OUT set, bodies/object + cc TUs +
  link --image): built 1,094,960 B in 35.3s, 3 simplify
  notes (attn_head_prefill_simd_f16,
  attn_head_prefill_simd, quantize_block_scalar).
- Cell 13 Paris PASS [Colab t1].
- Cell 15 bench 5 rounds: orig median pp128 21.62 /
  decode 12.59 tok/s [Colab t1]; repack 27.98 / 12.07
  [Colab t1]; gen_sha 6f9867799d6f all 10 runs.
  No ggml, no ratio.
- Extra kv legs (single): f16 gen_sha 4a9dee8c4031
  (25.84/11.62 [Colab t1]), auto 6f9867799d6f
  (20.37/12.83 [Colab t1]).
- Cell 17: perf-roofline cpu0-adapted t1 leg checksum
  PASS (64KiB copy 56.85 GB/s [Colab t1]); t2 leg fails
  affinity (needs 2 CPUs in mask) as written/adapted.
  perf-dispatch avx2-maddubs checksums match, VNNI
  absent/skipped.
- Cells 19/22 skip by design; cell 24 summary printed
  engine-only [Colab t1] table.

## Hypotheses checked

| # | Predicted | Measured | Verdict | What it changes |
|---|---|---|---|---|
| H1 | cells complete, hashes verify, cell11/17 adapted | hashes/clones ok; cell11 fails as written (foreign-TU link), passes via engine build.sh; cell17 t1 pass adapted, t2 affinity fail | failed as written | notebook build cell fixed in this PR to use engine build.sh when present (same commands as adapted run; cell itself not re-run on Colab); roofline t2 leg needs 2-vCPU guard |
| H2 | Paris + gen_sha f32 6f9867799d6f, f16 4a9dee8c4031, auto 6f9867799d6f | Paris PASS; all three exact [Colab t1] | held | shipped residue identity confirmed on Colab |
| H3 | pp 25-45 / decode 10-16 [Colab t1], no ggml ratio, no delta vs s672 | orig 21.62/12.59, repack 27.98/12.07 [Colab t1]; decode in range, orig pp below range; no ggml | half-failed (orig pp slow) | different instance + no-VNNI portable path; absolutes not comparable to s672/[VM t1]; no residue-vs-decode2 claim |
