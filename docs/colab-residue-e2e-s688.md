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

## Results

Pending run.

## Hypotheses checked

Pending.
