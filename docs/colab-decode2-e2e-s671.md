# Colab e2e — engine-v19-kvauto-decode2 notebook (s671)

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

## Hypotheses checked

Pending run.
