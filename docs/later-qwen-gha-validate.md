# s442/s683 — Qwen4 + Qwen3.8 header validation on GitHub Actions

Jon 2026-12-29 00:37 IST: "Keep paused — validate Qwen4 + Qwen3.8 on
GitHub Actions instead" (VM HF downloads spam permission cards; card
offers only Allow once / Always allow / Deny; specific-model approval,
no blanket HF grant). VM downloads stay paused (Qwen4 bitmaps shard2
5459/6674, shard3 576/1168; Qwen3.8 queue hook disabled).

Method: `workflow_dispatch` workflow
`.github/workflows/validate-later-qwen.yml` runs
`tools/gguf_header_range.py` on ubuntu-latest. For each pinned
manifest entry it range-fetches only the header prefix (64 MiB
initial, doubling to 512 MiB cap only if the header needs more),
parses GGUF KV metadata + tensor-info table in memory, and uploads
JSON + markdown artifact. No full-file download (runner disk ~14 GB;
files 16.6–32.9 GB).

Manifests (Jon-approved, pinned):
- Qwen4 `ggml-org/Qwen4-35B-A3B-GGUF@3491e7cd…` shards 1/2/3
  Q4_K_M (10,948,032 / 27,989,660,224 / 4,897,230,240 B).
- Qwen3.8 `unsloth/Qwen3.8-27B-GGUF@4af51b35…`
  `Qwen3.8-27B-UD-Q4_K_M.gguf` (16,564,259,744 B).

## Hypotheses

Pre-registered before the workflow run (CLAUDE rule 12):

- H1 (Qwen4 arch): shard1 header says
  `general.architecture=qwen4exp`, block_count 40, hidden 2048,
  expert_count 256 / used 8, split.count 3, split.tensors.count 882,
  untied output — matching s442 local header identification.
  Pass: exact match on those keys from the runner-fetched bytes.
- H2 (Qwen4 tensor table): shards 2+3 headers together list 882
  tensors, type histogram F32 324 / Q8_0 304 / BF16 133 / Q4_K 120 /
  IQ4_NL 1, incl. `per_layer_token_embd.weight` [128,160003584]
  IQ4_NL. Pass: counts match s442 inventory.
- H3 (Qwen3.8 arch): header arch is qwen35-family (config class
  Qwen3_5), NOT qwen4exp; geometry ~64 layers, hidden 5120.
  Pass/fail is the arch string + geometry as fetched; either string
  is a finding, recorded not assumed.
- H4 (range sufficiency): each header parses within the 512 MiB cap
  (expected: shard1 ~11 MB, others tens of MB for tokenizer KV).
  Pass: all four entries parse, fetched_bytes reported.
- H5 (scope honesty): this proves metadata/arch/tensor-table only.
  It does NOT prove full-file sha256, loadability, or generation;
  s442/s683 close only for the metadata scope, full-sha/load
  follow-ups filed if still wanted (s684 already covers Qwen4 load
  after sha verify).

## Hypotheses checked

(Pending workflow run — fill from artifact + run URL.)
