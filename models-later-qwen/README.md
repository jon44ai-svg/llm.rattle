# s442 — Later-Qwen identification + Qwen4 35B-A3B Q4_K_M download/validate

Jon lifted the model-download gate 2026-12-28 20:08 IST. This dir is
the write-up; model files live in `~/workspace/models/` (not in git).
Synthetic predecessors: s105–s115 (`archive/loader-qwen35/`,
`archive/loader-qwen4/`, `archive/arch-qwen38/DIFF.md`), all written
without reading a real later-Qwen GGUF. This row reads real files.

## Hypotheses

Written 2026-12-28 ~20:12 IST, BEFORE any model download (HF API
identification below was already done; no GGUF bytes fetched yet).
Machine: [VM], 127 GiB disk free, ~7.8 GiB RAM total.

- H1 (existence): Qwen3.5, Qwen3.8 and Qwen4 GGUFs all exist on HF
  today under the names in the identification table, incl. an exact
  `Qwen4-35B-A3B` Q4_K_M. Why: HF search + `?blobs=true` listings
  returned them with LFS sha256 oids; risk is a listing that 404s or
  is gated on resolve.
- H2 (Qwen4 size): the Qwen4-35B-A3B Q4_K_M total is ~33–36 GB, not
  the ~20 GB the row title assumed. Why: ggml-org split sums to
  32,897,838,496 B; the PLE/engram table (ple_embed_dim=2048,
  ngram vocab base 10,000,000) is ~11.5 GB on its own in the unsloth
  split. Pass line: downloaded byte count + sha256 match the LFS oid
  per shard.
- H3 (smallest variant): `unsloth/Qwen3.5-0.8B-GGUF`
  `Qwen3.5-0.8B-Q4_K_M.gguf` (532,517,120 B) is the smallest
  Q4_K_M-class later-Qwen file and downloads + sha256-verifies
  against LFS oid `bd258782…`. Why: ggml-org's 0.8B repo has no
  Q4_K_M (Q4_0/Q8_0/BF16 only); unsloth is the smallest exact
  Q4_K_M. (Qwen3.8 has no small dense variant: smallest is
  Qwen3.8-27B UD-Q4_K_M 16.6 GB; Flash-Next is ~110 GB-class.)
- H4 (arch strings): real GGUF headers say
  `general.architecture = "qwen35"` for Qwen3.5-0.8B and
  `"qwen4exp"` for Qwen4-35B-A3B, matching s106/s114 synthetic
  contracts; Qwen3.8-27B is qwen35-family (HF config
  `Qwen3_5ForConditionalGeneration`, output_gate_type swish) while
  Qwen3.8-Flash-Next is qwen4exp (config `Qwen4Exp…`), per
  `archive/arch-qwen38/DIFF.md` §0. Pass line: header metadata dump
  shows exactly those strings.
- H5 (geometry vs synthetic docs): Qwen3.5-0.8B header: 24 trunk
  layers (+1 nextn?), hidden 1024, vocab 248320, full_attention_interval
  4, rope theta 1e7, sections [11,11,10,0], tied embeddings.
  Qwen4-35B-A3B header: 40 trunk layers, hidden 2048, vocab 248320,
  experts 256 / used 8, expert ffn 512, hc_count 4, hc_lowrank 256,
  indexer heads 4 / dim 128 / budget(top_k) 2048 / compress 4,
  PLE on layer 2 (1-based config `ple_layer_ids:[2]` → 0-based 1 in
  GGUF per s109 §2c), ngram 3, heads_per_ngram 8, ple_dim 2048,
  untied output. Why: official `Qwen/Qwen3.5-0.8B` and
  `Qwen/Qwen4-35B-A3B` config.json (fetched pre-download). Any
  mismatch vs s106/s114 fences (quant types per tensor, merged vs
  separate forms, compress_ratios pattern, PLE key group) is a
  finding, recorded not loosened blind.
- H6 (ggml b13368 support): pinned ggml b13368 (commit 7b923e60a)
  loads Qwen3.5-0.8B Q4_K_M, answers Paris, and benches pp128/gen128
  [VM t1] in a plausible 0.8B band (pp 60–160, tg 25–70 tok/s;
  contended VM, absolutes direction-only). Why: qwen35 support
  predates b13368 in this timeline (ggml-org publishes Qwen3.5
  GGUFs); risk is arch added after b13368 → exact error recorded.
- H7 (shipped engine): `engine-v20-vnni` refuses both files with a
  named arch/metadata error (it is a Qwen3 engine: no gated-delta-net,
  no HC/QSA/PLE/MoE trunk). Pass line: exact stderr recorded; a
  silent wrong answer would fail this hypothesis badly.
- H8 (Qwen4 load safety): ggml load of the 33 GB Qwen4 file on this
  VM (7.8 GiB RAM) is NOT RAM-safe for generation; metadata/header
  validation only, plus at most a bounded mmap load attempt if
  MemAvailable at that moment makes it safe, under
  `flock /tmp/llm-rattle-bench.lock`. Why: active experts are A3B but
  PLE table + router + KV/indexer/recurrent state + page-cache
  thrash on 33 GB mmap with ~1–2 GiB available risks OOM-killing
  sibling workers (s167/s168/s648). Exact gate recorded either way.
- H9 (validators): s106 `qwen35_validate.py` and s114
  `qwen4_validate.py` run against the real headers; each either
  accepts or rejects naming the first fence a real quant breaks
  (s106 H5 / s114 H5 predicted type-fence risk: Q5_K/Q8_0/F16/F32
  small tensors). Either outcome is the finding; no fence loosened
  in this row.

Download choice rationale: smallest exact Q4_K_M later-Qwen
(Qwen3.5-0.8B, 0.53 GB) for load/QA/bench; Qwen4 from ggml-org
(split Q4_K_M, 32.90 GB total) over unsloth UD-Q4_K_M (35.18 GB,
UD recipe ≠ plain Q4_K_M) and lmstudio single-file (36.08 GB) —
ggml-org is the llama.cpp project's own conversion, plain Q4_K_M,
smallest total. Both fit 127 GiB free with >90 GiB to spare.

## Identification (HF API, 2026-12-28 ~20:10 IST, pre-download)

Searches: `Qwen3.5`, `Qwen3.8`, `Qwen4`, `Qwen3.5 GGUF`,
`Qwen3.8 GGUF`, `Qwen4 GGUF`, plus per-size searches; file lists via
`GET /api/models/<repo>?blobs=true` (LFS sha256 = `lfs.sha256`).
All three generations exist; none is fictional in this timeline.
Official base repos exist too: `Qwen/Qwen3.5-0.8B` (2026-03-02),
`Qwen/Qwen3.8-27B` (2026-11-07), `Qwen/Qwen3.8-Flash-Next`,
`Qwen/Qwen4-35B-A3B` (base of unsloth/ggml-org GGUF repos).

| generation | repo | file | bytes | sha256 (LFS oid) |
|---|---|---|---:|---|
| Qwen3.5 0.8B | unsloth/Qwen3.5-0.8B-GGUF | Qwen3.5-0.8B-Q4_K_M.gguf | 532,517,120 | bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517 |
| Qwen3.5 0.8B | ggml-org/Qwen3.5-0.8B-GGUF | Qwen3.5-0.8B-Q4_0.gguf (no Q4_K_M in repo) | 563,036,064 | 57d1997790d1744fba5b40a7317df71ea5e2acee28c47e78f0cce39c0703f8cf |
| Qwen3.5 2B | unsloth/Qwen3.5-2B-GGUF | Qwen3.5-2B-Q4_K_M.gguf | 1,280,835,840 | aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223 |
| Qwen3.5 4B | unsloth/Qwen3.5-4B-GGUF | Qwen3.5-4B-Q4_K_M.gguf | 2,740,937,888 | 00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4 |
| Qwen3.5 35B-A3B | unsloth/Qwen3.5-35B-A3B-GGUF | Qwen3.5-35B-A3B-Q4_K_M.gguf | 22,016,023,168 | 3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375 |
| Qwen3.8 27B | unsloth/Qwen3.8-27B-GGUF | Qwen3.8-27B-UD-Q4_K_M.gguf (UD only, no plain Q4_K_M) | 16,564,259,744 | 1bce504dfecd84153666928a41d8a66706f0158d3a317bc5196b72819d7dc529 |
| Qwen3.8 Flash-Next | unsloth/Qwen3.8-Flash-Next-GGUF | UD-Q4_K_XL split ×4 (no Q4_K_M) | ~110 GB total | (per-shard in API listing) |
| Qwen4 35B-A3B | ggml-org/Qwen4-35B-A3B-GGUF | Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf | 10,948,032 | 3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c |
| Qwen4 35B-A3B | ggml-org/Qwen4-35B-A3B-GGUF | Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf | 27,989,660,224 | 5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634 |
| Qwen4 35B-A3B | ggml-org/Qwen4-35B-A3B-GGUF | Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf | 4,897,230,240 | 70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7 |
| Qwen4 35B-A3B | unsloth/Qwen4-35B-A3B-GGUF | UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf | 23,664,328,800 + 11,520,258,240 | d37d1909… / 419b9385… |
| Qwen4 35B-A3B | lmstudio-community/Qwen4-35B-A3B-GGUF | Qwen4-35B-A3B-Q4_K_M.gguf (single file) | 36,078,191,840 | f471cd0986419792f35f7f8459f710490375c91eec7960a3a72bbde8fd50b88b |

Arch from official config.json (pre-download): Qwen3.5-0.8B
`Qwen3_5ForConditionalGeneration`, hybrid 18 linear + 6 full layers,
hidden 1024, heads 8/2, head_dim 256, vocab 248320, tied, mrope
[11,11,10] partial 0.25, theta 1e7, ctx 262144, MTP 1 layer.
Qwen3.8-27B same HF class (qwen35 family), 64 layers, hidden 5120,
output_gate_type swish. Qwen3.8-Flash-Next `Qwen4Exp…`, 48 layers,
hidden 2560, experts 512/10, hc 4/320, PLE layer [2], vocab 248320.
Qwen4-35B-A3B `Qwen4MoeForConditionalGeneration`, 40 layers
(30 linear + 10 full), hidden 2048, heads 16/2, head_dim 256,
experts 256/8, moe ffn 512, shared 512, hc 4/256, indexer
4 heads × 128, budget 2048, compress 4, PLE layer [2], ngram 3,
heads/ngram 8, ple_dim 2048, vocab 248320, untied, ctx 1048576,
output_gate sigmoid. Deltas vs s105–s115 synthetic docs: geometry
now concrete (above); structural claims (hybrid interval 4, HC
replacing norms, QSA indexer, PLE, sigmoid gates) all match the
official configs — header dump below is the real test.
