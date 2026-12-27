# engine-v17 vs llama.cpp: logits and greedy match (s78, s81, s82)

[Cloud 4-core] = Claude cloud machine, Intel Xeon @ 2.60 GHz, 4 vCPUs, 15 GB.
Never compare its numbers with [VM] or [Colab] ones.

## Setup

- Model: `Qwen3-0.6B-Q4_K_M.gguf`, sha256 `ac2d9771…524a` (release
  `rattle-compiler-qwen3-2026-12-27`).
- Engine: `engine-v17/engine.rt` (sha256 `5a2c35ff…`), unproved `-O3` build with
  the Open Rattle CI compiler `42eebc14…3106bf` at commit 01736db1 (`build.sh`,
  zero simplify notes), default flags: repack prefill, simd attention.
- llama.cpp: tag `b13368` (same as `bench-fair5`), CPU build, `-DGGML_NATIVE=ON`.
  `ref_greedy.cpp` links libllama, feeds the exact `prompt_ids` the engine
  printed, decodes one token at a time and prints the engine's `top5` / `gen`
  lines. Env `REF_FLASH=0/1`, `REF_KV_F32=1` switch its attention path.
- `compare.py ENGINE REF MODEL 32 4 cmp32.json`: 8 chat prompts (the 5 QA
  questions + 3 more), 32 greedy tokens, 4 threads. It also compares llama.cpp
  against itself (flash attention off + f32 KV vs its default) as the noise floor.

## Results (`cmp32.txt`, `cmp32.json`)

| | engine vs llama.cpp | llama.cpp alt vs llama.cpp |
|---|---:|---:|
| prompts matching to 32 tokens or EOS | 3 / 8 | 3 / 8 |
| greedy tokens matched before first divergence | 148 | 176 |
| median of per-prompt max \|Δlogit\| on shared top-5 ids | 1.00 | 0.91 |
| largest \|Δlogit\| | 1.91 | 1.39 |

- **s81 logits:** on every step before divergence the top-1 token agrees, the
  top-5 sets share 4.6–5.0 ids on average, and logit differences (around 1 on
  logits of 17–23) are of the same size as llama.cpp's own difference between
  two of its attention paths. No systematic offset.
- **s82 greedy:** exact on 3 of 8 prompts (France to EOS, JS vs TS 32/32,
  primes to EOS). The other 5 diverge at steps where llama.cpp's own top-2
  margin is 0.001–0.62. llama.cpp against itself also matches 3 of 8 and diverges
  at margins 0.25–0.47, so a 32-token exact match on every prompt is not a
  reachable gate between two correct implementations with different
  accumulation order; the right gate is "agree until a near-tie".
- **s78 norm placement:** llama.cpp `src/models/qwen3.cpp` (b13368) does
  pre-norm `attn_norm` (l.91), per-head `attn_q_norm`/`attn_k_norm` before RoPE
  (l.102–110), pre-norm `ffn_norm` (l.128) and `output_norm` (l.151), which is
  what `transformer/DESIGN.md` §2 specifies. A misplaced or missing norm
  (e.g. skipped QK-norm) would move logits far beyond the 1.0 noise above and
  break top-1 agreement on the first token; neither happens.

Reproduce: build `ref_greedy` against a llama.cpp b13368 build, then
`python3 -I llamacpp-ref/compare.py <engine_v17> <ref_greedy> <model> 32 4 out.json`
(about 90 s here).
