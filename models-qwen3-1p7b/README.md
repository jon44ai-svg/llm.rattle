# s167 — Qwen3-1.7B Q4_K_M download+validate+QA+bench

Branch `quill/s167-qwen3-1p7b` from `origin/main` `2a18c92`.
Shipped engine under test: `engine-v20-vnni`
(gen_sha f32 `6f9867799d6f` on Qwen3-0.6B, Jon promoted
2026-12-28). Jon lifted the model-download gate
2026-12-28 20:08 IST. Model file is NOT committed
(`~/workspace/models/Qwen3-1.7B-Q4_K_M.gguf`, VM-local).

## Hypotheses

Written 2026-12-28 ~20:11 IST, BEFORE download or bench.
Never edited after results exist (rule 12).

- H1 pin: HF API
  `https://huggingface.co/api/models/unsloth/Qwen3-1.7B-GGUF?blobs=true`
  lists `Qwen3-1.7B-Q4_K_M.gguf` with LFS oid (sha256)
  `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897`
  and size 1,107,409,472 B (pin handed to this lane;
  verify against HF before trusting it), and the
  downloaded file's sha256/size match exactly. Why:
  s69 pin was recorded earlier; LFS oid is the content
  hash, so a mismatch means wrong/stale pin or corrupt
  download, not a model difference.
- H2 arch metadata: GGUF `general.architecture=qwen3`,
  embedding_length=2048, block_count=28,
  feed_forward_length=6144, attention.head_count=16,
  head_count_kv=8, key_length=value_length=128,
  rope.dimension_count=128, context_length=40960,
  vocab (token_embd.weight dims[1])=151936, tied
  embeddings (no `output.weight`), tokenizer gpt2/qwen2.
  Why: published Qwen3-1.7B config; 0.6B is
  1024/28/3072/16/8/128 tied, 1.7B widens h/ffn only.
  Any deviation is recorded verbatim, not assumed away.
- H3 engine load/QA: shipped `engine-v20-vnni` loads
  the 1.7B file unmodified and answers Paris correctly
  (default prompt, `--vnni auto`), because
  `validate_qwen3` is metadata-driven (h/layers/ffn/
  heads/d from GGUF keys, tied-embeddings comment
  already names 1.7B) with no hardcoded 0.6B dims.
  Pass = exit 0 + "Paris" in output; fail = exact
  loader error recorded, no silent patch. Risk named
  in advance: VNNI TU shape assumptions (rows/cols
  multiples) or RAM (1.1 GB file, TU layout unpacked
  u8; VM 7.8 GiB, siblings running) may block auto
  mode even if `--vnni off` loads.
- H4 speed [VM t1]: pp128 median 18–30 tok/s and
  decode (gen128) median 9–15 tok/s for shipped
  engine `--vnni auto`, taskset-pinned, interleaved
  same-session vs ggml. Why: 0.6B contended-VM
  reference ~65 pp / ~30 decode (bench-fair6 kvauto;
  v20 auto pp higher on quiet/Actions, lower under
  steal); 1.7B is ~2.8x params and ~2.3x file bytes,
  so bandwidth/compute scaling puts pp ~65/2.8≈23,
  decode ~30/2.8≈11, widened for contention
  (siblings s168/s442/s648 running, absolutes may be
  steal-affected; paired ratios are the quotable
  claim).
- H5 ggml ratio [VM t1]: paired engine/ggml
  (llama-bench b13368, `-p128 -n128 -t1 -ngl0`,
  same session, interleaved, 3–5 rounds) pp ratio
  0.55–0.95 and decode ratio 0.60–1.00. Why: 0.6B
  paired A/C was 0.538 pp / 0.773 decode for kvauto
  (bench-fair6) and v20 VNNI prefill roughly doubled
  pp on Actions (vnni/ggml pp 0.86/0.67 across two
  runs, decode 0.65/1.10 — runner variance); wider
  1.7B tensors (h=2048, ffn=6144) amortise TU
  overhead better than 0.6B but ggml also scales, so
  no north-star (>1.0 both) claim is expected.
- H6 memory [VM]: engine peak RSS with `--vnni auto`
  roughly 1.6–2.6 GB (0.6B auto RSS ~0.66 GB for
  648 MB TU layout; 1.7B TU layout scales with
  quantized weight count ~2.3–2.8x, plus KV/acts at
  h=2048). Bench only starts a timed section when
  MemAvailable > 2.5 GiB; if that never holds, bench
  is reported blocked/contended, not forced.

## Method (planned)

1. HF API pin re-verify, then `curl -L -C -` resumable
   download to `~/workspace/models/`, sha256+size.
2. GGUF metadata dump (python `gguf` if available,
   else header parse / llama.cpp tools), tensor type
   census.
3. Build shipped engine per `engine-v20-vnni/build.sh`
   (pinned compiler), Paris QA `--vnni auto` (and
   `off` if auto fails, to isolate TU vs loader).
4. Bench pp128/gen128 [VM t1] interleaved engine vs
   ggml b13368, 3–5 rounds, `flock
   /tmp/llm-rattle-bench.lock` around timed sections,
   MemAvailable check before engine bench, outputs to
   files in this dir + tail. Engine gen ids from
   `ids_pp128.txt` (same prompt ids as 0.6B gates).
5. If engine cannot load: exact blocker, ggml-only
   numbers labelled, identity-safe loader fix only if
   0.6B gen_sha regression passes, else gated
   follow-up row. Notebook rule 11 checked (model/
   bench method change?) before closing.
