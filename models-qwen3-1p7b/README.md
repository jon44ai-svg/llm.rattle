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

## Results (2026-12-28 ~20:30 IST)

Evidence files in this dir: `metadata.txt`,
`paris-auto.log`, `bench.log`, `ids-off.log`,
`build.log`; scripts `dump_gguf.py`, `bench_s167.py`.

- Download: HF API (repo sha
  `d7f544eead698dbd1f15126ef60b45a1e1933222`) LFS oid
  and size matched the handed pin exactly before
  download. First curl closed 5,346,814 B short
  (transfer-closed); resumable `-C -` completed it.
  Final `~/workspace/models/Qwen3-1.7B-Q4_K_M.gguf`
  = 1,107,409,472 B, sha256
  `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897`
  (exact match). Disk after: 124G free / 150G (18%).
- Metadata (GGUF v3, 310 tensors, 32 KV): qwen3,
  H=2048 L=28 NQ=16 NKV=8 D=128 (key=value=128)
  I=6144 ctx=40960 vocab=151936 tied (no
  `output.weight`; 310 = 2 + 28x11), rope freq_base
  1e6, eps 1e-6, tokenizer gpt2/qwen2, eos=151645,
  no bos id, no `rope.dimension_count` key (engine
  treats absent as =D). Census: F32 113 / Q4_K 168 /
  Q6_K 29 (197 quantized = embd + 28x7);
  token_embd Q6_K [2048,151936].
- Engine: built shipped `engine-v20-vnni` via its
  `build.sh` (OUT=/tmp/s167-vnni, library objects
  reused from sibling s168 build of identical source,
  engine always rebuilt): 1,048,352 B, same 3
  simplify notes as shipped README. Paris QA
  `--vnni auto`: PASS, "The capital of France is
  Paris." Config line confirms metadata-driven dims.
  Auto dispatch chose decode=portable (vnni_bench
  wout TU 75.7ms vs portable 44.6ms), prefill=vnni,
  tensors=197 TU bytes=1,873,670,144.
- Identity: pp128/gen128 gen_sha `7398e12e9589`
  identical `--vnni auto` (all 5 bench rounds) and
  `--vnni off` (single run, pp 19.85 / dec 12.19
  tok/s [VM t1], RSS end 1,310,920 KB). No loader
  fix needed; no engine change in this PR.
- Bench [VM t1] pp128/gen128, 5 AB/BA interleaved
  rounds same session, flock-serialised, engine
  taskset -c 3 `--vnni auto` vs ggml b13368
  `llama-bench -p128 -n128 -t1 -ngl0 -r1`:
  engine medians pp **35.98** / decode **12.07**
  tok/s; ggml medians pp **41.80** / decode
  **15.61** tok/s; paired engine/ggml pp median
  **0.8696** (range 0.8208-0.8924), decode median
  **0.7744** (range 0.7494-0.8097). Loadavg 1m fell
  16.13 -> 1.84 across rounds (balloon deflate +
  siblings), MemAvailable 6.49 -> 4.92 GiB during
  bench: quote paired ratios; absolutes are
  [VM t1] this-session only.
- Memory: auto RSS end ~3,151,716 KB (HWM same),
  resident_bytes=3,145,457,664 (TU 1.874 GB +
  portable repack 1.272 GB both retained because
  portable decode won dispatch); off RSS end
  1,310,920 KB. Load_s auto median ~8.8s in bench
  (Paris first load 51.5s while balloon was 6.44 GB
  / MemAvailable 0.22 GB; balloon deflated to 0
  under that load, MemAvailable 6.53 GB after).
  Bench proper started only at MemAvailable
  6.49 GiB (> 2.5 GiB gate).
- Notebook rule 11: no notebook change. Engine,
  compiler pin, default model (0.6B release asset)
  and bench method (pp128/gen128 interleaved) are
  unchanged; 1.7B is an additional VM-local
  validation, not a Colab route (no release asset),
  so parameters cell / reference numbers stay valid.

## Hypotheses checked

- H1 pin: held. HF LFS oid/size = handed pin =
  downloaded file sha256/size, exact.
- H2 arch: held except `rope.dimension_count`
  absent (predicted 128 present); engine accepts
  absent. All other params exact as predicted,
  incl. tied embeddings and vocab 151936.
- H3 load/QA: held. Unmodified shipped engine
  loads 1.7B, Paris correct auto; auto/off gen_sha
  identical `7398e12e9589`. Named risk partly
  realised in form, not failure: TU decode lost
  dispatch (portable chosen), so both stores stay
  resident (RSS 3.15 GB).
- H4 speed [VM t1]: decode held (12.07 in 9-15);
  pp failed high (35.98 vs 18-30 predicted).
  Why: prediction scaled kvauto-era 0.6B pp ~65;
  v20 VNNI prefill TU (~1.8x vs off pp 19.85
  single-run here) was underweighted, and bench
  ran after balloon deflate with falling loadavg.
  Belief update: 1.7B pp is TU-served and closer
  to ggml than param scaling suggests.
- H5 ggml ratio [VM t1]: held. Paired pp 0.8696
  in 0.55-0.95, decode 0.7744 in 0.60-1.00.
  North star not reached on 1.7B either
  (ggml ~1.15x pp / ~1.29x decode paired inverse).
- H6 memory: failed high. Auto RSS ~3.15 GB vs
  1.6-2.6 GB predicted, because portable-decode
  dispatch retains portable repack (1.272 GB) on
  top of TU layout (1.874 GB) — the hybrid price
  named in shipped README H14, scaled up. The
  >2.5 GiB MemAvailable bench gate held (6.49 GiB
  at bench start) after balloon deflate; Paris
  load itself forced that deflate. Next lever if
  RAM matters at 1.7B+: drop TU store when
  portable decode wins and prefill is re-routed,
  or `--vnni off` (1.31 GB, pp roughly halves).
