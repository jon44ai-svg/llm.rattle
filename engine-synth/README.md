# Engine-synth — GGUF → greedy tokens end-to-end in Rattle (2026-12-26)

Integration slice: synthetic Qwen3-shaped GGUF in, greedy tokens out,
exact vs an independent Python oracle. Unproved local build only; no
model downloaded, no Colab, nothing published. This is the drop-in
template for real Qwen3-0.6B Q4_K_M — same load/validate/forward shape,
with the gaps listed at the bottom.

## Files

- `gen_gguf.py` — generates `synthetic.gguf` (79,936 B, data_start 4416):
  H=64, L=2, NQ=4, NKV=2, D=32 (NQ·D=128 ≠ H, as in 0.6B), I=192, V=128,
  ctx 4096, RoPE θ=1e6, eps 1e-6. F32 norms; **every matvec weight incl.
  the tied embedding is Q4_K**, quantized in Python from known f32
  weights (transformer-s1 LCG/scales; plain min/max subblock quantizer,
  not ggml's weighted search — dequantized values are exact by
  construction; quant RMSE 0.00395, max err 0.00832 over 131,072 params).
  Tokenizer metadata: 128 tokens (ChatML specials `<unk>`=0,
  `<|endoftext|>`=1 bos, `<|im_start|>`=2, `<|im_end|>`=3 eos,
  add_bos=false), token_type, 8 merges, chat template, gpt2/qwen2 tags.
  `--untied` adds a separate `output.weight`. Seed scanned over 120
  candidates for a varied greedy sequence (6 distinct tokens / 20, min
  oracle top-2 gap 0.027) so exact match is not a near-tie accident.
- `oracle.py` — independent GGUF parser + Q4_K dequant exactly as ggml
  (`d·scale·u − dmin·min`, get_scale_min_k4 packing, low-then-high
  nibbles per 64-group) + f64 forward (QK-norm before NeoX RoPE, GQA
  contiguous, SwiGLU, tied logits), prefill-as-decode + greedy, EOS stop.
- `engine.rt` — Rattle program. Prefix-read header (64 KiB, grow ×2;
  tensor spans checked against real file_len), parse + validate
  (architecture, config ranges, tokenizer tags/arrays, exact tensor
  set/dims/types, no extras, bos/eos < vocab, tied-vs-untied), one
  `read_exact_at` of the data section into page-aligned
  `Vec<u8, Mapped>` arena, **all shapes from metadata at runtime**,
  Q4_K dequantized on the fly in scalar matvec (per-block parameter
  cache keyed by flat element index), KV cache, greedy ≥16, prints
  config/step/all logits/gen/checksum. Prompt = token-id CSV arg
  (default `2,10,20,30`), gen count arg (default 20).
  Copied-in/adapted pieces: header walker + `f16_to_f32` + arena load
  (gguf-arena/probe.rt), validation rules (gguf-rattle validate_qwen3),
  forward (transformer-s1), scale_min/nibble order (q4k-block).
- `build.sh` — unproved build, mapped crate added (~2.6 s).
- `check.py` — regenerates the GGUF, diffs engine vs oracle, negatives.

Q4_K layout note: ggml blocks cover the contiguous ne[0] dim. Here
ne[0] < 256, so a 256-block spans several rows of the flat row-major
stream (legal here only because every tensor total is a multiple of
256). Real 0.6B ne[0] ∈ {1024, 2048, 3072} — blocks never span rows.
Flat-index dequant is correct for both, which is why the engine walks
flat indices; the asm kernel will assume row-aligned blocks.

## Results (`bash build.sh && python3 check.py`, VM 2026-12-26)

| case | tokens | logits | max_abs | rel-L2 | checksum rel |
|---|---|---|---|---|---|
| default prompt, gen 20 | exact, 6 distinct | 2,944 | 1.25e-6 | 5.1e-7 | 1.7e-7 |
| alt prompt `2,7,99`, gen 16 | exact | 2,304 | 1.28e-6 | 4.1e-7 | 9.3e-7 |
| untied `output.weight`, gen 16 | exact | 2,432 | 1.32e-6 | 5.4e-7 | 4.8e-5 |
| shape variant H=128 L=3 NQ=8 I=256 V=256, gen 16 | exact | 4,864 | 1.48e-6 | 6.1e-7 | 1.3e-6 |

All within the 1e-4 relative tolerance by ~200×. Greedy (default):
`105 105 105 33 33 97 97 97 97 97 20 20 20 28 28 28 45 28 28 28`.
Negatives all rejected rc=1 with named errors: truncated file, bad
magic, Q6_K-typed matvec tensor. Engine run ~21 ms (gen 20);
gen 200 in 0.18 s wall incl. printing 26k logit lines.

## Exact remaining gaps for the real Qwen3-0.6B Q4_K_M file

1. **Q6_K dispatch (blocking).** Q4_K_M is a mix: expect token_embd
   (tied, so also the logits matvec — ~26% of weight traffic) and some
   attn_v/ffn_down tensors in Q6_K; exact per-tensor types must be read
   from the real header (unverified tonight). Engine currently rejects
   any non-Q4_K matvec with a named error. Needed: Q6_K dequant matvec
   + embedding-row dequant behind the same `Weight` seam (q6k-block
   examples exist), dispatch on `type_id` per tensor.
2. **Q8_0 / F16 types.** Parser size-validates them; no dispatch.
   Norms are expected F32 in Q4_K_M, but if any norm/weight arrives as
   F16 (some converters) or Q8_0, it is rejected today. Add F16 matvec
   (f16_to_f32 exists) + Q8_0 dequant, or confirm from the real header
   that neither occurs and keep rejecting.
3. **Tokenizer at vocab 151,936.** Engine takes token ids; no BPE
   encode/decode integrated (tokenizer-rattle/-encode are separate
   slices). Real header carries ~152k token strings + ~152k merges
   (several MB — prefix growth handles it, untested at that size);
   needs a token-string index, merge-rank map, byte-level decode,
   special-token (ChatML) parsing, and bos/eos/add_bos semantics
   verified against the real file's metadata/generation config.
4. **Tied embeddings** — handled and tested both ways (tied default,
   `--untied` variant), but the real 0.6B tied tensor is expected Q6_K,
   so gap 1 gates it. Vocab padding (embedding rows > tokenizer length)
   is allowed by validation; argmax over padded rows matches llama.cpp
   behaviour only if padded rows never win — verify on real file.
5. **Speed.** Scalar dequant-per-element ≈ 150M MAC/s crude (synthetic,
   incl. logit printing) → order ~4 s/token extrapolated at 596M
   params. Needed: proved asm Q4_K/Q6_K × Q8_K block-dot behind
   `matvec_q4k` (quantize activation once, share across Q/K/V and
   gate/up), row tiling/threads, drop per-step logits dump, RoPE
   cos/sin table, matmat prefill. KV f32 = 224 KiB/token at real dims.
6. **Real-file validation.** Converter quirks untested: actual header
   size/prefix growths, `general.file_type`, extra metadata keys
   (tolerated), rope/value_length keys (checked if present), alignment.
   First real run should diff config line + first-step logits vs
   llama.cpp before trusting greedy equality (near-tie exception).
7. **Proofs.** Everything unproved; parser/validate/kernel contracts
   are Colab work, unchanged by this slice.
