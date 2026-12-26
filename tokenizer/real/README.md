# tokenizer-real — real Qwen3-0.6B GGUF tokenizer test

2026-12-26. File: `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`
396,705,472 B, sha256 `ac2d9771…d524a` (full in results.json), GGUF v3,
310 tensors, `token_embd.weight` Q6_K dims (1024, 151936), no
`output.weight` (tied). Parser: `llm.rattle/loader/gguf/gguf_ref.py`;
BPE: `../tokenizer-encode/reference.py`. No downloads/Colab.

Run: `python3 extract_and_encode.py` → `results.json`, `vocab.txt`,
`merges.txt`, `texts.hex`, `vocab.blob` (TOK1 length-prefixed export).
Rattle: `../tokenizer-encode/tokenizer_encode vocab.txt merges.txt
texts.hex 151644 151645` (0.28 s total, exact vs Python 5/5);
`../tokenizer-rattle/tokenizer_decode vocab.txt ids_q1.txt`
(blob_len=975969, specials skipped).

## Extracted facts

- `tokenizer.ggml.model="gpt2"`, `pre="qwen2"`, `add_bos_token=false`,
  `eos_token_id=151645` (=`<|im_end|>`), `padding_token_id=151654`
  (=`<|vision_pad|>` — do not use as a generic pad), no bos/unk keys.
- tokens = token_type = **151,936** (= embedding rows, not padded
  beyond); merges = **151,387**, every merge exactly `"A B"` (one
  literal space), rank = array order. Zero duplicate symbols (all
  kinds), zero duplicate merge pairs; every merge half and `A+B`
  resolves to a normal symbol (ReferenceEncoder asserts).
- token_type: normal 151,643 (ids 0..151642), control 20,
  user_defined 6, unused 267 (`[PAD151669]`..`[PAD151935]`), unknown 0,
  byte 0. Symbol UTF-8 total 1,372,760 B, merges 1,520,452 B, decoded
  blob 975,969 B, max symbol 128 chars.
- Specials 151643..151668: `<|endoftext|>` 151643, `<|im_start|>`
  151644, `<|im_end|>` 151645, object_ref/box/quad/vision/image/video
  pads 151646..151656, `<tool_call>`/`</tool_call>` 151657/151658
  (user_defined), fim/repo/file_sep 151659..151664,
  `<tool_response>`/`</tool_response>` 151665/151666 (user_defined),
  **`<think>` 151667, `</think>` 151668 (user_defined)**.
- `tokenizer.chat_template` present: system block only if a system
  message is supplied (no default inserted); generation prompt
  `<|im_start|>assistant\n` plus, iff `enable_thinking=false`,
  literal `<think>\n\n</think>\n\n`.

## ⚠ Empty-think correction

`<think>`/`</think>` ARE special tokens in the real file, so the
template literal tokenizes (HF/llama.cpp added-token parsing) to
`[151667, 271, 151668, 271]` (271 = `ĊĊ`), **not** the ordinary-BPE
`[13708, 766, 1339, 522, 26865, 1339]` that the current
`assemble_chatml` (both reference.py and tokenizer_encode.rt) produces.
Engine prompts below use the special-think form; `results.json` keeps
both (`chatml_ids` vs `chatml_ids_special_think`). Fix: pass
think_start/think_end ids into `assemble_chatml` and `push_special`
them + `encode("\n\n")`. Still to golden-check against
llama.cpp/HF (neither installed here; no download done).

## ChatML prompts (system = "You are Qwen, created by Alibaba Cloud.
You are a helpful assistant.", empty-think, special-think form)

Common prefix (21): `[151644, 8948, 198, 2610, 525, 1207, 16948, 11,
3465, 553, 54364, 14817, 13, 1446, 525, 264, 10950, 17847, 13, 151645,
198]` then `[151644, 872, 198, <question>, 151645, 198, 151644, 77091,
198, 151667, 271, 151668, 271]`. No-system variant = drop the prefix.

| id | question ids | full len |
|---|---|---|
| capital-of-france | 3838,374,279,6722,315,9625,30 | 40 |
| potus | 15191,374,279,4795,315,279,3639,4180,320,47,1793,2034,11843 | 46 |
| js-vs-ts | 3838,374,279,6672,1948,12914,323,87457,30 | 42 |
| date-dd-mm-yyyy | 3838,374,3351,594,2400,30,21806,304,19647,48575,75391,3561,13 | 46 |
| sqrt-of-i | 3838,374,279,9334,3704,315,600,320,1782,49952,4982,11843 | 45 |

Full id lists in `results.json`. Decode round-trip exact for all 5
(full decode incl. specials as literal text == rendered template;
question-only decode == question).

## Rattle at 151,936 scale — assessment

Already feasible, no hash map needed: existing sorted-arrays +
binary-search design ran the real vocab unmodified. Encode binary:
load+sort 151,643 symbols, resolve 151,387 merges ×3 lookups, encode
5 questions + ChatML in **0.28 s** wall. Decode binary: blob 975,969 B,
specials (incl. think) skipped, correct streamed total.

Memory (steady): encoder as-is buf 1.37 MB + symbols spans
151936×16 B=2.43 MB + kind 0.15 MB + pairs 151387×16 B=2.42 MB
≈ 6.4 MB (transient sorted index ~3.6 MB during build); buf+symbols
can be dropped after build (encode needs only pairs/byte_id/kind)
→ ~2.6 MB. Decoder blob 0.98 + off 0.61 + kind 0.15 ≈ 1.7 MB.
Combined ≲8 MB as-is, ~4.3 MB trimmed. Negligible vs weights/KV.

Code changes needed (small):
1. `assemble_chatml`: think specials via `push_special` (above).
2. Loader hand-off: replace txt shell with GGUF spans
   (tokens/merges/token_type) — `build_encoder`/`build_decoder`
   already take that shape.
3. Resolve special ids by symbol lookup incl. control/user_defined
   (current index is normal/unknown only; linear scan or extend index),
   assert eos=151645 from metadata, stops = {151645, 151643}.
4. Sampler mask: generatable = normal 0..151642 + stops; mask unused
   PAD 151669..151935 and other control/user_defined ids.
5. Golden vectors vs llama.cpp/HF still outstanding (pretokenizer
   Unicode edges; English QA ids here are internally exact and
   Rattle==Python, but not externally verified).
