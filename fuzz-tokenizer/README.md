# fuzz-tokenizer — s207 roundtrip fuzz on the real Qwen3 vocab

2026-12-27. Real model `Qwen3-0.6B-Q4_K_M.gguf` (sha256 `ac2d9771…d524a`,
pinned + asserted in the script; vocab 151,936, merges 151,387 extracted
from GGUF metadata via `loader/gguf/gguf_ref.py`). Encoder under test:
`tokenizer/encode/reference.py` (Python) and `tokenizer_encode.rt`
(Rattle, unproved build). No downloads, no proof claimed.

Run: `./run.sh` (exports vocab/merges/texts to a temp dir; nothing
generated is committed). `run.txt` is the recorded Python pass.

## Results [VM]

- **Exact roundtrip everywhere**: `decode_bytes(encode(text)) ==
  text.encode()` on **7,199 texts, 0 failures** — 78 curated
  (Hebrew + niqqud, Arabic, CJK, emoji ZWJ/flags/skin-tones, combining
  marks, code in 5 languages, digits, contractions, unicode spaces,
  CRLF/control/NUL, literal `<|im_end|>` injection attempts, long runs),
  3,000 seeded fuzz (seed 207: random codepoints all planes incl.
  astral, mixed-class soup, whitespace-heavy, combining/ZWJ soup),
  4,121 sweep (every Hebrew + emoji-block + punctuation-block
  codepoint singly, strided BMP/astral, all 256 latin-1 chars).
  121,128 ids / 207,800 bytes = 1.72 bytes/token on this
  deliberately hostile corpus.
- **No special injection**: encode never produced a
  control/user_defined/unused id, including literal
  `<|im_start|>`/`<|im_end|>`/`<think>` text (encodes as ordinary
  bytes, roundtrips exactly).
- **Pre-tokenizer partitions**: `join(pretokenize(text)) == text` on
  all texts (no dropped codepoints — the DESIGN §4a `_` bug class).
- **Deterministic**: re-encode identical on all texts.
- **Rattle == Python id-for-id**: 578 texts (curated + 500 fuzz)
  through the real-vocab `tokenizer_encode` binary, **0 mismatches**.
- **Invalid UTF-8 rejected, never replaced** (Rattle): `fffe`,
  overlong `c0af`, surrogate `eda080`, out-of-range `f4908080` all
  exit 1 with `error: input text is not valid UTF-8`. The Python path
  takes `str`, so invalid bytes cannot enter it by construction.

## Lossy / by-design cases (documented, not failures)

- **Decode of specials is lossy by design**: control/user_defined ids
  decode to nothing (`decode_bytes` skips them; DESIGN §5). Roundtrip
  exactness above is for encode→decode of ordinary text only; a
  generated `<|im_end|>` does not reappear as text.
- **Literal special text ≠ special id**: `"<|im_end|>"` in user text
  encodes to ordinary byte tokens, not 151645. Exact roundtrip, but
  anyone expecting HF `parse_special` behaviour must insert ids
  explicitly (`push_special`).
- **Empty-think assembly**: `assemble_chatml` still encodes
  `<think>\n\n</think>\n\n` as ordinary text
  `[13708, 766, 1339, 522, 26865, 1339]` (visible in the Rattle
  `chat` output) instead of the special form
  `[151667, 271, 151668, 271]` — known from `tokenizer/real/README.md`,
  not fixed here.
- **Not externally verified**: roundtrip + Rattle/Python agreement do
  not prove id-for-id agreement with llama.cpp/HF on the real file
  (DESIGN §8 golden vectors still outstanding; `\s` definition and
  Unicode table version are the divergence risks). A tokenizer can
  roundtrip perfectly and still tokenize differently from HF.

## Golden prep (s275)
`golden_prep.py` pins our side for the outstanding llama.cpp/HF
golden diff: 578 rows (78 curated + 500 fuzz seed 207) JSONL
`{id, source, text_hex, our_ids}` + manifest (model/corpus
sha256 in `golden-prep.txt`), self-checks roundtrip/determinism/
no-special-ids = 0 fails. `--compare golden.jsonl` (`{id, ids}`)
diffs external ids id-for-id (self-compare 578/578 exact as
plumbing proof). External golden ids still pending — none
invented here.

s300: `--compare` golden loading is strict (duplicate/malformed/
wrong-schema/bool-or-negative ids reject; missing/extra/mismatch
exit 1) and CI-pinned by `tools/check_tokenizer_compare.py`
(synthetic, no model). External golden ids still pending.
