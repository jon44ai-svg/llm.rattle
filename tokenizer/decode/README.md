# tokenizer-rattle — decode-only slice

Rattle port of the minimal slice in `../tokenizer/DESIGN.md` §3
(+ §5 decode rules), 2026-12-26 overnight. Unproved build only;
no proof claimed, no Colab.

## What it is

`tokenizer_decode.rt` (~620 lines incl. IO shell):

- `build_decoder(buf, symbols: &[Span], token_type: &[i32])` —
  symbol byte-spans into a caller-owned buffer (the GGUF loader
  hand-off shape, DESIGN §10) → `Decoder { blob, off, kind }`:
  all tokens' raw bytes concatenated, `off` = vocab+1 u32 offsets,
  `kind` = token_type per id. Control (3) / user-defined (4) /
  unused (5) decode to the empty slice; byte tokens (6) `<0xXX>`
  decode to one byte; normal/unknown symbols are byte-unicode
  decoded via a generated 324-entry uni2byte table (unmapped
  codepoint = load error, never a silent skip). Bad token_type,
  malformed byte token, count mismatch, and blob > u32 offsets are
  all `Err(TokError)`, no panics.
- `decode_id(id) -> Option<&[u8]>` — O(1) zero-copy slice, `None`
  out of vocab. `is_skipped(id)` for control-class ids (stop ids
  are checked by the caller before decode).
- `StreamingDecoder` — token-at-a-time printing with ≤3-byte UTF-8
  holdback; invalid bytes emit one U+FFFD per maximal subpart and
  resync (Python `codecs` incremental decoder, `errors="replace"`,
  semantics); `flush()` turns a truncated tail into one U+FFFD.
  Skipped / out-of-vocab ids emit nothing and return `false`.

Not here: encode (pre-tokenizer + merges, DESIGN §4), special-token
literal printing, chat template (§6), GGUF metadata wiring (needs
the loader's typed KV getters + a real Qwen3 file).

## Run

```sh
./build.sh            # unproved -O3, gguf-rattle pattern, ~2s on VM
python3 check_diff.py # exact diff vs Python reference + fuzz
```

`main` is a thin shell: `tokenizer_decode <vocab.txt> <ids.txt>`
where vocab.txt is `<token_type>\t<symbol>` per line and ids.txt is
whitespace-separated token ids; it prints a canonical summary
(per-token kind/off/len/hex, per-step stream emit/pending, flush,
total) for diffing.

## Validation (synthetic only — no real Qwen3 GGUF on this VM)

`check_diff.py` builds the synthetic vocab from
`../tokenizer/toy_bpe.py` (256 byte symbols + merges + 3 control
specials) plus user-defined/unused/unknown/byte tokens and normal
tokens carrying invalid/incomplete UTF-8 bytes (282 tokens), streams
73 ids (merged tokens, every skipped kind, multibyte text split one
byte per token, invalid sequences, out-of-vocab ids, trailing
incomplete sequence), and diffs all 358 output lines exactly
against a Python reference whose streaming total is itself pinned
to `codecs`' incremental decoder. Plus: empty vocab, 12 rejection
cases (bad symbol/token_type/byte-token/file shapes → exit 1), and
200 seeded random id sequences fuzzed against the stdlib decoder
with the ≤3-byte holdback invariant checked per step.
