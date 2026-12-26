# tokenizer-encode — BPE encode slice

Rattle port of DESIGN.md §4 (encode) + §5/§6 special-token rules,
2026-12-26 overnight. Unproved build only; no proof claimed, no
Colab, synthetic vocab/merges only (no Qwen3 GGUF on this VM).

## What it is

`tokenizer_encode.rt` (~800 lines of code + ~550 lines of generated
Unicode range tables):

- `pretokenize(text: &[u8]) -> Result<Vec<Span>, EncError>` — hand
  scanner for the qwen2 pattern
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
  alternatives in order with regex backtracking outcomes worked out
  per alternative (e.g. `\s*[\r\n]+` consumes through the last
  `\r`/`\n` of a whitespace run; `\s+(?!\S)` leaves the last space
  to attach to the next word). `\p{L}`/`\p{N}` are generated range
  tables (`gen_unicode_ranges.py`, unicodedata 15.0: 659 + 137
  ranges, binary search); `\s` is the Unicode White_Space set.
  Invalid/truncated/overlong UTF-8 is `Err`, never replacement.
  Spans are asserted to partition the input.
- `build_encoder(buf, symbols, token_type, merges_buf, merges)` —
  loader hand-off shape (spans + type array; merge rank = array
  order, each merge the GGUF string `"A B"`). Symbol→id is a sorted
  index over normal/unknown symbols only (binary search, own merge
  sort — no HashMap/std-sort assumption); pair→(rank,result) is a
  sorted `Vec<PairEntry>` keyed by `id_a<<32|id_b` (DESIGN §4c v1).
  `byte_id[256]` is resolved by lookup, never assumed `id == byte`.
  Load errors, never guesses: bad token_type, duplicate normal
  symbol, missing byte symbol, merge not exactly `"A B"`, merge
  half or `A+B` missing, duplicate merge pair.
- `encode(text)` — pre-tokenize → UTF-8 bytes → byte symbol ids →
  repeatedly merge every non-overlapping occurrence (left to
  right) of the lowest-rank adjacent pair. Rank beats position;
  digits are single pre-tokens so a `(1,2)` merge is unreachable.
  Every produced id is asserted normal/unknown and in-vocab.
- Contracts: no specs crate in this slice, so no requires/ensures;
  the future contract statements are in the file header and the
  checkable parts are runtime-asserted (partition, sorted pairs,
  id kind/range, merge step shrinks). No axioms/holes added or
  weakened — there are none.

## Special tokens: ids passed in, never parsed

`encode()` has no special-token parsing at all: the literal text
`<|im_end|>` encodes as ordinary bytes, so user/question content
cannot inject a control token. Template markers enter only via
`push_special(ids, id)` / `assemble_chatml(im_start, im_end, …)`,
where the ids are **parameters** — in production resolved once at
load by looking up `<|im_start|>`/`<|im_end|>` in GGUF
`tokenizer.ggml.tokens` and asserting their `token_type`, never
hardcoded constants and never scanned from text. `push_special`
validates the id is in-vocab and control/user-defined in *this*
vocab, so a wrong constant fails loudly instead of entering a
prompt. `assemble_chatml` builds, ids only:
`[im_start] encode("system\n") encode(system) [im_end] encode("\n")
[im_start] encode("user\n") encode(question) [im_end] encode("\n")
[im_start] encode("assistant\n")` plus optional empty-think prefill
`encode("<think>\n\n</think>\n\n")` (non-thinking mode; `<think>`
encoded as ordinary text — verify token status on the real file).
No BOS. There is deliberately no `parse_special` opt-in in this
slice; trusted-text parsing, if ever needed, is a separate,
explicitly-named entry point.

## Run

```sh
./build.sh              # unproved -O3, tokenizer-rattle pattern, ~4s on VM
python3 check_diff.py   # exact diff vs Python reference + fuzz + rejections
python3 scale_smoke.py  # 151,936-symbol / 75,843-merge synthetic build timing
```

`main` is a thin shell:
`tokenizer_encode <vocab.txt> <merges.txt> <texts.hex> <im_start_id> <im_end_id>`
(vocab = `<token_type>\t<symbol>` per line, merges = `A B` per line
in rank order, texts = hex of UTF-8 bytes per line, `-` = empty).
It prints per text the pre-token byte lengths, encode ids, and
ChatML ids (fixed demo system prompt, mirrored in check_diff.py).

## Validation (synthetic only)

`check_diff.py` (all passing, ~1s): synthetic vocab of 303 tokens —
256 byte symbols at **permuted ids** (so `byte_id == byte` would
fail), 40 merges (rank-beats-position `th` before `he`,
merge-all-occurrences `ll`/`aa`, unreachable digit merge, space/
newline merges, Hebrew/emoji/accent byte chains), 3 control
specials, user-defined/unused/unknown/byte extras. 1,012 texts
(112 curated: Hebrew incl. niqqud, emoji/ZWJ, CJK, Arabic,
contractions, digits, whitespace/newline/CRLF edges, literal
`<|im_end|>` injection attempts, NUL/control bytes, NBSP/em-space,
superscript/fraction numbers; 900 seeded fuzz incl. random
codepoints across planes) diffed **exactly** against `reference.py`
(independent scanner classifying via `unicodedata.category`, dict
merge table) on pre-token lengths + encode ids + ChatML ids.
Plus: roundtrip `decode(encode(text)) == text` and
no-special-id-in-output on all texts, embedded range tables match
unicodedata 15.0, scanner agrees with toy_bpe's regex on 3,000
ASCII fuzz strings, 18 rejection cases exit 1. `scale_smoke.py`:
151,936 symbols + 75,843 filler merges build+encode in ~0.1s.

## Blockers for real Qwen3 vocab (151,936 padded rows)

- No Qwen3 GGUF on this VM: exact `tokens` length (vs 151,936
  padded embedding rows — tokenizer vocab is `tokens.len()`, sampler
  must mask ids ≥ that), merge count (~151k expected), special-id
  set, `<think>`/`</think>` token status, and `tokenizer.chat_template`
  string are all unverified. Loader must assert `model="gpt2"`,
  `pre="qwen2"`, `add_bos_token=false`, resolve specials by string
  lookup, and verify hardcoded ChatML assembly against the template.
- Golden vectors still needed (DESIGN §8): encode id-for-id vs
  llama.cpp `llama-tokenize` or HF `tokenizers` on the real file.
  Divergence risks this slice cannot settle synthetically:
  `\s` definition (White_Space set assumed; HF fancy-regex /
  llama.cpp unicode tables may differ on e.g. U+0085/U+00A0),
  Unicode version of `\p{L}`/`\p{N}` tables (15.0 here vs theirs),
  and any pre-tokenizer quirks beyond the published pattern.
- Real-vocab shape risks the loader asserts will catch, to confirm
  on the file: duplicate symbols among normal tokens (rejected
  here — if Qwen3 has any, the symbol index needs a tie-break rule;
  duplicates among control/unused are already tolerated since only
  normal/unknown are indexed), duplicate merge pairs (rejected),
  merges whose halves/result are control-class (rejected), byte
  symbols present for all 256 bytes as normal tokens.
- Wiring: needs the GGUF loader's typed KV getters to hand over
  `tokens`/`merges` as spans + `token_type` (DESIGN §10); encode is
  prompt-only, so the O(n²)-per-pre-token pair scan is fine, but a
  pathological multi-KB whitespace/punctuation run is quadratic —
  chunk or heap-merge only if profiling ever shows it.
- Proved build: `Vec` growth, sorting, binary search in the proved
  subset is untested (this is unproved-only); the stated contracts
  are the proof surface when a specs crate exists.
