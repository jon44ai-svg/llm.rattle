# llm.rattle tokenizer — Qwen3 byte-level BPE design

2026-12-26 overnight. Isolated design + Python reference; no Rattle code,
no model download, q4k-asm untouched. Reference: `toy_bpe.py` +
`test_toy_bpe.py` (synthetic merges, 8 tests passing — see §9).

## 1. Facts / inputs (from GGUF metadata, never hardcoded)

Qwen3 tokenizer = GPT-2-style byte-level BPE (`tokenizer.ggml.model =
"gpt2"`, `tokenizer.ggml.pre = "qwen2"`), vocab ≈151k. Everything the
tokenizer needs is in GGUF KV metadata; the loader hands over:

| key | type | use |
|---|---|---|
| `tokenizer.ggml.tokens` | array[str], len = vocab | token id → symbol string (byte-unicode encoded, §2) |
| `tokenizer.ggml.merges` | array[str] | `"A B"` per merge, **array order = rank** (earlier merges first) |
| `tokenizer.ggml.token_type` | array[i32] | 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte |
| `tokenizer.ggml.bos/eos/unk/pad_token_id` | u32 | ids; Qwen3: eos = `<\|endoftext\|>` 151643, `<\|im_end\|>` 151645 is the chat stop (both per prior research notes — **assert against the actual file at load, don't trust this doc**) |
| `tokenizer.ggml.add_bos_token` | bool | Qwen3: false — no BOS |
| `tokenizer.chat_template` | str (Jinja) | **do not render** (§6); read once to verify hardcoded assembly matches |

Not needed: `tokenizer.ggml.scores` (Unigram only). Embedding rows may
exceed vocab (padded, e.g. 151936); tokenizer vocab = `tokens` length,
sampler must mask ids ≥ vocab.

Blocker: no Qwen3 GGUF on this VM tonight, so exact vocab size, merge
count, special-id list, and template string are unverified against a
real file. Design therefore reads all of them from metadata and
asserts the few expectations it relies on (model/pre strings, merge
halves resolve, `AB` exists).

## 2. Byte-unicode alphabet

Every byte 0–255 maps to one printable Unicode codepoint (GPT-2 map):
printable ranges `!`–`~`, `¡`–`¬`, `®`–`ÿ` map to themselves; the other
68 bytes (space, newline, controls, …) map to U+0100…. Consequences:

- A token symbol string in GGUF is a sequence of these codepoints;
  decoding a token = map each codepoint back to its byte. Space is
  `Ġ` (U+0120), newline `Ċ` (U+010A) — no symbol contains a literal
  space, so a merge string `"A B"` splits unambiguously on its one
  literal space (assert exactly one).
- Any byte sequence is encodable: no UNK path in practice.
- Tables: `byte2uni[256] -> u32 codepoint`, inverse via a sorted
  256-entry array + binary search, or a 324-entry direct table indexed
  by codepoint (max mapped cp ≈ U+0143) with 0xFFFF = invalid. Direct
  table is 648 B and branch-light; prefer it. Generate both at startup
  from the range rule (20 lines) rather than embedding literals.

Control/user-defined tokens (`token_type` 3/4, e.g. `<|im_start|>`)
are **not** byte-unicode encoded — their symbol is the literal ASCII
string. Decode treats them per §5; encode never produces them from
ordinary text (§4).

## 3. Minimal slice (build this first): decode-only

Enough to print generated answers; needs only `tokens` + `token_type`.
No merges, no pre-tokenizer, no Unicode categories.

```
struct Decoder {
    blob: Vec<u8>,        // all tokens' raw bytes, concatenated
    off:  Vec<u32>,       // vocab+1 entries; token i = blob[off[i]..off[i+1]]
    kind: Vec<u8>,        // token_type per id (or bitset is_control)
}
build(tokens, token_type):
    for each (id, sym):
        if token_type in {control, user_defined, unused}: append nothing
            (kind records it; literal text kept only if debug-printing specials)
        elif token_type == byte and sym is "<0xXX>": append the one byte XX
            (Qwen3 likely has none; handle anyway, 5 lines)
        else: for each UTF-8 codepoint cp in sym: append uni2byte[cp]
              (invalid cp -> load error, not silent skip)
decode_id(id) -> &[u8]          // O(1), zero-copy slice
```

Streaming print: generated tokens can split a UTF-8 character across
ids. Keep a ≤3-byte holdback: append token bytes to a small buffer,
emit the longest valid-UTF-8 prefix, keep the incomplete tail.
(Invalid bytes mid-stream: emit U+FFFD for the bad byte and resync —
model output is not guaranteed valid.) Stop conditions are checked on
ids before decode: `im_end` / `endoftext` end generation and are not
printed.

Size: ~150–250 LOC Rattle including UTF-8 codepoint walk + holdback.
Memory: blob ≈ Σ token byte-lengths (~1–2 MB at 151k vocab, avg
≈6–10 B/token — verify on real file), `off` 151k×4 B ≈ 0.6 MB,
`kind` 0.15 MB. Load cost O(total symbol bytes), one pass.

Proof surface (if/when proved): `off` monotone, `off[vocab] =
blob.len()`, decode slice in-bounds. Keep these as plain invariants;
the byte content itself is data, not a theorem.

## 4. Encode (second slice)

Pipeline: **special split → pre-tokenize → bytes → byte-unicode
symbols → rank merges**. User/question text is encoded with specials
*disabled* — template markers are inserted as ids directly (§6), so a
question containing the literal text `<|im_end|>` cannot inject a
control token. (Toy test `test_specials` pins this.)

### 4a. Pre-tokenizer (qwen2 pattern, hand scanner)

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)
|[^\r\n\p{L}\p{N}]?\p{L}+
|\p{N}
| ?[^\s\p{L}\p{N}]+[\r\n]*
|\s*[\r\n]+
|\s+(?!\S)
|\s+
```

No regex engine in Rattle: hand-written scanner over decoded
codepoints, alternatives tried in order at each position. Notes that
bite:

- Digits are **single** pre-tokens (`\p{N}`, not `\p{N}{1,3}` as in
  llama3) — `"123"` can never merge into one token.
- A single leading space (only U+0020, the ` ?`) attaches to a
  following word/punctuation run; other whitespace goes to the `\s`
  alternatives, which keep trailing whitespace separate from the next
  word (`\s+(?!\S)` = whitespace run not followed by non-space, i.e.
  leave the last space to attach to the next word).
- Contractions are case-insensitive ASCII (`'S`, `'Re`, …).
- **Every codepoint must be consumed by exactly one alternative.**
  The toy initially dropped `_` (Python `\w` includes it; `\p{L}`/
  `\p{N}` don't, so it belongs to the punctuation class) — caught by
  roundtrip test. Rattle scanner: classify each codepoint into
  {letter, number, whitespace, other} as a total function and assert
  the scan advances ≥1 codepoint per pre-token.
- Unicode categories `\p{L}`, `\p{N}`, `\s` are the fidelity risk.
  Options, in order: (1) generated sorted range tables (letter /
  number / space) + binary search — exact, ~few hundred ranges,
  generated offline from Unicode data, checked in as data;
  (2) ASCII-exact + heuristic for ≥U+0080 (treat as letter unless in a
  small known-punctuation/space list) — diverges on CJK punctuation,
  combining marks (`\p{M}` is "other" in the regex, so e.g. Hebrew
  niqqud / Arabic vowel marks split from their base letter), etc.
  Ship (2) only as a stopgap for English QA; (1) is the correct slice
  and is mechanical. Which Unicode version llama.cpp/HF use vs. the
  table source can still differ on newly-assigned codepoints — accept.

### 4b. BPE merges

Initial symbols for a pre-token: its UTF-8 bytes, each byte → symbol
id of the corresponding byte-unicode char (precompute
`byte_symbol_id[256]` at load by looking up each single-char symbol).

Merge table built once at load from `merges[]`: for rank r, split
`"A B"`, resolve A, B, and A+B to ids via symbol→id map; store
`(id_a, id_b) -> (rank, id_ab)`. Then per pre-token:

```
ids = byte_symbol_id[byte] for byte in utf8(pretoken)
loop:
    find adjacent pair with lowest rank (scan all pairs)
    if none: break
    merge every non-overlapping occurrence of that pair, left-to-right
```

Rank order, not position, decides — and it constrains which merged
symbols are reachable: the toy's first synthetic chain `Ġt→Ġth→Ġthe`
was dead because `(t,h)`/`(th,e)` outranked it; real Qwen merges are
consistent by construction, but the loader asserting `A+B` exists is
what catches a corrupt/mismatched merges array.

Complexity: pre-tokens are short (words), so the O(n²) scan per
pre-token is fine (n = bytes in pre-token; pathological case a 10 kB
whitespace/punctuation run → 10⁸ pair probes; cap by chunking long
runs or switch that pre-token to a linked-list + heap merge —
llama.cpp-style. Decide after profiling; prompts are small).
Encode is prompt-only, never on the decode hot path.

### 4c. Data structures (Rattle)

Rattle is Rust-dialect; assume `Vec`, slices, integer ops. Do **not**
assume `HashMap`/`String` in the proved subset — build flat tables:

- Symbol→id (load-time only, for merge resolution + byte symbols):
  open-addressing hash over symbol bytes, 2^19 slots × (u32 hash,
  u32 id) = 4 MB transient, or sort (hash,id) pairs and binary-search.
  Either is load-only; can be freed after merge table build.
  Hash: FNV-1a or Fibonacci multiply over symbol bytes — must hash the
  GGUF symbol string bytes as-is (UTF-8 of byte-unicode chars).
- Pair→(rank,result): merges ≈ vocab − 256 − specials ≈ 151k entries.
  v1: sorted `Vec<(u64 key, u32 rank, u32 result)>`, key =
  `id_a<<32|id_b`, binary search (~18 probes/lookup, 2.4 MB) —
  deterministic, trivially checkable, no hash-collision proof burden.
  v2 if encode ever profiles hot: open-addressing 2^19 slots
  (load factor ≈0.29), 8 MB. Encode speed does not justify v2 upfront.
- `byte_symbol_id[256]: u32`, `uni2byte[324]: u16`, decoder tables §3.

Total steady-state: decoder ~2–3 MB + pair table 2.4 MB. Negligible
next to weights/KV.

## 5. Special tokens

Read from `token_type` ∈ {control, user_defined}; ids for
`endoftext`/`im_start`/`im_end` found by string lookup in `tokens`
at load (assert present), not hardcoded. Expected Qwen3 set includes
`<|endoftext|>` (eos/pad), `<|im_start|>`, `<|im_end|>`, plus
vision/tool tokens (`<|vision_start|>`, `<|image_pad|>`,
`<|tool_call|>`, …) that text QA never emits or accepts — they still
occupy ids, decode-skip, and must be masked from sampling only if
they'd break output (im_end/endoftext are stops; others printing as
nothing is acceptable for v1, or mask all control ids except stops
in the sampler — cleaner).

Decode: skip specials by default; optional literal print for debug.
Encode: specials only via explicit id insertion (template) or an
opt-in `parse_special` for trusted text. Generation stops on
`im_end` **or** `endoftext`, whichever first.

## 6. Chat template for basic QA (hardcoded ChatML, no Jinja)

Verify once against `tokenizer.chat_template` in the real GGUF, then
assemble ids directly (`[im_start] + encode("user\n") + encode(q) +
[im_end] + encode("\n") + [im_start] + encode("assistant\n")`):

```
<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{question}<|im_end|>
<|im_start|>assistant
```

- No BOS. System block optional; Qwen3 default system text is
  "You are Qwen, created by Alibaba Cloud. You are a helpful
  assistant." — using it (or a short custom one) matches training.
- Qwen3 is a hybrid-thinking model: left alone it emits
  `<think>…</think>` before answering. For basic QA / first bring-up,
  prefill an empty think block after `assistant\n`:
  encode `"<think>\n\n</think>\n\n"` — wait, `<think>`/`</think>`:
  check whether these are special tokens in the vocab or ordinary text
  in the real file (in Qwen3 they are ordinary tokens, ids in the
  normal range); encode as text either way via the same path the
  template would produce, and confirm with golden vectors (§8).
  Empty-think prefill = non-thinking mode, direct answer, far fewer
  tokens to first answer — right default for "answering basic
  questions" bring-up. Thinking mode = no prefill, decode must then
  handle/print or strip the think block.
- Multi-turn: append `[im_end] + "\n" + [im_start] + "user\n" + …`
  and re-prefill; KV reuse is the transformer's problem, not the
  tokenizer's.

## 7. Complexity / memory summary

| op | time | extra memory |
|---|---|---|
| build decoder | O(Σ symbol bytes) ≈ few MB scan | blob+off+kind ≈ 2–3 MB |
| build merge table | O(merges × lookup) | 2.4 MB sorted pairs (+4 MB transient symbol hash) |
| decode 1 token | O(token bytes), slice | holdback ≤3 B |
| encode prompt | O(bytes × pre-token length) worst, ~linear in practice | ids Vec |
| pre-tokenize | O(codepoints × log ranges) with tables | — |

Estimated Rattle LOC: decoder+streaming 150–250; encode (scanner
with ASCII+heuristic classes, merges, tables) 400–600; exact Unicode
range tables are generated data, not LOC. Consistent with the
500–800 total estimate in `llm-rattle-research/02-llamacpp-scope.md`.

## 8. Validation plan (needs a real GGUF — not tonight)

1. Golden vectors from llama.cpp (`llama-tokenize`) or HF
   `tokenizers` on the same Qwen3 GGUF: English QA prompts, digits,
   contractions, leading/trailing/multiple spaces, newlines, Hebrew,
   emoji, code, `<|im_end|>` as literal user text, empty string.
   Compare id sequences exactly — encode divergence = wrong prompt =
   silently worse answers.
2. Chat-template assembly vs. rendered Jinja template, id-for-id,
   incl. empty-think prefill.
3. Decode: random id sequences vs. reference detokenize, incl.
   specials skipped/literal and split-UTF-8 streaming.
4. Loader asserts fire on truncated/mismatched metadata (fuzz the
   merges array: missing half, missing `A+B`, double space).

## 9. Python reference (done tonight)

`toy_bpe.py`: byte-unicode map, qwen2-pattern pre-tokenizer (Python
`re` approximation of `\p{L}/\p{N}`), rank-merge encode with
special-injection guard, decode-only table, streaming UTF-8 holdback.
Synthetic merges (hello/world/the + a deliberately unreachable digit
merge). `test_toy_bpe.py`: 8 tests, all passing
(`python3 -m unittest test_toy_bpe -v`): alphabet bijection, full
merges, rank-beats-position, pre-token splits incl. single digits,
roundtrip (ASCII/Hebrew/emoji/accents/whitespace/contractions),
specials parse/skip/inject-guard, decode-slice contract, streaming
holdback. Two bugs found by the tests and fixed: `_` dropped by the
pre-tokenizer classes (§4a), unreachable synthetic merge chain (§4b).

## 10. Blockers / open questions

- No Qwen3 GGUF on VM: exact vocab/merge counts, special ids,
  `<think>` token status, chat_template string, blob size — all
  unverified; design reads/asserts them at load instead.
- Rattle std/proved subset: is `Vec` growth, sorting, binary search,
  file/mmap access available in proved builds, or unproved-only?
  Design avoids HashMap/String/regex so the answer only affects
  table-building glue. (Owned by q4k-asm/loader work, not this slice.)
- Unicode category tables: source + version to generate from, and
  whether checked-in generated data is acceptable in a proved build.
- GGUF loader interface: tokenizer needs `tokens`/`merges` as
  (ptr,len) string slices + `token_type` array; agree the exact
  hand-off shape with the loader slice.
