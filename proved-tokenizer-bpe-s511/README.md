# s511 Proved tokenizer BPE scope [VM static, no compiler run]

Scope question only (disjoint: this dir; no engine/tokenizer/crate
edits, no downloads, no promotion): if a proved tokenizer crate is
ever built, what exactly should it prove, what should it exclude,
what blocks it, and is it worth it vs the existing golden/fuzz gates?
Inputs: `tokenizer/DESIGN.md`, `tokenizer/encode|decode/*.rt`,
shipped `engine-v19-kvauto/engine.rt` tokenizer span, the 5 proved
crates under `crates/`, `docs/PROVED-CI-AUDIT.md`, s435/s456 golden.

## Hypotheses
- H1: No proved tokenizer exists today: the 5 proved crates are all
  numeric kernels, and `tokenizer/encode|decode` carry zero
  requires/ensures contracts (unproved-only, runtime asserts instead)
  [VM static grep] — DESIGN §10 left the proved subset untested.
- H2: The proved subset already supports the merge core's shapes:
  `Vec` returns + slice inputs + integer loops under contract exist
  in proved crates (matvec-proved), so BPE merge needs no new
  language feature — only variable-length shrink/growth invariants
  the fixed-size kernels never needed.
- H3: The provable core is small: `encode_pretoken` + `pair_lookup`
  (binary search over sorted pair table) is ≲80 lines with a clean
  termination measure (each merge pass strictly shrinks the id list)
  and a spec statable as a recursive list function in `.antt`.
- H4: Pre-tokenizer + Unicode tables dominate the surface
  (≳550 of 1357 encode lines are generated range tables; scanner
  ~105 lines) and their spec is external data (unicodedata 15.0 /
  qwen2 regex), so proving them proves table-vs-itself — exclude;
  golden vs llama.cpp (s435/s456, 578/578) is the right gate there.
- H5: Decode offsets are the cheapest proved slice (`off` monotone,
  `off[vocab]=blob.len()`, slice in-bounds — DESIGN §3 already states
  it); streaming UTF-8 holdback is the expensive part (maximal-subpart
  replacement semantics) and should be excluded or last.
- H6 (value): Proof buys ~zero speed (encode is prompt-only, decode
  O(1) slice; north star is ggml speed) and correctness only against
  an independently-written spec; with golden 578/578 + fuzz roundtrip
  already green, expected verdict = scope it narrow (merge core +
  byte-alphabet bijection + decode offsets), defer behind kernel
  proof coverage, do not prove the full tokenizer.

## Findings [VM static]
- Today: 5 proved crates (q4k-asm, q4k-block, q6k-block,
  matvec-proved, matvec-q6-proved; 11-26 contract lines each,
  specs+proofs dirs) + q8k-quantize skeleton (specs only, 0 proofs).
  Tokenizer encode 1357 + decode 623 lines, **zero** non-comment
  requires/ensures; correctness = runtime asserts + check_diff.py
  exact diff + s435/s456 golden 578/578 vs llama-tokenize + fuzz
  roundtrip 7,199 texts exact (docs/FINDINGS-2026-12-27.md:98).
- Proved-subset shape gap (the real blocker): proved crates only use
  fixed-size `vec![0; N]` + indexed writes under contract
  (matvec-proved `unpack_subblock` -> Vec<u8> len 32). Grep finds
  **no** `Vec::new`/`push`, no sort, no binary search in any proved
  `src/main.rt`. BPE needs all three shapes: push-built id lists,
  shrink-per-pass (`assert!(next.len() < ids.len())` already in
  encode_pretoken), sorted pair table + binary-search lookup.
  Whether the proved compiler accepts/contracts these is untested
  (DESIGN §10) — that spike, not the BPE logic, is step 1.
- Merge core size: `pair_lookup`+`encode_pretoken` = 78 lines
  (tokenizer_encode.rt:903-980). Termination measure already
  asserted; spec is a recursive list function (lowest-rank pair,
  merge-all-non-overlapping L-to-R) statable in `.antt` like
  q4k-block `specs.dot`. Rank-beats-position + overlap rule are the
  two properties a spec must pin; both are golden-covered today.
- Pre-tokenizer: scanner ~105 lines (517-621) + generated tables
  LETTER_RANGES[659]/NUMBER_RANGES[137] (138 packed lines, README's
  "~550 generated" counts entries not lines). Spec = unicodedata
  15.0 + qwen2 regex semantics; a proof would verify code against a
  spec transcribed from the same tables = circular. Golden/fuzz is
  the honest gate; exclude from proved scope.
- Decode: `build_decoder`/`decode_id` invariants are exactly DESIGN
  §3 (off monotone, off[vocab]=blob.len(), in-bounds slice, skipped
  kinds empty) — cheapest slice, fixed-shape friendly. Streaming
  holdback (maximal-subpart U+FFFD) is spec-heavy; exclude/last.
- Byte alphabet: `byte2uni_cp`/`uni2byte` bijection over 256 bytes
  is a finite check, trivially spec'd, high value (every token
  passes through it); include.
- Speed: none. Encode prompt-only O(n^2)/pre-token, decode O(1);
  proved build changes no hot path. Value is regression-proofing
  the merge rule against future engine edits (engine.rt tokenizer
  span from :4366 is a copy that can drift from tokenizer/ slices).

## Scoped recommendation (if/when Jon wants it)
`crates/tokenizer-bpe-proved`, three slices in order, each gated
proved-build-green + oracle check like q4k-block:
1. Spike (blocker): proved `Vec::new`/`push`/shrink + binary search
   over sorted `&[(u64,u32,u32)]` with sortedness requires. If the
   proved subset rejects push, stop — scope dies here cheaply.
2. Merge core: `encode_pretoken` vs recursive `.antt` spec
   (rank-min, merge-all-L-to-R, termination by shrink, output ids
   in-vocab/normal-kind), synthetic pair table in harness.
3. Byte-alphabet bijection + decode offsets (monotone/in-bounds/
   skipped-empty). Explicit anti-goals: pre-tokenizer, Unicode
   tables, streaming holdback, ChatML assembly, GGUF parsing —
   golden 578/578 + fuzz stay their gate. Priority: below kernel
   proof coverage (q8k-quantize skeleton first); no speed claim.

## Hypotheses checked
| # | predicted | measured [VM static] | verdict |
|---|---|---|---|
| H1 | no proved tokenizer, 0 contracts | 5 kernel crates proved; encode/decode 0 non-comment contracts | held |
| H2 | proved subset supports merge shapes | only fixed `vec![0;N]`+index writes proved; no push/sort/binsearch anywhere proved | **failed** — spike is step 1 |
| H3 | core ≲80 lines, shrink measure | 78 lines, `next.len()<ids.len()` asserted | held |
| H4 | tables dominate, spec external | 796 range entries/138 lines + 105-line scanner; spec=unicodedata/regex, circular | held (entries, not lines) |
| H5 | decode offsets cheapest, holdback dear | DESIGN §3 invariants as predicted | held |
| H6 | ~zero speed, narrow+defer | prompt-only encode, O(1) decode; golden 578/578+fuzz 7,199 green | held |

Changes: none outside this dir; no contract/CI/engine touched.
Follow-up rows proposed for parent/Jon: (a) proved push/binsearch
spike, (b) tokenizer-bpe-proved merge core — only if (a) passes.
