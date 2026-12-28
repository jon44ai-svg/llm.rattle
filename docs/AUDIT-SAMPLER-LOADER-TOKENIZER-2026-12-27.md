# Sampler / loader / tokenizer audit (s374–s376, 2026-12-27)

Scope: shipped `engine-v17` vs final candidate
`engine-v19-kvauto` (not promoted; promotion is Jon's call),
plus the CI checks that pin each area. Audit only — no engine
change, no new bench numbers claimed.

## Hypotheses

Written before running any check below (CLAUDE rule 12).

- s374 sampler: `tools/` has no sampler-specific CI check;
  the top-k exactness/gain evidence lives only in
  `archive/bench-sampler/` runs [VM t1], so a sampler regression in
  the candidate would not fail CI. Expect: grep finds no
  `check_*sampler*` and no sampler step in `ci.yml`.
- s375 loader: `tools/check_fuzz.py` (GGUF subset incl. s269
  strict cases) passes locally [VM t1] in seconds, exit 0,
  because it is green in CI on recent merges.
- s376 tokenizer: `tools/check_tokenizer_compare.py` passes
  locally [VM t1], exit 0, but by construction it cannot
  verify ids against llama.cpp/HF (synthetic golden only);
  external golden remains the open gap.
- All three: shipped pointer still `engine-v17` in docs;
  candidate fixes (top-k, GGUF strict/opt/shape) remain
  unshipped until promotion.

## s374 sampler audit

- Candidate `select_topk_masked`
  (`engine-v19-kvauto/engine.rt:6787`): exact threshold-select,
  ties by ascending id, active only `temp>0, 0<top_k<=256`
  (`:6857`); k0/k>256/greedy keep v17 paths (controls in
  archive/bench-sampler paired ~1.0 [VM t1]).
- Evidence stands: seeded-identical in every archive/bench-sampler
  run (s193/s274/s297/s321/s352; s365 final2 direction held,
  magnitude compressed under contention — does not supersede
  s321/s352 1.75–1.81× paired temp decode [VM t1]).
- **Gap (real):** CI runs `sampler/` reference-oracle tests
  (27 tests, re-run OK [VM t1], 82.5s) but nothing in CI
  exercises the engine's `select_topk_masked` itself — no
  `tools/check_*sampler*`, no engine-binary sampler gate.
  A candidate sampler regression would pass CI and only
  show in a manual archive/bench-sampler run. Cheapest close: a
  model-free needle/exactness check is weak; the honest gate
  is a seeded gen_sha temp run, which needs the model —
  same class as QA/ppl spot checks, i.e. manual/Colab, not
  python CI. Recorded, not fixed here.
- Assumes finite generatable logits (stated in code);
  guards (s208) reject NaN temp, not NaN logits.

## s375 loader audit

- `tools/check_fuzz.py` re-run [VM t1]: **ALL PASS 0.5s** —
  tokenizer smoke 378 texts; GGUF smoke 433 cases,
  263 parsed / 170 clean-rejected, incl. s269 strict subset
  (duplicate key/name, overlapping extents reject; adjacent
  parse) through the reference parser.
- Candidate stack closes the s236 gaps in order: duplicate/
  overlap (s240, 6 flips), opt_* wrong-type + unimplemented
  semantic keys (s276, +11), quantized `ne0%256` shape policy
  (s299, +4) = 21 probe flips, rest unchanged; valid model
  bit-identical both KV modes. None shipped — v17 still
  accepts the gap cases.
- Remaining loader debt is policy, not crashes: 0 crashes in
  s206 (125) + s237 (50) engine fuzz; huge `context_length`
  accepted (cap only), padding_token_id unchecked, v2 GGUF
  accepted, head_count_kv omission hard-rejects. Each is a
  strict-vs-compatible call for Jon at promotion, already
  pinned as characterization probes.

## s376 tokenizer audit

- `tools/check_tokenizer_compare.py` re-run [VM t1]:
  **ALL PASS** (10/10 synthetic: exact/mismatch/missing/
  extra/duplicate/malformed/wrong-schema/bool/negative).
- Real-vocab evidence stands (s207): 7,199 texts exact
  roundtrip, 0 special-id injection, Rattle == Python
  id-for-id on 578 texts, invalid UTF-8 rejected.
- **Open gap unchanged:** no llama.cpp/HF golden ids, so
  id-for-id external agreement is unverified — roundtrip
  cannot prove it. `golden_prep.py` pins our 578 rows and
  the compare harness is CI-pinned, so landing external
  goldens is a data drop, not new code. Needs a llama/HF
  run (gated with s164–s166 restore), none invented here.
- Known by-design: literal `<|im_end|>` encodes as ordinary
  bytes; specials decode to nothing; empty-think ChatML
  assembly still ordinary-text form.

## Hypotheses checked

| Hypothesis | Predicted | Measured [VM t1] | Verdict |
|---|---|---|---|
| s374 no sampler CI check | no check file/step | no `check_*sampler*`; but `sampler/` oracle tests ARE a CI step (27 tests OK) — engine `select_topk_masked` itself untested in CI | partly held; gap narrowed to engine-binary gate |
| s375 check_fuzz passes | exit 0, seconds | ALL PASS 0.5s, 433 GGUF cases | held |
| s376 tokenizer-compare passes, external gap open | exit 0; no external ids | ALL PASS 10/10; golden still outstanding | held |
| shipped pointer v17 | docs say v17 shipped | `notebooks/README.md:65` v17 shipped; candidate unpromoted | held |

Net: no new defect found in sampler/loader/tokenizer; two
standing gaps restated precisely — engine sampler has no CI
gate (model needed), tokenizer has no external golden
(llama/HF run needed). Both are gated/manual, neither
blocks the B/B+ promotion decision.
