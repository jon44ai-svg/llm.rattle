# EAGLE-3 heads for Qwen on HF — check before training (s769)

Wave6, 2027-01-01. Jo approved $0, **no downloads**: Hugging Face API
metadata/search only (model search + per-repo metadata/config listing).
No engine, Quill, KV, or proved files touched. Question: does a usable
pretrained EAGLE-3 draft head already exist for a Qwen size we ship
(Qwen3-0.6B primary; 1.7B/4B secondary), and if we must train, what head
architecture is preferred?

## Local economics this is judged against (prior rows, not re-measured)

- Verify cost: c(3) = 1.534 decode steps [VM EPYC-9D25 t1] (s775);
  c(4) ≈ 2.94 vs the foreign-VNNI decode denominator, break-even draft
  acceptance α ≈ 0.73 at k=4 (s339, `docs/DEAD-ENDS.md` #10).
- Prompt-lookup (1.20 tok/round) and suffix drafting (s775, est. ≤1.006×
  on prose) are dead; only a real learned drafter with measured α above
  break-even reopens speculation.
- Expected tokens/pass for draft length k, per-token acceptance α:
  E = (1 − α^(k+1)) / (1 − α). Speedup = E / (c(k) + k·d), where d is
  draft-step cost in target-decode-step units. At k=3, c=1.534:
  α=0.75 → E=2.73, speedup 1.49× at d=0.10 but only 1.08× at d=0.33;
  α=0.65 → E=2.35, 1.28× at d=0.10, 0.93× (kill) at d=0.33.
  So draft-step cost d, not α alone, decides this on a 0.6B target.
- The lm_head trap at 0.6B: Qwen3 vocab 151,936 × hidden 1,024 ≈ 156M
  params — a full-vocab draft projection reads ~1/3 of a whole 0.6B
  target step (390.8 MB/tok, s785) per drafted token, i.e. d ≳ 0.3
  before the draft layer itself. A pruned draft vocabulary is therefore
  mandatory at this size, not an optimisation.

## Hypotheses

Written and committed before any HF query (rule 12).

- H1 (existence, family): HF hosts pretrained EAGLE-3 heads for Qwen3
  from the EAGLE/SpecForge ecosystem, but concentrated on larger sizes
  (8B/14B/32B class). Pass: ≥1 repo whose metadata/config names a Qwen3
  target; fail if search returns only EAGLE-1/2 or non-Qwen heads.
- H2 (exact match, shipped size): no head exactly matches the shipped
  Qwen3-0.6B target (hidden 1,024, vocab 151,936, same tokenizer), so
  0.6B would require training; a 4B (hidden 2,560) or 1.7B (hidden
  2,048) match is more likely than 0.6B. Pass/fail per size from config
  metadata (hidden size / target model name), never from repo title alone.
- H3 (metadata sufficiency): for any candidate, HF metadata alone
  (config.json fields via API, file list + sizes, license, last-modified,
  downloads) suffices to judge compatibility and download cost without
  downloading weights. Fail if configs omit hidden/draft-vocab fields.
- H4 (draft-vocab pruning): usable EAGLE-3 heads declare a pruned draft
  vocabulary (order 32k) rather than the full 151,936, keeping the draft
  projection ≤ ~35M params at hidden 1,024. Fail if candidates project
  full vocab (d ≳ 0.3 at 0.6B → economics above kill it).
- H5 (preferred architecture if training): a 1-layer EAGLE-3-style head
  (low/mid/high feature fusion → one decoder layer, direct token
  prediction, shared/frozen target embedding, pruned draft vocab,
  training-time-test multi-step unroll) beats the alternatives for us —
  Medusa-style parallel heads (lower α, no feature fusion), MTP modules
  (heavier, target must ship them; Qwen3-0.6B ships none here), and a
  separate small draft model (full second model step, d too large at
  0.6B). Judged on α potential per unit d and CPU-portability of the
  ops, not on GPU serving numbers.

## Method

HF API only: `GET /api/models?search=...` variants (EAGLE Qwen,
EAGLE-3 Qwen3, SpecForge Qwen, eagle3 qwen) and
`GET /api/models/<id>` (+ `?blobs=true` file sizes, config via
`/raw/main/config.json` text) for shortlisted repos. No weight files
fetched. Queries, counts, and candidate table recorded below verbatim
enough to reproduce.

<!-- RESULTS BELOW, appended after queries; hypotheses above unedited. -->
