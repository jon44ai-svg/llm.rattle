# Run summary — 2026-12-27 (Jewel, lean waves)

One-day summary of the Jewel run on llm.rattle. Detail lives
in `docs/FINDINGS-2026-12-27.md`, `docs/ADOPTION-2026-12-27.md`,
`docs/PROMOTION-DECISION.md` and `docs/RELEASE-v19-candidate.md`.
All bench numbers labelled; contended absolutes are not
quotable, paired same-round ratios are the claims.

## Where it started / ended

- Shipped engine all day: **engine-v17**, Qwen3-0.6B Q4_K_M,
  unproved build. Nothing was promoted; promotion is Jon's
  call. Baseline vs ggml [VM t1]: prefill **52.8%**, decode
  **75.1%** of ggml (bench-fair5).
- Board: 120 done at run start → **321 done** after lean
  wave 8 (355 rows; 26 todo mostly gated, 6 blocked,
  commandcode s136/s140 doing — untouched).

## Biggest wins (all in unshipped candidates)

- **Top-k sampler** (threshold-select, exact incl. ties):
  temperature decode **~1.75–1.82×** paired [VM t1],
  seeded-identical; s365 final2 rerun seeded PASS +
  controls ~1.003 but magnitude compressed to 1.29–1.50×
  under severe contention — s321/s352 magnitudes stand.
- **Reachable i16 wrap fixed** (`32·15·127` overflowed in
  v17), bit-identical output, no quiet cost.
- **KV-f16** behind `--kv f16`: half the KV bytes/token,
  −229 MB RSS at ctx2048, quality parity (ppl/QA, not an
  improvement claim); short-ctx f16 decode cost is real
  (quiet 0.954–0.991), so f16 stays opt-in / long-ctx.
  Opt-in `--kv auto` T=4096 candidate exists; threshold
  policy is Jon's call.
- **GGUF strictness**: duplicate keys/tensors, overlapping
  extents, wrong-typed optional keys, unimplemented
  semantic keys, quantized `ne0 % 256` — all clean-reject.
- Guards, parallel load (t2 load ~0.55×), `--score`,
  QA 28/30 identical to v17, ppl byte-identical.

## Quiet benches [VM t1] (paired vs v17)

| candidate | pp | dec | f16 dec |
|---|---:|---:|---:|
| combine-strict (s272) | 1.012 | 1.033 | 0.991 |
| optstrict-kvguard (s296) | 1.008 | 1.033 | 0.954 |
| kvauto (s332) | 1.014 | **1.040** [1.008, 1.076] | 0.960 |

Read: no quiet regression; greedy gain small, ranges mostly
straddle 1.0 except kvauto decode. Recommendation
(s344): **B+ promote kvauto** if Jon accepts opt-in
`--kv auto` T=4096, else **B optstrict-kvguard**.
Runbook: `docs/PROMOTION-EXECUTION.md`.

## Honest nulls / closed levers

- Per-row KV Q8 fails on real K outliers — do not
  integrate; kchan128 is bytes-only, slower than f16.
- Prompt-lookup speculation NO-GO; draft re-gate vs
  foreign VNNI decode: break-even α≈0.73 (s339).
- Hugepage arena stream null quiet (1.003, s304);
  `advise_pages` priority dropped.
- Fused SwiGLU / slim Q6 / prefetch / cache blocking /
  fused QKV: no win or do-not-ship.
- Foreign VNNI decode prototype: exact, paired c_matvec
  **0.694/0.690** quiet [VM t1] (~1.45× matvec), 1.417×
  layout — priced, **not integrated**; foreign-C trust
  decision is Jon's, separate from promotion.
- Long-ctx KV-f16 speed: 4× memory-blocked honest
  no-runs (s336) — schedule idle VM/Colab.
- Colab notebook validated in CI, **never run in Colab**.

## Decisions owed by Jon

1. Promotion: B+ kvauto vs B optstrict vs hold.
2. `--kv auto` T=4096 opt-in policy (if B+).
3. Foreign VNNI decode trust (separate).
4. Upstream filing (packet ready, `docs/upstream/`).
5. llama.cpp restore/download for ggml diffs.
6. Queue hygiene execution + Gofile deletion.
7. Execution-risk worktrees s155/s175/s196/s209 go-ahead.
