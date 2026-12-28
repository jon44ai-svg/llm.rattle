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
  **75.1%** of ggml (archive/bench-fair5).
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

## Final update — lean waves 9–10 (s391, 2026-12-27)

Board at main `5073ed9`: **347 done / 26 todo (mostly
gated) / 0 doing / 6 blocked, 379 total** (was 321 done
above). Shipped engine still **engine-v17**; nothing
promoted, no decision above taken or bundled.

- **Prefill matmat spike** (`archive/perf-prefill4/`, s368–s370):
  unproved foreign-C VNNI token-blocked matmat, exact vs
  oracle + full memcmp; stream paired medians vs per-token
  vnni512 [VM t1 contended, absolutes unquotable]:
  blocked-4 2.54/2.15×, **blocked-8 3.25/2.51×** — B=8
  beats B=4 (hypothesis failed, try B=16, quiet rerun
  owed). Prefill dispatch ≠ decode dispatch; this host
  lacks `avx_vnni`, so the 256 rung must be EVEX VL —
  probe encoding, not just "VNNI". Bound is L3 weight
  re-read + act loads, not DRAM. Not integrated;
  foreign-C trust is Jon's, same gate as VNNI decode.
- **Audits** (s371–s376): decode/attention/KV and
  sampler/loader/tokenizer state consolidated; real gaps
  named — no CI gate exercises the engine sampler itself
  (needs model), external tokenizer golden still open.
- **CI speed** (s377): proof suites+harnesses 88% of
  timed local steps [VM t1]; measure [GH Actions] step
  timings before changing workflow; no weakening.
- Final gates/docs/queue/index refreshed (s356–s367,
  s378–s379, s389–s390): full proof-softmax suite wired,
  136/136 dirs indexed, Colab still never run, long-ctx
  KV-f16 speed still owed idle VM/Colab.

Decisions owed by Jon: unchanged, the 7 above — B+
kvauto vs B optstrict first.

## Final update 2 — lean wave 11 (s403, 2026-12-27)

Board at main `30caaf7`: **359 done / 26 todo (mostly
gated) / 0 doing / 6 blocked, 391 total** (was 347 done
above). Shipped engine still **engine-v17**; nothing
promoted, no decision above taken or bundled.

- **Prefill B16 + quiet** (s380–s382): `vnni512_16` exact
  vs oracle + full memcmp; quiet-clean run4 stream paired
  vs per-token B4 2.390, B8 2.913, **B16 3.175
  [2.973..3.305] [VM t1]** — dot-loop ceiling only,
  unpack/scales/epilogue still excluded and next to price.
  Integration design ready (same foreign TU, B16 with
  tails, regime-split dispatch); trust still Jon's.
- **VNNI/dispatch final** (s383–s385): prefill trust
  packet (six gates), decode consolidation (foreign quiet
  0.694/0.690 [VM t1], speculation α≈0.73 NO-GO), EVEX
  probe: EVEX ymm/zmm `vpdpbusd` exact, VEX SIGILL —
  dispatch must probe encodings separately.
- **CI** (s386–s387): pip cache implemented both jobs,
  pins single-sourced, savings unclaimed until
  [GH Actions] timings; parallel proof-job design gated
  on critical-path evidence. No gate weakened.
- Index/docs/queue refreshed (s388–s391, s401–s402):
  136/136 dirs, duplicated INDEX header/rows deduped,
  Colab still never run, long-ctx KV-f16 speed still
  owed idle VM/Colab.

Decisions owed by Jon: unchanged, the 7 above — B+
kvauto vs B optstrict first.
