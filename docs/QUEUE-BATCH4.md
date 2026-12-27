# Queue batch 4 — lean refill (s289, 2026-12-27)

Snapshot main `d5c53f9`: 249 done / 28 todo / 2 doing / 6 blocked,
285 total (lean waves 1–2, s260–s283, merged). Quiet paired bench
now COMPLETE (s272): combine-strict dec paired 1.033 f32 /
0.991 f16 [VM t1], no regression. Remaining old todo still
gated/stale; 0 claimable. Lean rule: batch 3/agent, parallel cap 4,
each task bench/test-gated. Claimed s284–s295; next refill only
from below, in batches of 12.

## Next 12 (proposed, not claimed)

1. Promotion execution if Jon approves (optstrict-kvguard vs
   combine-strict) — gate: PROMOTION-CHECKLIST identity suite,
   notebook rule-11 flip, rollback noted.
2. Quiet paired bench optstrict-kvguard both modes — gate: kv16
   guard cost priced, gen_sha exact, or honest no-run.
3. Long-ctx kvf16 ctx4096 AB/BA when memory frees (s273 blocked
   MemAvailable) — gate: ≥2 paired rounds [VM t1], RSS exact.
4. `--kv auto` threshold sweep — gate: ctx/RSS identity table,
   Jon picks value before default change.
5. QA + ppl corpus on optstrict-kvguard — gate: agreement vs v17,
   f32 ppl byte-identical.
6. Colab notebook actual run (29 specs) — gate: [Colab tN] paired
   ratios, gen_sha pins, outputs recorded not baked in.
7. llama.cpp restore execution if download authorised — gate:
   s164/s165/s166 diffs vs pinned ggml, same machine/threads.
8. Upstream asks filing (6 drafts) if Jon approves — gate: filed
   links recorded, no ask weakened.
9. Dispatch foreign-C vs upstream CPUID decision packet — gate:
   trust/risk table, no code without Jon call.
10. Hugepage arena in-engine A/B if advise_pages lands — gate:
    paired THP coverage + speed [VM t1].
11. Queue hygiene execution — gate: Jon approves duplicate/stale
    choices in QUEUE-HYGIENE.md first.
12. Phone NEON pack run if device available — gate: asimddp check,
    oracle suites on-device, [phone] label, no cross-machine cmp.

Gated, do not claim: s32 (commandcode), model downloads,
Qwen3.5/3.8/4, phone without device, Gofile deletion, llama
restore / upstream filing / promotion without Jon approval.
