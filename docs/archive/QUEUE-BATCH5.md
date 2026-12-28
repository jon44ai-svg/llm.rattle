# Queue batch 5 — lean refill (s313, 2026-12-27)

Snapshot main `56bd49a`: lean waves 1–4 (s260–s307) merged,
273 done at lean-4 kanban recount; remaining old todo still
gated/stale. New evidence since batch 4: quiet optstrict bench
COMPLETE (s296: dec paired 1.033 f32 / 0.954 f16 [VM t1] —
no f32 regression, f16 short-ctx cost real, f16 default-on
short-ctx unsupported); shapepolicy candidate exact both modes,
21 probe flips (s299, notebook spec s311, index s312); VNNI
verify gate PASS reproducible c_step_est 2.174/2.177 ≤ 2.2
[VM t1] (s302), prompt-lookup speculation still NO-GO (s303);
hugepage arena stream benefit null 1.003 paired (s304) —
`advise_pages` priority drops below VNNI decode. Lean rule:
batch 3/agent, parallel cap 4, each task bench/test-gated,
hypotheses written before any experiment (CLAUDE rule 12).
Next refill only from below, in batches of 12, after lean
wave 5 (s308–s319) lands; do not duplicate its rows.

## Next 12 (proposed, not claimed)

1. Promotion execution if Jon approves (shapepolicy vs
   optstrict-kvguard vs combine-strict) — gate:
   PROMOTION-CHECKLIST identity suite, notebook rule-11 flip
   (31 specs), rollback noted; no promote on contended numbers.
2. Long-ctx kvf16 ctx4096 AB/BA when memory frees (s273/s290
   MemAvailable-blocked) — gate: ≥2 paired rounds [VM t1],
   RSS exact (−448 MiB at ctx4096), hypotheses first.
3. Colab notebook actual run (31 specs, shapepolicy pair
   first) — gate: [Colab tN] paired ratios, gen_sha pins
   `6f9867799d6f`/`4a9dee8c4031`, outputs recorded not baked in.
4. llama.cpp restore execution if download authorised —
   gate: s164/s165/s166 diffs vs pinned ggml, same
   machine/threads, interleaved.
5. Upstream asks filing (6 drafts) if Jon approves — gate:
   filed links recorded, no ask weakened; VNNI/CPUID surface
   and vector cast first (s305/s302 evidence).
6. VNNI decode integration if foreign-C trust granted or
   upstream surface lands — gate: vnni512 N=1 c_matvec
   0.606/0.614 [VM t1] reproduced in-engine, bit-identical
   gen_sha, labelled-unproved boundary explicit.
7. `--kv auto` default threshold if Jon picks a value
   (design s301, candidate s314) — gate: boundary ctx
   identity table, default-change only on Jon's number;
   short-ctx f16 cost (s296) priced into the choice.
8. Speculative draft-model re-gate only if draft download
   authorised — gate: re-price vs current decode (if VNNI
   N=1 lands, verify c ≈3.3, s303), acceptance α measured,
   break-even α≈0.57 at c=2.169 stated before run.
9. Dispatch autotune in-engine if CPUID surface lands —
   gate: forced-rung exactness (s278) + auto picks match
   s279 stability (decode VNNI-256 10/10), overhead ≤40 ms.
10. Queue hygiene execution — gate: Jon approves
    duplicate/stale choices in QUEUE-HYGIENE.md first
    (s69≡s167, s99≡s178, stale archive); no Gofile deletion
    without Jon.
11. Phone NEON pack run if device available — gate: asimddp
    check, oracle suites on-device, [phone] label, no
    cross-machine comparison.
12. Proved-crate compile/CI if upstream f32 lemmas land
    (draft s282) — gate: q8k-quantize crate builds proved,
    harness vectors (s281) green in CI, no contract weakened.

Gated, do not claim: s32/s136/s140 (commandcode), model
downloads (Qwen 3.5/3.8; Qwen4 per CLAUDE rule 10 authorisation
only), phone without device, Gofile deletion, llama restore /
upstream filing / promotion / foreign-C trust without Jon
approval, execution-risk worktrees s155/s175/s196/s209 without
Jon go-ahead.
