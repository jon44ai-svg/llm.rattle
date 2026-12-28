# Queue batch 7 — lean refill (s349, 2026-12-27)

Snapshot main `7387a39`: lean waves 1–7 (s260–s343) merged,
309 done / 26 todo / 2 doing (commandcode s136/s140) /
6 blocked at lean-7 recount; old todo still gated/stale, so
todo >10 does not mean claimable (CLAUDE rule 7 refill fires
only at ≤10 — this batch is the claimable pool, not a refill).
New evidence since batch 6: quiet kvauto COMPLETE dec paired
1.040 [1.008, 1.076] f32 / 0.960 f16 [VM t1] (s332, attempt8);
candidate CI build + notebook CI check close s319 gaps 2–3
(s333/s334, audit s347: 25 cells, 34 specs, not run in Colab);
promotion execution runbook + prep gate PASS (s335); long-ctx
memory-blocked 4th time (s336); VNNI integration design (s337,
trust Jon's); upstream filing packet order 01→06→03 (s338);
draft re-gate break-even α≈0.73 vs VNNI decode (s339);
dispatch autotune engine design (s340); queue hygiene dry-run
prep, 11 unique retirements todo 26→15 (s341); phone NEON pack
final, oracle PASS [VM], no phone numbers (s342); proved-CI
audit wired (s343). Lean rule: batch 3/agent, parallel cap 4,
hypotheses before any experiment (rule 12). Next refill only
from below, in batches of 12, after lean wave 8 (s344–s355)
lands; do not duplicate its rows.

## Next 12 (proposed, not claimed)

1. Promotion execution if Jon approves (optstrict-kvguard
   recommended vs kvauto successor) — gate: PROMOTION-EXECUTION
   runbook, pointer-flip-only PR, notebook rule-11 flip,
   identity suite, rollback noted; `--kv auto` T=4096 opt-in
   settled only if kvauto form chosen.
2. Colab notebook actual run (34 specs, kvauto trio first) —
   gate: [Colab tN] paired ratios, gen_sha pins
   `6f9867799d6f`/`4a9dee8c4031`, outputs recorded not baked
   in; ggml ratio only same-session interleaved.
3. Long-ctx kvf16 ctx4096 AB/BA on idle VM/Colab (not during
   parallel waves; s336) — gate: MemAvailable ≥1.59 GiB,
   ≥2 paired rounds labelled, RSS exact, hypotheses first.
4. VNNI decode integration if foreign-C trust granted or
   upstream CPUID/`vpdpbusd` lands — gate: VNNI-INTEGRATION
   exactness/quiet/ASan gates, 1.417× layout priced,
   labelled-unproved boundary; re-gate speculation after.
5. Upstream filing 01→06→03 if Jon approves (FILING-PACKET)
   — gate: filed links recorded, freshness amendments in,
   `advise_pages` lead-with-null or held.
6. llama.cpp restore execution if download authorised —
   gate: s164/s165/s166 diffs vs pinned ggml, same
   machine/threads, interleaved.
7. Queue hygiene execution if Jon approves s341 dry-run —
   gate: 11 retirements exactly as printed, drift refusal
   honoured; Gofile deletion separate Jon approval.
8. Phone NEON pack run on Jo's realme — gate: asimddp check,
   oracle suites on-device, [phone] label, manifest sha256;
   no cross-machine comparison.
9. Dispatch autotune in-engine if CPUID surface or trust
   lands (s340 design) — gate: forced-rung exactness, auto
   picks match s279, overhead ≤40 ms, scalar kill-switch.
10. Speculative draft only if denominator settled (VNNI
    decode in/out) AND draft download authorised — gate:
    break-even α≈0.73 at c≈2.94 stated before run (s339),
    acceptance measured, prompt-lookup stays NO-GO.
11. Proved-crate compile/CI if upstream f32 lemmas land
    (draft 06) — gate: q8k-quantize builds proved, s281
    harness vectors green, no contract weakened; harnesses
    stay tested-not-proved until then.
12. Prefill matmat next kernel step (52.8% of ggml [VM t1]
    is still the main gap) — gate: hypotheses first, paired
    same-round ratio [VM t1] or quiet, bit-identical gen_sha;
    derive from perf-matmat/perf-vnni evidence, no busywork.

Gated, do not claim: s32/s136/s140 (commandcode), Qwen
3.5/3.8 downloads (Qwen4 per CLAUDE rule 10 authorisation
only), phone without device, Gofile deletion, llama restore /
upstream filing / promotion / foreign-C trust without Jon
approval, execution-risk worktrees s155/s175/s196/s209
without Jon go-ahead.
