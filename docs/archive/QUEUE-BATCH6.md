# Queue batch 6 — lean refill (s325, 2026-12-27)

Snapshot main `14c3e32`: lean waves 1–5 (s260–s319) merged,
285 done at lean-5 kanban recount; remaining old todo still
gated/stale. New evidence since batch 5: kvauto candidate
exact (s314: opt-in `--kv auto` T=4096, boundary
cap4095/4096/4097 tiny probe, real auto == f32 pin
[VM t1], default unchanged; notebook specs s323, 34 total);
shapepolicy QA 28/30 identical to v17 and ppl spot
byte-identical (s315/s316); foreign VNNI decode prototype
exact, paired c_matvec median 0.670/0.637 [VM t1], layout
1.417× (s317) — s305 gate (1) met at prototype level, trust
still Jon's; proof-softmax harness in CI, tested-not-proved
(s318); CI audit final2 gaps: proved job dispatch-only,
notebook unexecuted, engine candidates have no CI build
(s319). Lean rule: batch 3/agent, parallel cap 4, each task
bench/test-gated, hypotheses written before any experiment
(CLAUDE rule 12). Next refill only from below, in batches of
12, after lean wave 6 (s320–s331) lands; do not duplicate
its rows (quiet/sampler/load kvauto, notebook/index/queue,
QA/ppl kvauto, long-ctx watch, VNNI gate 2, proof-rmsnorm
harness, promotion final3).

## Next 12 (proposed, not claimed)

1. Promotion execution if Jon approves (kvauto vs
   shapepolicy vs optstrict-kvguard vs combine-strict) —
   gate: PROMOTION-CHECKLIST identity suite, notebook
   rule-11 flip (34 specs), rollback noted; no promote on
   contended numbers, `--kv auto` stays opt-in unless Jon
   picks a default threshold.
2. Candidate CI build (cheapest s319 gap) — gate: latest
   candidate dir builds unproved in CI, simplify-note count
   ≤ spec allowance, gen_sha pin checked where a model is
   available; no proved contract weakened.
3. Colab notebook actual run (34 specs, kvauto trio
   first) — gate: [Colab tN] paired ratios, gen_sha pins
   `6f9867799d6f`/`4a9dee8c4031`, `-auto` resolves f32 at
   cap256, outputs recorded not baked in.
4. Long-ctx kvf16 ctx4096 AB/BA when memory frees
   (s273/s290 MemAvailable-blocked) — gate: ≥2 paired
   rounds [VM t1], RSS exact (−448 MiB at ctx4096),
   hypotheses first; prices `--kv auto` T=4096 above-T.
5. VNNI decode integration if foreign-C trust granted or
   upstream surface lands — gate: s317 paired c reproduced
   in-engine [VM t1], bit-identical gen_sha, layout bytes
   priced, labelled-unproved boundary explicit; re-gate
   speculative verify c against the faster decode (s303).
6. llama.cpp restore execution if download authorised —
   gate: s164/s165/s166 diffs vs pinned ggml, same
   machine/threads, interleaved.
7. Upstream asks filing (6 drafts) if Jon approves — gate:
   filed links recorded, no ask weakened; VNNI/CPUID
   surface and vector cast first (s305/s302/s317 evidence).
8. Speculative draft-model re-gate only if draft download
   authorised — gate: re-price vs current decode (verify
   c ≈3.3 if VNNI N=1 lands, s303), acceptance α measured,
   break-even α≈0.57 at c=2.169 stated before run.
9. Dispatch autotune in-engine if CPUID surface lands —
   gate: forced-rung exactness (s278) + auto picks match
   s279 stability (decode VNNI-256 10/10), overhead ≤40 ms.
10. Queue hygiene execution — gate: Jon approves
    duplicate/stale choices in QUEUE-HYGIENE.md first
    (s69≡s167, s99≡s178, stale archive); no Gofile deletion
    without Jon.
11. Phone NEON pack run if device available — gate:
    asimddp check, oracle suites on-device, [phone] label,
    no cross-machine comparison.
12. Proved-crate compile/CI if upstream f32 lemmas land
    (draft s282) — gate: q8k-quantize crate builds proved,
    harness vectors (s281) green in CI, no contract
    weakened; proof harnesses (s306/s318) stay
    tested-not-proved until then.

Gated, do not claim: s32/s136/s140 (commandcode), model
downloads (Qwen 3.5/3.8; Qwen4 per CLAUDE rule 10
authorisation only), phone without device, Gofile deletion,
llama restore / upstream filing / promotion / foreign-C
trust without Jon approval, execution-risk worktrees
s155/s175/s196/s209 without Jon go-ahead.
