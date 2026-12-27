# Queue batch 3 — lean refill (s265, 2026-12-27)

Snapshot main `349d3c7`: 222 done / 26 todo / 2 doing / 9 blocked,
259 total. The 26 todo remain gated/stale (commandcode lane,
model downloads, Qwen3.5+, phone, stale Colab/Gofile); 0 claimable.
Lean rule (Jo 18:54): batch 3–5 related tasks/agent, parallel cap 4,
no micro-tasks, each with bench/test gate. Claimed s260–s271 in
4 batches; next refill only from below, in batches of 12.

## Next 12 (proposed, not claimed)

1. Quiet paired run combine-strict both modes, loadavg1 <<1.5,
   `--wait 3600` — gate: paired ratios + gen_sha, or honest no-run.
2. kv16_load inf/NaN policy + tests — gate: guard cases pass,
   gen_sha unchanged.
3. `--kv auto` threshold design (Jon picks value) — gate: ctx
   sweep RSS/identity.
4. Notebook combine-strict spec + rule-11 on promotion — gate:
   JSON/py_compile, spec dirs exist.
5. QA + ppl corpus on combine-strict — gate: agreement vs v17,
   ppl byte-identical f32.
6. GGUF strict CI probe subset — gate: deterministic <2s in CI.
7. Producer obligations P1 machine-check order — gate: memcmp
   producers + proof obligations listed.
8. Upstream asks filing pack refresh — gate: drafts match
   current blockers, Jon approval to file.
9. Long-ctx kvf16 quiet AB/BA ctx4096 — gate: ≥2 paired rounds
   [VM t1], RSS exact.
10. Dispatch integration design vs foreign-C trust — gate:
    decision packet, no code without Jon call.
11. Hugepage arena in-engine A/B if advise_pages lands — gate:
    paired THP coverage + speed.
12. Queue hygiene execution (duplicates/stale archive) — gate:
    Jon approves choices in QUEUE-HYGIENE.md first.

Gated, do not claim: s32 (commandcode), model downloads,
Qwen3.5/3.8/4, phone s179/s180, Gofile deletion, llama.cpp
restore execution without download authorisation.
