# Queue final2 (s379, 2026-12-27)

Snapshot: main `5ab7f63`, lean waves 1–9 merged. Board
recount (last line per id wins): **335 done / 26 todo /
0 doing / 6 blocked, 367 total**. Supersedes QUEUE-FINAL
(s361) snapshot only; its gate-ordered next-12 stands.

Delta vs s361 (321/26/2/6): lean9 s356–s367 done (+12),
commandcode s136/s140 done (+2, threadpool + false-sharing
docs landed) — doing is now empty, no lane is mid-flight
on this snapshot. Todo unchanged at 26, so CLAUDE rule 7
refill (fires only at todo ≤10) still does not fire; the
26 remain mostly gated/stale (s32 commandcode lane;
s69≡s167, s99≡s178 duplicates; s96–s104+s177 stale Colab/
Gofile; Qwen3.5/3.8 downloads unauthorised, Qwen4 per
rule 10; s179/s180 phone). Blocked unchanged: s38/s42
(claude), s155/s175/s196/s209 (execution-risk, Jon
go-ahead). No rows added, retired, or edited by this row;
hygiene execution stays Jon-gated (s341 dry-run, 11
retirements → todo 26→15 if approved, still above the
refill threshold).

Claimable without a Jon/device/download decision: only
prefill-matmat-class kernel work derived from the measured
gap (52.8% of ggml [VM t1]), hypotheses first (rule 12),
paired ratio + bit-identical gate. Everything else waits
on its named gate in QUEUE-FINAL; minting micro-rows to
look busy would violate rule 7's no-busywork clause.
