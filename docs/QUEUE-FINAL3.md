# Queue final3 (s390, 2026-12-27)

Snapshot: main `5073ed9`, lean waves 1–10 merged. Board
recount (last line per id wins): **347 done / 26 todo /
0 doing / 6 blocked, 379 total**. Supersedes QUEUE-FINAL2
(s379) snapshot only; its gate-ordered next-12 stands.

Delta vs s379 (335/26/0/6): lean10 s368–s379 done (+12) —
prefill matmat spike (blocked-8 stream paired 3.25/2.51×
vs per-token, exact [VM t1 contended], foreign-C trust
still Jon's), decode/attention/KV + sampler/loader/
tokenizer audits, CI speed audit (proof suites 88% of
timed local steps [VM t1], no workflow change), index
final4. Doing remains empty; no lane is mid-flight on
this snapshot. Todo unchanged at 26, so CLAUDE rule 7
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
gap (52.8% of ggml [VM t1]) — next rung B=16 + quiet rerun
of perf-prefill4, hypotheses first (rule 12), paired ratio
+ bit-identical gate. Everything else waits on its named
gate in QUEUE-FINAL; minting micro-rows to look busy would
violate rule 7's no-busywork clause.
