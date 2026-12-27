# Queue final4 (s402, 2026-12-27)

Snapshot: main `30caaf7`, lean waves 1–11 merged. Board
recount (last line per id wins): **359 done / 26 todo /
0 doing / 6 blocked, 391 total**. Supersedes QUEUE-FINAL3
(s390) snapshot only; its gate-ordered next-12 stands.

Delta vs s390 (347/26/0/6): lean11 s380–s391 done (+12) —
prefill B16 exact, quiet stream paired **3.175×**
[2.973..3.305] vs per-token dot loop [VM t1] (unpack/
epilogue excluded, not integrated), prefill integration
design, VNNI prefill trust packet, EVEX-VL probe exact /
VEX SIGILL [VM t1], CI pip cache implemented (savings
unclaimed until [GH Actions] timings), parallel proof-job
design gated, index/docs/queue/summary refreshed. Doing
empty on this snapshot (lean12 claims land separately).
Todo unchanged at 26, so CLAUDE rule 7 refill (fires only
at todo ≤10) does not fire; the 26 remain mostly gated/
stale (s32 commandcode lane; s69≡s167, s99≡s178
duplicates; s96–s104+s177 stale Colab/Gofile; Qwen3.5/3.8
downloads unauthorised, Qwen4 per rule 10; s179/s180
phone). Blocked unchanged: s38/s42 (claude),
s155/s175/s196/s209 (execution-risk, Jon go-ahead). No
rows added, retired, or edited by this row; hygiene
execution stays Jon-gated (s341 dry-run, 11 retirements
→ todo 26→15 if approved, still above refill threshold).

Claimable without a Jon/device/download decision: only
prefill-matmat-class kernel work from the measured gap
(52.8% of ggml [VM t1]) — next rung is pricing the
excluded unpack/scales/epilogue parts, hypotheses first
(rule 12), paired ratio + bit-identical gate. Everything
else waits on its named gate; minting micro-rows to look
busy would violate rule 7's no-busywork clause.
