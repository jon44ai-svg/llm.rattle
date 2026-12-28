# Queue final (s361, 2026-12-27)

Snapshot: main `e3a5d12`, lean waves 1–8 merged. Board at
lean-8 recount: **321 done / 26 todo / 2 doing / 6 blocked,
355 total** (doing = commandcode s136/s140; blocked includes
execution-risk s155/s175/s196/s209). CLAUDE rule 7 refill
fires only at todo ≤10 — at 26 it does not fire, and most of
the 26 are gated/stale, so todo count overstates claimable
work. This file is the final claimable-pool statement, not a
refill: no rows added, no padding. Supersedes QUEUE-BATCH7
(s349) only in snapshot; its next-12 stands, re-gated below.

## What is actually next (all gated, in order)

| # | Work | Gate that must clear first |
|---|---|---|
| 1 | Promotion execution (B+ kvauto if `--kv auto` T=4096 opt-in accepted, else B optstrict) | Jon's decision (s344); then PROMOTION-EXECUTION runbook + rule-11 notebook flip |
| 2 | Colab notebook actual run, 34 specs | Colab session; [Colab tN] labels, gen_sha pins, ggml only same-session interleaved |
| 3 | Long-ctx KV-f16 ctx4096 AB/BA | Idle VM/Colab, MemAvailable ≥1.59 GiB; hypotheses first (rule 12) |
| 4 | Foreign VNNI decode integration | Jon foreign-C trust call or upstream CPUID/`vpdpbusd`; VNNI-INTEGRATION gates; do not bundle with promotion |
| 5 | Upstream filing 01→06→03 | Jon approval (FILING-PACKET s338); `advise_pages` lead-with-null or held |
| 6 | llama.cpp restore → s164/s165/s166 diffs | Download authorisation; pinned restore (LLAMA-RESTORE) |
| 7 | Queue hygiene execution (11 retirements) | Jon approves s341 dry-run output; Gofile deletion separate approval |
| 8 | Phone NEON pack on realme | Jo's device; [phone] label, manifest sha256, no cross-machine claims |
| 9 | Dispatch autotune in-engine | CPUID surface or trust call (s340 design) |
| 10 | Speculative draft | Denominator settled (VNNI in/out) AND draft download authorised; break-even α≈0.73 at c≈2.94 (s339) |
| 11 | q8k-quantize proved crate | Upstream f32 lemmas (draft 06); no contract weakened |
| 12 | Prefill matmat next kernel | Ungated but must derive from measured gap (52.8% of ggml [VM t1]); hypotheses first, paired ratio, bit-identical gate |

Item 12 is the only row claimable without a Jon/device/
download decision; everything above it waits on a named
gate. Claiming gated rows early, or minting micro-rows to
look busy, would violate rule 7's no-busywork clause.

## Do not claim

s32/s136/s140 (commandcode lane); Qwen 3.5/3.8 downloads
(Qwen4 only per CLAUDE rule 10 authorisation); phone work
without device; Gofile deletion; llama restore / upstream
filing / promotion / foreign-C trust without Jon approval;
execution-risk worktrees s155/s175/s196/s209 without Jon
go-ahead. Duplicate/stale todo rows (s69≡s167, s99≡s178,
s96–s104+s177 stale) retire only via item 7.
