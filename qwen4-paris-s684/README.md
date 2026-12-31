# s684/s729 — Qwen4 real-35B Paris sequence

Jon go-aheads 2026-12-31 08:23 IST ("execute llm.rattle main
d5972e3, keep polling RAM gate for Paris") and 08:27 IST after the
execution-risk notice ("execute llm.rattle main d5972e3 repo code
in the qwen4-paris worktree, despite the execution-risk check").
Worktree branch `quill/qwen4-paris-s684` at main `d5972e3`, no
re-fetch. Runbook: `docs/qwen4-paris-runbook.md`. Shipped
`engine-v20-residue` untouched; no downloads/spend/promotion;
Qwen3.8 queue disabled.

Model: ggml-org Qwen4-35B-A3B Q4_K_M split, manifest
`c51f43fd87d9eb68`, sha256-verified complete 2026-12-31 02:42 IST:
shard1 10,948,032 B `3541f3a4..e972c`, shard2 27,989,660,224 B
`5adee87d..a0634`, shard3 4,897,230,240 B `70d8ede7..f5e7`,
total 32,897,838,496 B in `~/workspace/models/`.

## Hypotheses

Written 2026-12-31 ~08:30 IST BEFORE any real-file load in this
sequence (drafted 02:50 IST, committed now per rule 12).
Machine [VM AMD EPYC 9D64 t1], taskset -c 3, flock
/tmp/llm-rattle-bench.lock. RAM gates: ggml MemAvailable >=4 GiB,
candidate >=5.5 GiB sustained; at writing MemAvailable ~0.35 GiB,
Balloon ~6.15 GiB — gate closed, polling.

- H1 ggml load: b13368 loads 3-shard split `-c 512 --no-repack
  -lm mmap -lzm on --fit off`, peak RSS < 4 GiB, load+Paris wall
  2-10 min if RAM gate >=4 GiB opens. Risk: split discovery,
  balloon RAM.
- H2 ggml Paris: chat temp0 `--jinja --single-turn --reasoning
  off` answers Paris within 32 tokens.
- H3 ggml bench: pp128/tg128 r1 direction-only, expect tg128
  0.2-3 tok/s shelf/mmap streaming ~1.0 GB/token at unverified
  disk BW; pp128 slower per token. No ratio claim.
- H4 candidate --plan matches sparse prediction resident
  759/2,166,493,696 B, shelf 120/18,119,393,280 B, gather
  2/12,060,602,368 B, stream 1/540,344,320 B, RSS <256 MiB.
- H5 candidate Paris: greedy decodes Paris..., shelf 2.5 GB
  hit/miss reported, miss ~488 MB/token plan, wall 5-30 min
  prompt+16gen, scalar dispatch may dominate.
- H6 logits: teacher-forced first-token argmax agreement
  expected, max|dlogit| tolerance ~0.2 (s733: ggml Q8_0
  activation quant + s736 residual ~0.15); greedy agreement NOT
  a gate. KL/top-k reported.
- H7 RAM safety: no OOM/thrash kill, MemAvailable >300 MiB
  during runs, siblings unaffected; falsified by any kill trigger.

Pass: s684 = H1+H2+H3 recorded or exact load error; tier-B =
H4+H5+H6 reported. Kill/park per runbook section 5. If RAM gate
never opens in the ~3h poll window, that is the recorded outcome
with the balloon series in `ram-poll.log`; no load forced.

## RAM poll

See `ram-poll.log` (appended every ~5 min: timestamp,
MemAvailable kB, Balloon kB, loadavg). Prior polling 02:44-03:34
IST: MemAvailable 0.48-1.15 GiB, Balloon 5.5-6.15 GiB, gate never
opened; 08:23-08:27 IST MemAvailable 0.33-0.55 GiB, Balloon
6.15 GiB.
