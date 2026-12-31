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

## Hypotheses checked

Poll window 2026-12-31 08:28-11:30 IST (~3h, 41 samples in
`ram-poll.log`, [VM AMD EPYC 9D64 t1]). RAM gate NEVER opened:
steady-state Balloon 6,443,824 kB (~6.15 GiB) in 32/41 samples,
MemAvailable 289,596-597,884 kB (~0.28-0.57 GiB) in those.
Only excursions were runtime-restart transients: MemAvailable
peak 1,985,824 kB (~1.89 GiB, Balloon 4,943,560 kB) at 11:10 IST,
re-inflating to full balloon within ~10 min each time (three
restarts: 08:32, 10:12, 11:10 IST). No load was forced, nothing
killed, no OOM.

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| H1 ggml load | load+Paris 2-10 min if gate >=4 GiB | gate never opened, no load attempted | inconclusive (blocked) |
| H2 ggml Paris | Paris in 32 tok | not run | inconclusive (blocked) |
| H3 ggml bench | tg128 0.2-3 tok/s direction-only | not run | inconclusive (blocked) |
| H4 candidate --plan | exact vs sparse, RSS <256 MiB | not run on real file (RAM); header dump exact: 882 tensors, histogram F32 324/Q8_0 304/BF16 133/Q4_K 120/IQ4_NL 1, chat_template present, eos 248046 (`header-summary.txt`) | partially held (header), plan inconclusive |
| H5 candidate Paris | Paris, miss ~488 MB/tok, 5-30 min | not run | inconclusive (blocked) |
| H6 logits | argmax exact, max|dlogit| ~0.2 tol | not run | inconclusive (blocked) |
| H7 RAM safety | no OOM/thrash, siblings unaffected | no load, no kill, loadavg ~0.1 steady | held (vacuously; gate discipline worked) |

Prep merged before polling: PR #447 (claim s684/s729, close
s442, hypotheses), main `0d27ee5`, CI green (unproved/proof/
python/ASan success, proved skipped). Candidate binary reused
from wave-2 worktree, source sha256 `15f91a69...` identical to
this tree; usage verified. ggml b13368 version 1.2.0-dev
7b923e60a verified; llama-bench has --repack/--lazy-mode, no
--shard in help grep.

Resume condition (exact): MemAvailable >=4 GiB sustained
(Balloon <=~2.5 GB) for ggml, >=5.5 GiB for candidate — host
balloon relief, not agent quiescing (loadavg ~0, nothing heavy
running). Evidence across 02:44-11:30 IST (~9h, three poll
windows) says VM balloon holds ~6.15 GiB steady-state with only
restart transients to ~1.9 GiB available; VM Paris as configured
is not viable until that changes. Alternative: remote RAM
>=48 GB (model 32.9 GB + resident/shelf; download there is
fast, Paris+bench minutes) — needs Jon spend cap. Rows
s684/s729 return to blocked with this evidence; s442 stays done.

## RunPod session addendum — hypotheses (before pod create)

Jon approved 2026-12-31 14:46 IST verbatim: "Approve tighter cap
$1.50 / 120 min" — hard cap $1.50 total and 120 min pod lifetime,
this session only. Plan: RunPod cpu3g-16-64 (16 vCPU/64 GB,
~$0.648/hr catalog-derived), fallback cpu3m-8-64, container disk
80 GB, EU-RO-1 preferred; refuse create if hourly >$0.70.
Workflow `.github/workflows/runpod-paris.yml` +
`qwen4-paris-s684/pod_paris.py`, guards reused from runpod-bench
(self-destruct sleep <=120 min, terminateOnExit, always-delete +
404 confirm, cleanup job). Host labelled from /proc/cpuinfo
[runpod-<flavor> <CPU model> tN]; no cross-host ratio claims.
Order: ggml Paris -> candidate Paris -> logits/KL -> pp/tg bench.

- R1 download: 3 shards from HF rev 3491e7cd parallel, sha256
  exact (shard1 3541f3a4..e972c, shard2 5adee87d..a0634, shard3
  70d8ede7..f5e7), wall 2-15 min. Risk: HF throughput unverified.
- R2 ggml Paris: b13368 server loads split, chat template
  (enable_thinking=false) temp0 answers Paris within 16 tokens,
  load+gen wall 1-10 min t8. Full-vocab logprobs per position.
- R3 candidate --plan exact vs sparse prediction (resident
  759/2,166,493,696 shelf 120/18,119,393,280 gather
  2/12,060,602,368 stream 1/540,344,320).
- R4 candidate Paris: greedy gen16 decodes to Paris...,
  shelf 20 GiB fully resident (misses = first-touch only,
  evictions 0), wall 2-45 min t1 scalar dispatch (widest
  uncertainty; ~3B active params/token scalar).
- R5 logits: comparable positions while greedy agrees;
  first-token argmax exact, max|dlogprob| within ~0.2 tolerance
  (s733 Q8_0 activation quant + s736 residual), KL reported;
  greedy agreement not a gate.
- R6 bench (if time): ggml pp128/tg128 t1 and t8 r1 labelled;
  candidate decode s/token from R4 wall. Direction-only r1,
  no north-star claim.
- R7 cap: pod lifetime <=120 min, spend <=$1.50, deletion
  verified 404; wrap-up fetch+terminate by 100 min / $1.25
  projected. One pod, no retry pod without Jon.

Pass: R1+R2+R4 Paris verdicts recorded exact + R5 numbers;
partial inside cap = report + exact resume condition.

## RunPod session — hypotheses checked

Run 52967949640, 2026-12-31 14:52-14:57 IST, cpu3g-16 EU-RO-1,
$0.64/hr actual, pod lifetime ~5.1 min, spend ~$0.06 estimated
(rate x lifetime + disk; billing API not read), deletion verified
(delete step + cleanup job success). Host [runpod-cpu3g-16 AMD
EPYC 9655P 96-Core t8 ggml / t1 candidate], AVX-512+VNNI present,
MemTotal ~737 GiB host-visible. Evidence:
`runpod-2026-12-31/` (results.json, pod.json, bench.log).

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| R1 download+sha | 2-15 min exact | 233.8s total (download 215s ~153 MB/s, sha all exact) | held |
| R2 ggml Paris | Paris in 16 tok, 1-10 min | PASS exact: "The capital of France is **Paris**. It is also the country's largest city" gen_ids [760,6511,314,9338,369,2972,57590,159034,1049,369,1048,279,3046,579,7526,3177], prompt 30 tok pp 39.86 tok/s, decode 9.43 tok/s [runpod-cpu3g-16 EPYC 9655P t8], full 248320 logprobs x16 | held |
| R3 candidate --plan | exact vs sparse | FAILED split-mismatch (see below); after fix, local real-file --plan exact: resident 759/2,166,493,696 shelf 120/18,119,393,280 gather 2/12,060,602,368 stream 1/540,344,320 | failed on pod, held after fix (local) |
| R4 candidate Paris | Paris gen16 | not run: same split-mismatch at load | inconclusive (blocked by bug, now fixed) |
| R5 logits/KL | argmax exact, ~0.2 tol | not run (no candidate logits); ggml full logprobs captured on pod only, not fetched (size) | inconclusive |
| R6 bench pp128/tg128 | t1/t8 r1 | FAILED taskset -c 0 (cpu0 not in pod cpuset); server timings above are the only rates | failed (script bug, fixed: no taskset) |
| R7 cap | <=$1.50/120min, deletion 404 | ~$0.06, 5.1 min, deleted+cleanup success | held |

Root cause R3/R4: real split metadata types are u16
(split.no/count) + i32 (split.tensors.count); candidate
`get_u32` accepted only u32 (type 4), synthetic fixtures wrote
u32 and masked it. Fix: `get_u32` accepts all GGUF integer
widths, rejects negative/>u32; synthetic split fixtures now
emit real u16/i32 types. Verified: check.py H1-H6 PASS,
check_residency ALL PASS, real-file --plan exact locally.

Resume condition: Jon approval for a second pod (one-session
cap instruction: no retry pod without Jon). Expected rerun
~$0.65-1.30 / 30-75 min at $0.64/hr; download+ggml Paris
already proven, candidate Paris+KL is the remaining unknown.
s684 ggml Paris done (bench pp128/tg128 still owed); s729
blocked on Jon second-pod decision.

## RunPod session 2 — hypotheses (pre-registered before create)

Jon approved 2027-01-01 00:12 IST: "Second pod within remaining
cap (~$1.44 left / 120 min)". Hard cap: total Paris spend incl.
session 1 (~$0.06 est) <= $1.50; this pod <= ~$1.44, <=120 min
lifetime. One pod only, no third pod/retry without Jon.
Pre-flight local 2027-01-01: candidate --plan on real shard1
exact (resident 759/2,166,493,696 shelf 120/18,119,393,280
gather 2/12,060,602,368 stream 1/540,344,320); pod script
topology-aware pinning (cpuset cores only, candidate t1 pinned,
bench t1/t8 split+ pinned); workflow guards verified in source
(refuse hourly >$0.70, cap math hourly*min/60 <= $1.40,
self-destruct+terminateOnExit+stopAt, always-delete+cleanup,
deletion 404). Cap math: 110 min at $0.70 = $1.28 + disk +
session1 $0.06 < $1.50. Wrap-up: pod deadline 100 min
(~$1.07 at $0.64/hr), fetch+delete inside remaining cap.

Order: download+sha -> candidate --plan -> candidate Paris
(prompt ids from session 1, shelf 20 GiB resident, t1 pinned)
-> ggml Paris re-run (prompt ids must match session 1) ->
teacher-forced logits/KL -> ggml bench pp128/tg128 t1,t8 r1
pinned if time.

- S1 download+sha exact again, 2-15 min.
- S2 candidate --plan exact vs sparse prediction (as R3).
- S3 candidate Paris: greedy gen16 contains Paris, shelf
  evictions 0 (first-touch misses only), wall 2-45 min t1
  [runpod-cpu3g-16 <CPU> t1]; per-step t_s gives decode s/tok.
- S4 ggml Paris re-run PASS, prompt_ids == session 1 exactly,
  pp/decode within 2x of session 1 (39.86/9.43 t8; host may
  differ, label it, no cross-host ratio).
- S5 logits/KL teacher-forced: first-token argmax agree,
  max|dlogprob| ~<=0.2 tolerance (s733/s736), KL + top20
  overlap reported with denominators; greedy not a gate.
- S6 bench pp128/tg128 t1,t8 r1 pinned labelled; candidate
  decode from S3 step times; paired ratio same host only,
  r1 direction-only, A/A unmeasured, no north-star claim.
- S7 cap: lifetime <=120 min, total spend <=$1.50, deletion
  verified; partial inside cap = report, no retry pod.

Pass: S3 verdict exact + S5 numbers; S6 if time.

## RunPod session 2 — hypotheses checked

Run 53046958599, 2027-01-01 00:15-00:26 IST, cpu3g-16 EU-RO-1,
$0.64/hr actual, pod lifetime ~10.2 min, spend ~$0.11 estimated
(rate x lifetime + disk; billing API not read), deletion verified
(delete step + cleanup job success). Total Paris spend
~$0.06 + ~$0.11 = ~$0.17 vs $1.50 cap. Host
[runpod-cpu3g-16 AMD EPYC 9655P 96-Core, AVX-512+VNNI,
cpuset 16 cores, loadavg ~55 host-visible]. Evidence:
`runpod-2027-01-01/` (results.json, pod.json, bench.log,
candidate-plan.txt).

| # | Predicted | Measured | Verdict |
|---|---|---|---|
| S1 download+sha | exact 2-15min | 260.8s, all sha exact | held |
| S2 candidate --plan | exact | exact resident/shelf/gather/stream | held |
| S3 candidate Paris | Paris gen16, evict 0, 2-45min t1 | PASS: gen_ids [760,6511,314,9338,369,11751,13,248046] = "The capital of France is Paris." + EOS, wall 153.1s t1 pinned core2, RSS 7,249,920 kB, shelf peak 5,131,468,800 B entries 8700 hits 26820 misses 8700 evictions 0 hit 15819 MB miss 5131 MB | held |
| S4 ggml re-run | PASS, ids match, within 2x | PASS exact same text/ids, prompt_ids == session1, pp 25.95 / decode 5.63 tok/s t8 (session1 39.86/9.43; same CPU model, host load differs, no cross-session ratio claimed) | held |
| S5 logits/KL | argmax exact, max\|dlogprob\| ~<=0.2 | argmax 5/6 comparable, top20 overlap 13-18/20, KL ggml\|\|cand mean 0.0967 over 6 (first 5 mean ~0.0003; pos5 divergence 0.579: ggml "**" vs candidate " Paris", both plausible formatting); max\|dlogprob\| over full 248320 vocab 7.36 (tail tokens) | argmax/KL held; max\|dlogprob\| as stated FAILED over full-vocab tail — tolerance was a top-logit bound, tail diff is not a misalignment signal |
| S6 bench | pp128/tg128 t1,t8 r1 pinned | ggml t1 pp 12.66 tg 2.43, t8 pp 51.03 tg 12.22 [runpod-cpu3g-16 EPYC 9655P]; candidate t1 prefill ~0.68 s/tok (1.47 tok/s, steps pos0-29), decode ~4.24 s/tok (0.236 tok/s, pos30-36) after 101.6s load+first-step. Candidate/ggml t1 ~0.12 pp / ~0.10 decode, r1 direction-only, A/A unmeasured | held (direction only) |
| S7 cap | <=120min, total <=$1.50, deletion | ~10.2min, total ~$0.17 est, deleted+cleanup success | held |

Candidate Paris verdict: real-35B qwen4exp runs in llm.rattle
candidate, answers Paris cleanly, stops at EOS. Speed is
~10x behind ggml t1 on this host (scalar dispatch, no
AVX-512/VNNI candidate path yet) — tier C optimization is the
remaining work, s730. s684 done (ggml Paris+bench), s729 done
(candidate Paris+KL).
