# Final handoff — night 2027-01-01 (s886)

Snapshot: `origin/main` **`85a17f0`** (PR #553, s885) at handoff
claim; this doc's PR is the only unmerged piece. Shipped engine
unchanged: **engine-v20-residue**, `gen_sha 6f9867799d6f`, Paris
PASS. Nothing promoted, no default flipped all night. Detail:
`NIGHT-2027-01-01-SUMMARY.md` (s879/s883) +
`DECISIONS-JO-2027-01-01.md` (s884, defaults ready, `y` accepts).

## Merged PR range

Overnight merges on main run **#463–#553** (with gaps: superseded/
closed numbers; final wave #546 s877, #547 s871, #548 wave20 claim,
#549 s884, #550 s883, #551 s874, #553 s885; #552 not on main).
Headline landings: smallt exact-all (s868), PLD adaptive-k (s873),
int-QK+vexp spikes (s869/s872/s875), ymm/regime tier (s752/s857),
R4 lazy (s870) + quiet rerun (s885), vexp engine flag (s874),
Qwen4 C5–C10 local legs (s848–s853), board/archive hygiene
(s878/s882).

Late results after the s883 summary snapshot (`ef02c66`):
- **s885 R4 lazy quiet rerun: gate FAIL** — lazy/off decode paired
  median **0.9841** (eager 0.9722) [VM EPYC-9D25 t1, loadavg
  3.41→1.59, not fully quiet]; identity exact. R4 stays opt-in;
  do not promote on s848/s870 numbers alone.
- **s874 `--vexp` flag (default off): park opt-in** — ctx2048 dec
  **1.078x** PASS, ctx512 1.016x FAIL, KL bounded vs attn-w
  baseline; gen ids exact in bench.
- **s871 rung guard REJECTED** — exact TU wins every rung incl.
  r31; smallt flip needs no guard.
- **s877 intQK+vexp+q8res engine copy** merged (PR #546), flag
  default-off; see its README for e2e verdict before any default.

## Board

At `85a17f0`: **765 done / 90 todo / 16 doing / 13 blocked**
(884 rows). This PR appends closures for merged-but-stale jewel
rows s874/s877/s883/s884/s885 + s886 itself → **771 / 90 / 11 / 13**
(885 rows) once merged. Remaining `doing`: s622, s628, s686,
s696, s710, s716, s771, s848, s880, s881, s882 (artefact: cleanup merged PR #545, own row never closed). Blocked: s38, s42, s155, s175, s209 (old
fences) + Qwen4 s730/s738/s742/s849–s853 (Jo cap/parity calls).

## Spend

This handoff: **$0** (Jo approved). Night known spend: Quill's
failed Qwen4 pod ~$0.045 (deleted) + two failed pods ~$0.10 total
per s879 summary; approved +$1 run / 20¢ tiny-test cap **not
reconciled** — RunPod balance unreadable from VM (GitHub secret),
Jo to print balance (s884 decision 8). No new spend approved here.

## Blockers / fences

- Jo decisions pending (s884 §1–8): smallt flip, R4 (now: keep
  opt-in after s885 FAIL), regime auto, PLD mode, intqk opt-in
  row, EAGLE 112 MB download, proved-crate merge s622/s628,
  balance print. Qwen4 pod caps ~$0.30–1.50 each parked.
- 1.7B/4B GGUF not on disk → s686/s710 RAM gate open, no download
  taken. Real AVX-VNNI-no-AVX512 host owed for regime tier.
- s880 (PLD adaptive → shipped flag) and s881 (gen_sha
  78028ad vs 6f98677) still in flight in unmerged branches —
  shipped pin unchanged until s881 verdict.
- North star NOT met: prefill is the gap (0.71x pp128 vs ggml
  [GH Actions t1] s648); decode leads at short/long ctx.

## Next queue (in order)

1. Jo: answer s884 grill (`y` = all defaults; note s885 FAIL
   strengthens §2 keep-opt-in). Then execute flips in that order.
2. Land/close s880, s881; close s882 artefact row.
3. s622/s628 proved merge if Jo §7 = yes (CI-green, proofs intact).
4. intqk engine opt-in row with vectorized K-write (s884 §5) or
   kill-record; EAGLE alpha probe if §6 = yes (gate ≥0.60).
5. Todo head: s444 proved dots hot path, s682 Qwen3.5 hybrid,
   s704 threading t2/t4 (needs Jo RunPod call), s734 Qwen4 kernels.
   Refill rule: queue ≥100 todo when ≤10 — currently 90, refill
   with meaningful north-star rows only when claiming next wave.

Rules reminder: claim before working, own rows only; benches
labelled [machine + threads], paired medians, never cross-machine;
hash-verify downloads; no promotion without Jo; proofs never
weakened; notebook kept current in same PR as engine changes.
