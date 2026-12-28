# llm.rattle W-next plan (condensed, 2026-12-28)

Condensed from `docs/HANDOFF-quill-2026-12-28.md` and
`docs/plan-2026-12-28/00-MASTER-PLAN.md` (10 lanes, ~104k output
tokens; lane files are the detail of record). This file is the
claim-order/decision sheet for the wave. The notebook/OpenWebUI
stream (s196) is owned by a separate Colab worker and is
deliberately excluded here.

## State at wave start

- Shipped `engine-v20-vnni` (promoted by Jo 2026-12-28 10:44 IST,
  s416; foreign-C VNNI TUs UNPROVED, Jo-approved; `--vnni auto`;
  rollback `engine-v19-kvauto-decode2`; gen_sha f32
  `6f9867799d6f`, f16 `4a9dee8c4031`).
- Evidence: paired vs kvauto pp 2.2151x / dec 0.9854x
  [GH Actions t1]; vs ggml swings by runner stratum (Xeon pp
  0.6686/dec 1.097, EPYC pp 0.8584/dec 0.6512). North star
  (Qwen faster than ggml, comparable hardware) NOT claimable yet.
  Central need at 1.05 claim threshold: pp 1.386x / dec 1.242x.
- Board before prune: 571 done / 92 todo / 1 doing (s284) /
  6 blocked, max s670. Lane 09 audited all 99 open rows:
  KEEP 20, EXTEND 17, MERGE 34, KILL 22, BLOCKED-RECHECK 6.
  Refill2 is largely a pre-VNNI "2/confirm/quiet" echo of the
  done s460–s559 wave. No refill (todo far above the ≤10
  trigger, CLAUDE rule 7); new rows only as kill-funded swaps.

## The finding

VNNI flipped the bottleneck out of the dot loop: prefill matmat
~80% → ~55% of prefill; decode predicted 1.36x shows ~1.22x.
**Next lever is residue — data movement and glue around the
kernels — not another dot kernel** (Lemonbuds rank 1, local
form). Suspects (code-read, verify before spending):
prefill `quantize_repack` scalar-scatters column-major ActsT,
`matmat_any` scalar-untransposes with fresh allocations every
call, Q/K/V and gate/up redo it, bsums recomputed; decode
~394 allocs/token in `matvec_q_rep`, ~4.6MB/token scalar
ab-broadcast prep, fused argmax off under VNNI, single-acc
dpbusd chains, 2-tensor dispatch coin. Verify c(4) ≈ 2.94–4.2
is the draft-economics bottleneck; input-sort/opened-rows
panels gate c(4) ≤ 2.2 (draft alpha 0.73 → 0.62).

## Jo-approved defaults (2026-12-28, "y — defaults, start W-next")

- Prune 34 merge / 22 kill / 20 keep / 17 extend (veto per-row,
  none given). Closed rows carry note "Jo-approved prune
  2026-12-28, closed duplicate/killed, not implemented".
- s284 close: s285 rejected 4-accumulator speed (c4/c1
  0.86–1.04 [GH Actions t1], single acc saturates).
- s196 unblock now (Colab worker's stream); s175 W+1; s155
  narrowed oracle-only W+1; s38/s42 claude-owned, untouched.
- Downloads sequential sha256-gated: 1.7B W+1, Qwen4 Q4_K_M
  W+2, Q5/Q6/Q8 held till kernels exact. No downloads in
  W-next. Qwen3.5/3.8 downloads fenced.
- Ternary defer to v22 gate; approximate long-ctx opt-in flags
  only, KL-gated; no serving (CLI+session); draft spike after
  c(k) gate + v22; phone W+2 in Jo's window.
- Reference machine: DO ephemeral if Jo creates account/token
  + $5 alert, else VM quiet + Actions strata.
- Claim threshold ≥1.05 both axes, 3 runs, named machine
  class. Promotion only on fair-suite rerun + KL parity +
  Jo's call. Promotion is never an agent's call.
- Lemonbuds/CPU-llms (Apache-2.0): reimplement with citation,
  never copy code without licence+NOTICE (see `NOTICE` at repo
  root); upstream ratios are never local predictions.
  #13d late experts rejected as default. Dead ends:
  `docs/DEAD-ENDS.md` — no unchanged retries.

## W-next claim order (quiet-bench cap 1, integration cap 1)

1. Profile partition (prefill + decode residue), one task;
   kill gate: share <3% ⇒ stop that branch.
2. s648 v20 fair suite, stratified (absorbs s640–s642/s647):
   pp128/256/512/1024 + decode ctx512 + longgen, paired
   interleaved vs ggml [VM t1], A/A arm, depth-matched,
   gen_sha gate. The denominator every later claim divides by.
3. Prefill act-layout round-trip deletion (absorbs s569):
   quantize once token-major, share QKV/gate-up, bsums ABI;
   BIT-identical, expect pp 1.06–1.18x; epilogue next.
   s601 gateup pairj same agent.
4. Decode glue kill: alloc/copy + ab-prep diet, fused argmax
   if exact; expect 3–8% decode, gen_sha identical.
5. Micros (no engine change): B-tile/register fix,
   multi-accumulator TU matvec (gate ≥1.05 paired exact),
   s561 Q6 tile R8 + s581 Q6 roofline, s562 chunk, s583 Q8.
6. Per-shape-class dispatch (insurance on near-parity
   machines).
7. Verify c(k) reprice panels / input-sort: k=2,3,4,7,8,
   gate c(4) ≤ 2.2 paired exact [VM t1]; alpha arithmetic
   only, no download.
8. Parallel non-bench: s630 KL root cause, s592 false-sharing,
   s590/s591 t2 on v20 via bench queue, NOTICE scaffold.
   (s196 notebook: separate Colab stream, not here.)

Every experiment: `## Hypotheses` before, `## Hypotheses
checked` after (CLAUDE rule 12); labelled paired numbers only,
never cross-machine; foreign-C labelled UNPROVED; proofs never
weakened; kanban + events on every status change; archive
rule 13 on row close.

## Estimates (pre-registered, lane 09 §4)

| Wave | Rows | Median | p10 | p90 |
|---|---:|---:|---:|---:|
| Prune + plan (this PR) | 56 closes + s284 | 35m | 20m | 70m |
| W-next | ~12 + swaps | 3.5h | 2h | 7h |
| W+1 | ~19 | 6h | 3.5h | 12h |
| W+2 | ~13, gated | 5h | 3h | 11h |

Per-class medians: quiet-bench confirm 25m, kernel probe 45m,
proof crate 60m, correctness/loader 30m, integration 2h
(overrun tail). Log actuals per row; update multipliers.

## Later waves (summary)

W+1: integrate/widen — q8tail s611, prefix session s612,
kvouter s567 (parked: gate not met, engine speed inconclusive,
micro bound stands; needs genuinely quiet CPU+memory window),
long-ctx s420, KL f16-vs-f32 s639, tile partition s597,
quant fusion s587+s605, proved s622/s628, 1.7B s167.
W+2: gated — Qwen4 35B-A3B (synthetic harness first, Q4_K_M
only until kernels exact), phone s179, long-ctx layout
decisions, draft spike if c(k) gate passes.
Milestones: v21 residue diet → v22 dispatch/threading truth →
v23 Qwen4 first fair ratio → v24 proved-path or draft →
v25 product shape. Each: entry/exit gates, promotion packet,
rollback pointer, notebook rule 11 update.
