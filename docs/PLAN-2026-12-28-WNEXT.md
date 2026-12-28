# PLAN 2026-12-28 W-next (Jo-approved)

Jo 2026-12-28 14:52 IST: "y — defaults, start W-next".
Jo 14:53 IST: notebook updated to latest versions, testable on
Colab CPU with side-by-side OpenWebUI chats (s196 stream).
Jo 14:54 IST: standing permission to process llm.rattle until
revoked.

Claim/prune executed in this PR: 34 MERGE + 22 KILL closed
(duplicate/killed, not implemented), s284 closed, s196
unblocked+claimed, swaps s671 profile / s672 prefill diet /
s673 decode glue / s674 verify+dispatch / s675 NOTICE added,
W-next rows claimed to jewel (s196 s561 s562 s581 s583 s590
s591 s592 s601 s630 s648 + s671-s675). Board after:
628 done (incl. 57 prune/close) / 26 todo / 16 doing / 5 blocked.
Claude-owned blocked s38/s42 untouched (concurrence requested
for W+2 merge into s590/s591 and s175 respectively).

Pre-registered wave estimate: median 3.5h, p10 2h, p90 7h from
14:55 IST restart. Streams: A profile+fair (bench queue owner),
B prefill diet+s601, C decode glue, D micros s561/s581/s562/s583,
E verify/dispatch s674, F KL/notebook-OpenWebUI/NOTICE/s592/t2.
Quiet-bench cap 1, integration cap 1, candidate only, no
promotion without Jo, no downloads, proofs never weakened,
foreign-C UNPROVED labelled. Lemonbuds CPU-llms Apache-2.0:
ideas reimplemented with citation per experiment, no copied
code; any port carries licence+NOTICE.

---

# llm.rattle — master plan after the 10-lane planning wave (2026-12-28)

Planning budget as set by Jo: 10 minutes + 100k output tokens, use
both. Spent: 10 parallel planners, 14:40–14:45 IST, 416,782 bytes /
59,788 words of lane plans (~104k output tokens at bytes/4), plus
synthesis and code-claim verification after. Lane files 01–10 in this directory;
260 lane task IDs (P1–P10) before dedupe. Base: origin/main
`adbfb77`; during planning main moved to `84fb657` (archive F1,
s670 done, board 571/92/1/6, live dirs 34) — disjoint from every
lane's subject, no lane conclusion changes.

Shipped: `engine-v20-vnni` (foreign-C VNNI, UNPROVED, Jo-approved,
`--vnni auto`, rollback decode2, gen_sha `6f9867799d6f`).
North star unchanged: Qwen faster than ggml on comparable
hardware/model/quant/threads, proofs never weakened, promotion is
Jo's call, hypotheses before experiments, paired labelled benches.

## The one-sentence finding

VNNI flipped the bottleneck out of the dot loop: prefill matmat
falls from ~80% to ~55% of prefill (pp 2.2151x vs kvauto
[GH Actions t1]), and decode's predicted 1.36x from c_matvec 0.690
shows up as only ~1.22x auto/off [VM t1]. **The next lever is the
residue — data movement and glue around the kernels — not another
dot kernel.** That is Lemonbuds rank 1 (prefill data-movement diet)
in local form, plus rank 3 (multi-accumulator ILP) as the parallel
micro track.

Concrete residue found by code reading (verify, don't trust):
- Prefill: `quantize_repack` scalar-scatters column-major ActsT,
  then `matmat_any` scalar-untransposes back to token-major with
  fresh zero-filled allocations on every call; Q/K/V and gate/up
  each redo it; the TU scalar-recomputes bsums quantize already
  knew. (Lane 01)
- Decode: per-call `vec!` alloc/copy of qs/ad in `matvec_q_rep`
  (~394 allocs/token), TU scalar ab-broadcast prep (~4.60MB
  writes/token), greedy fused argmax disabled under VNNI,
  single-accumulator dpbusd chains, a 2-tensor global dispatch
  coin deciding 197 tensors. (Lane 02)
- Verify: c(4) ≈ 2.94–4.2 is the draft-economics bottleneck;
  Lemonbuds' new #16 input-sort/opened-rows + verify panels form
  (unpack once, share across positions, sort activations once per
  matrix) targets exactly it. Gate c(4) ≤ 2.2 paired exact
  [VM t1] drops draft break-even alpha 0.73 → 0.62; lane 02's
  k=3/7 padding repricing could drop it to ~0.34–0.50 if
  c(3) = 1.5–1.9. Measurement is free; draft download stays gated.

## North-star arithmetic (lane 10, quotable form lane 05)

Direct v20-vs-ggml [GH Actions t1] needs pp 1.50x / dec 0.91x on
the Xeon stratum vs pp 1.17x / dec 1.54x on the EPYC stratum.
Central (geomean) target at a 1.05 claim threshold: **pp 1.386x,
dec 1.242x** still needed. Runner spread (pp 1.28x, dec 1.68x)
exceeds most single levers, so no claim without stratum
fingerprint + A/A gate + depth-matched ggml + second-session
reproduction. Central lever stack (prefill diet ~1.25x ×
dispatch/tuple) closes pp with ~4% margin and dec exactly;
micro-levers alone don't. Threading t4 and draft are the
high-variance step-changes: spike/measure early, don't bet the
claim on them.

## Board truth (lane 09)

All 99 open rows audited: KEEP 20, EXTEND (rebase on v20) 17,
MERGE-duplicate 34, KILL-propose 22, BLOCKED-recheck 6.
Surviving todo after prune: 36. Refill2 is largely a
"2/confirm/quiet" echo of done s460–s559 on a pre-VNNI baseline.
**No refill** — 92 todo (36 pruned) is far above the ≤10 trigger.
New rows only as kill-funded swaps with Jo approval (P9-01…P9-10).
Other agents' rows are never edited; merges/kills of claude-owned
rows go as concurrence requests.

## Wave plan (deduped across lanes)

### W-next — the residue lever (claim first; quiet-bench cap 1, integration cap 1; median 3.5h, p10 2h, p90 7h from claim)
1. **Profile partition, one task** (P1-01 + P2-01 + P3-01 merged):
   attribute prefill residue share and the missing ~0.086 of
   decode step before kernel spend. Kill gates cheap: share <3%
   ⇒ stop that branch.
2. **s648 v20 fair suite, stratified** (absorbs s640–642/s647;
   A/A arm, fingerprint, depth-matched ggml — lanes 05/09/10).
3. **Prefill act-layout round-trip deletion** (P1-03, first slice
   P1-04): quantize once token-major, share acts across
   QKV/gate-up, bsums through ABI. Expected pp128 1.06–1.18x,
   BIT-safe. Then position-major epilogue P1-05 (1.03–1.09x).
4. **Decode glue kill** (P2-02 + P2-06): alloc/copy + ab-prep
   diet. Expected recovery 3–8% decode if suspects dominate.
5. **Parallel micros, no engine change**: B-tile/register fix
   P1-02 (B=16 spills: 64 live zmm vs 32; 1.02–1.12x pp),
   multi-accumulator TU matvec P2-05 (micro gate ≥1.05 paired),
   Q6 tile R8 s561 / Q6 roofline s581.
6. **Per-shape-class dispatch** P2-03 (insurance + truth on
   near-parity machines; 0–15% there, ~0 on clear-win VM).
7. **Verify c(k) reprice** P2-19/P3-02 panels form; draft alpha
   gate arithmetic only, no download.
8. Parallel non-bench: s630 KL root cause, s196 notebook CI if
   unblocked, licence/NOTICE scaffold before any
   Lemonbuds-derived code (reimplement-don't-copy default).

### W+1 — integrate and widen
Chunk 256/512 for pp512+ (P1-15, 1.05–1.20x at pp512), gate+up
co-location P1-06, 256-bit VNNI lane form P2-07 (EPYC-class),
Q6 head specialisation P2-08, t2-on-v20 s590/s591 + false-sharing
s592, pool port + barrier-free stages design (Lemonbuds #8,
distinct from dead-end #11), s284 close-vs-pattern decision
(s285 already rejected 4-acc speed at dot level; lane 07
recommends close), proved VNNI readiness (multi-acc proved form,
unpack/scales obligations, one-PR foreign-deletion rehearsal),
1.7B download lane (s167, sha256-gated), correctness W0 subset
(~7.7h unblocks other lanes' claims), prefix session promotion
packet (exact; product axis, 0.00x cold pp/tg — labelled so).

### W+2 — gated / long-ctx / model expansion
Qwen4 straight-to-35B critical path (lane 04 route P): synthetic
MoE/hybrid harness first (Lemonbuds rank 18), TU-shape + Q5/Q8
kernel audits day-one P0 before any download, s442 Q4_K_M only
until kernels exact on synthetic; VM = correctness (7GB RAM, no
quant resident), Runpod = fair ratio, shelf f≈0.25 design point;
first token ~3–5 agent-days (long pole DeltaNet), shelf low-RAM
+3–4 days after, go/no-go at routing-trace hit(f). Expert shelf
four separable forms incl. new Lemonbuds #13b layer-stretch
prefill (exact, upstream 104→444 tok/s low-RAM reading, label
only), #13c KV-on-disk; #13d late/preferred experts rejected as
default (approximate + nondeterministic). Long-ctx: s420 closure,
K-head hybrid, q8tail flag-only, sampled attention only behind a
stated long-ctx target + KL/adversarial gates. Ternary branch
gated on Jo D1 (new denominator, never quoted vs Q4_K_M ggml).
Phone Termux s179 in Jo's window. Draft spike only if c(k) gate
passes and Jo authorises source.

### Milestones (lane 10)
v21 residue diet → v22 dispatch/threading truth → v23 Qwen4 first
fair ratio → v24 proved-path or draft (whichever gate passes) →
v25 product shape (one-command setup, chat/effort, session API,
speed-check + CSV, honest model cards). Each: entry/exit gates,
promotion packet, rollback pointer, notebook rule 11 update.
Claim threshold default: ≥1.05 both axes, 3 runs, named machine
class.

## Lemonbuds delta that matters (lane 03)
New since s453: #13b layer-stretch MoE prefill, #13c KV-on-disk,
#13d late/preferred experts (reject as default), #16 IQ
input-sort/opened-rows kernels. Corrections: glance survivors
~3,700 not ~110 (verdict stands, compute binds), shelf is four
forms, s453 denominator stale post-VNNI. Not-take list stands:
ternary weights as engine claim, AMX paths (absent here),
approximate defaults, upstream ratios as local predictions.
Apache-2.0: reimplement with citation per experiment; any port
carries licence + NOTICE (incl. MIT patches/corsix-amx if ever
derived).

## Decisions for Jo (defaults in brackets; "y" accepts all)
1. Prune table 34 merge / 22 kill / 20 keep / 17 extend?
   [yes, veto per-row by ID]
2. W-next as above, quiet-bench cap 1 + claim order standing?
   [yes]
3. New rows as kill-funded swaps only (P9-02 prefill diet +
   P9-07 in W-next, rest W+1)? [yes]
4. s284 close (fold into shape-driven proved work)? [yes]
5. Unblocks: s196 notebook CI now; s175 RMSNorm at W+1; s155
   narrowed oracle-only? [yes]
6. Downloads sequential sha256-gated: 1.7B (W+1) then Qwen4
   Q4_K_M (W+2); Q5/Q6/Q8 held until kernels exact? [yes]
7. Ternary/compact branch [defer to v22 gate]; approximate
   long-ctx [opt-in flags only, KL-gated]; serving [no server,
   CLI+session]; draft [spike after c(k) gate + v22]; phone
   [parked to W+2, Jo window]; reference machine [DO ephemeral
   if Jo creates account/token + $5 alert, else VM quiet +
   Actions strata]; claim threshold [≥1.05 both axes, 3 runs].
8. Promotion: v20 successor ships only on fair-suite rerun + KL
   parity + Jo call? [yes]

## Risks, plainly
Bench variance false claims (mitigated: strata/A/A/depth-match);
residue shares smaller than priors (profile first, kill gates);
foreign-C trust surface until upstream exit (harden + rehearse
deletion); Qwen4 RAM/disk reality on VM (correctness only);
agent collision on board (claim order, own rows only); token
burn (lean briefs, batch 3–5/agent, ~2M raw cap, no poll loops);
dead-end retries (registry cited in every lane task).
