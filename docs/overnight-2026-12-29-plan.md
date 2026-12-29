# Overnight plan 2026-12-29 (s696, wave 1A)

Jon 2026-12-29 00:43 IST: "bench on runpod 3 times tonight.
Improve the model and plan heavily and reprioritize at least
5 times until 7 30am" + "continue on all tasks. Also try to
unblock blocked". Addendum 00:44 IST: "I agree to promotion
without me" — conditional, gates in §5. This doc is the plan
of record for the shift; each reprioritization checkpoint
(§4) appends a dated amendment here, never rewrites history.

## 0. State at plan time (origin/main `92d73ca`, PR #373)

- Shipped: `engine-v20-residue` (s687, Jon 2026-12-28 21:51
  IST), rollback `engine-v20-vnni`, `--kv f32` default,
  `--vnni auto`, gen_sha f32 `6f9867799d6f`, f16
  `4a9dee8c4031`, Paris correct. Foreign-C VNNI TUs UNPROVED
  (Jon-approved surface, oracle/gen_sha gated).
- Fair denominator s648 [GH Actions t1, Xeon 6975P-C, 7
  interleaved rounds, A/A held, identity exact]: residue/ggml
  pp128 **0.7130** / decode **1.0785**; residue/v20 pp 1.0446
  / dec 1.0182; ctx512 decode residue/ggml 1.3657, longgen
  1.2138. **Prefill matmat is the gap; decode already leads
  ggml on this stratum.** North star (>=1.05 both) needs pp
  x1.47 from here; tonight's realistic target is pp
  0.713 -> 0.85-0.95 [same-stratum paired] with decode held
  >=1.05, not a north-star claim.
- Profile s673 [VM t1 contended, shares only, pre-residue
  v20]: prefill TU body+bsum 70.4%, attn 8.0%, quant 6.4%,
  qk 3.1%, silu 3.1%, transpose 2.0%, norm+final+resid 1.9%.
  Decode: matvec 60.5% + head 26.5% + attn 8.9% + rest ~4%.
  Residue diet deleted act-transpose/alloc (3.56%) and decode
  glue (2.21% priced); post-residue partition is unmeasured
  (s699).
- Board: **668 done / 21 todo / 0 doing / 6 blocked**, max
  s695. Todo 21 > 10, so CLAUDE rule 7 refill does NOT fire;
  tonight adds s696-s711 (candidate/checkpoint rows, §6),
  todo -> 35 merged (s683 claimed concurrently,
  PR #374; board 669 done / 35 todo / 1 doing / 6 blocked). Refill trigger stays armed at every
  checkpoint: todo <=10 => refill to >=100 meaningful gated
  rows before picking up new work, themes from §2 ranks.
- Dead ends not to repropose (`docs/DEAD-ENDS.md` 1-30):
  glance head prune #15, prompt-lookup/copy drafting #10,
  software prefetch/page advice #5/#6, per-row Q8 KV #8,
  fused QKV/gate+up/SwiGLU-quantize #1-3, B16 register fixes
  (s677 kill), portable decode toward 20 GB/s #18, naive
  requant (dense ternary/3-bit KL 11.05/9.95 vs gate 0.07).
- Fences tonight: VM model downloads paused (Qwen4 shards
  2/3 stay parked, s442); spend = exactly 3 RunPod benches
  (§3), no other paid compute; other agents' claimed rows
  untouched (bench harness s695, kernel walkers, later-Qwen
  validate); claim-first, own worktree off origin/main;
  hypotheses before/checked on every experiment (rule 12);
  bench harness manifest for new benches (rule 14); archive
  rule 13 on row close; notebook rule 11 if shipped engine
  or bench method changes.

## 1. Strategy in one paragraph

Spend the night on the prefill TU tile form, which is the
largest measured-but-unintegrated lever in the repo, verify
it on RunPod against shipped residue and ggml in paired
interleaved rounds, stack only exact (bit-identical) wins,
and promote without Jon only if every §5 gate passes
unambiguously. Decode work is insurance (hold >=1.05 vs
ggml), not the main effort. Everything else — later-Qwen
loader fences, proofs, phone pack — runs in parallel lanes
that cannot block the prefill critical path.

## 2. Ranked improvement candidates (gain vs risk)

Expected gains are pre-registered ranges, paired same-machine,
discounted from contended micros; each row states its kill
line before it runs. Amdahl shares from s673.

| # | Candidate (row) | Evidence | Expected | Risk | Kill line |
|---|---|---|---|---|---|
| 1 | **Prefill TU B-tile cap**: dispatch B8 Q4 / B4 Q6 instead of greedy B16 (`archive/perf-tu-btile-s677`, s697) | Micro aggregate B8 1.53-1.63x, B4 1.60-1.71x vs B16 [VM t1 contended, 2 sessions, bitwise exact, A/A 0.994/0.998]; B16 = 64 live zmm vs 32 arch, spills; TU = 70.4% of prefill | pp128 **1.15-1.35x** paired (Amdahl ceiling 1.36x at micro 1.6x); residue/ggml pp 0.713 -> 0.82-0.96 same stratum; decode unchanged by construction | Low-med: exact integer re-tile, per-token order pinned; main risk is contended-micro inflation + T=512 weight re-read | Engine paired pp128 <1.05 quiet/Actions/RunPod => park, micro was contention artifact |
| 2 | **Decode TU g4 row-group interleave** (s698) | Exploratory micro 1.20-1.24x (STATUS W-next wrap); decode matvec+head 87% of step | decode **1.05-1.15x** if micro holds at engine level; pp unchanged | Med: exploratory single-session micro, layout change touches repack | Micro confirm <1.05 paired exact => close before engine work |
| 3 | **Reprofile shipped residue** partition (s699) | s673 is pre-residue; diet removed priced shares, new residue unknown | No direct gain; prices candidates 4-6 honestly, prevents dead-end spend | Low: shares-only, contended-safe | Bucket sum outside 90-110% or A/A outside gate => shares suspect, rerun, do not rank from them |
| 4 | Prefill quant+silu+qk round-2 diet (s709) | Shares 6.4+3.1+3.1 = 12.6% pre-residue; quantize-once already landed, remaining is per-layer re-quant + scalar silu/qk | pp **1.02-1.06x** bundled, exact only; NOT DEAD #3 form (no SwiGLU+quantize fusion that kills autovec) | Med: exactness of silu/qk reordering; small shares | Any non-bit-identical output without KL gate, or paired pp <1.02 => park |
| 5 | Decode head Q6 dispatch after s581 quiet (s708, depends s581) | Head = 26.5% of decode; s561 Q6 R8 fallback confirmed, s581 roofline inconclusive contended | decode **1.02-1.08x** if R8/tile form wins quiet | Med: s581 evidence inconclusive, quiet window scarce | s581 quiet paired <1.03 => close head-tile, keep shipped dispatch |
| 6 | Threading t2/t4 fair vs ggml on RunPod (s704, re-scopes s38) | threaded2 t2 pp +23-25% / dec +4-15% vs t1 [VM, old engine]; VM quota voids t4; ggml scales t2/t4 strongly (RunPod probe) | Absolute pp/dec up; ratio vs ggml t-matched unknown, likely < t1 ratio | Med-high: pool port to residue TU dispatch, false sharing | t2 paired vs ggml worse than t1 ratio by >0.05 and no absolute-win use case => record, do not ship default |
| 7 | B-tile transfer to 1.7B/4B + s686 auto-RAM (s710) | 1.7B residue/ggml pp 0.8696/dec 0.7744 [VM t1]; 4B auto OOM RSS 4.30GB (s168) | pp gain transfers if tile-bound; 4B auto Paris within RAM | Med: RAM gate, shape classes differ | 4B auto still OOM after portable-store drop => record exact RSS, park |
| 8 | Existing todo lane: s597 tile partition, s598 decode attn partition, s600 qk ss, s610 f16 K-head, s611 q8tail, s617 kvread, s619 kv layout, s622 q8k proved, s628 i16 bounds, s444 proved dots, s567 kvouter quiet, s420 long-ctx, s680-s684 later-Qwen fences | Each row carries its own gate; several are quiet-window-owed | 1.00-1.05x each, mostly bundle/insurance | Low-med each | Per-row gates; quiet-owed rows do not burn RunPod slots |

Explicitly not tonight: draft/speculative (DEAD #10, c(4)
3.537 vs gate 2.2 s671), glance (#15), prefetch (#5),
per-row Q8 KV (#8), attn-exact default flip (0.47x decode
s685), kv-f16 short-ctx default (#19), ternary/requant
(KL kill), serving, phone execution (Jon's device).

## 3. Three RunPod bench slots (exactly 3, Jon-approved)

Prior probe verdict (`bench-runpod/README.md`, s455):
cpu3c 4vCPU OUT (2 physical cores), cpu3c 8vCPU OUT (A/A IQR
4.0-26.7%, ~10x slow runs, CPU lottery EPYC 9655 vs 9655P);
cpu5c unprobed. Tonight therefore: **probe cpu5c in slot 1**
if available in an allowed DC, else cpu3c-8 with the noise
protocol below. Every slot: hypotheses committed before pod
creation, bench-harness manifest (rule 14), paired
interleaved AB/BA rounds, A/A arm, gen_sha + Paris asserted
every run, steal% recorded, pod deleted at end + list-pods
clean check, stopAt safety cap, cost recorded. Absolutes
never compared across pods/machines; only within-slot paired
ratios are claims. A slot whose A/A median is outside
0.98-1.02 or IQR >3% is **inconclusive, not a result** —
it still counts against the 3; do not buy a 4th.

| Slot | Row | When (IST) | Arms (paired, t1 primary) | Question it answers |
|---|---|---|---|---|
| 1 baseline | s700 | ~01:30, after s697 candidate builds locally or in parallel with it | shipped residue A/A, residue vs ggml b13368, pp128/pp512 + gen128 + ctx512 decode; cpu5c flavor/noise probe | Tonight's denominator on RunPod stratum; is cpu5c a usable lane (A/A IQR <=3%)? |
| 2 mid | s701 | ~03:30, after checkpoint 2 | best exact candidate (expect s697 B-tile) vs shipped residue vs ggml, same shapes | Does the candidate win paired on unquota'd hardware, pp >=1.05 vs residue, decode >=0.99? |
| 3 final | s702 | ~06:00, after checkpoint 4 | promotion candidate (stacked exact wins only) vs shipped residue vs ggml + identity/KL packet inputs | §5 promotion gates on final numbers; north-star ratio stated honestly either way |

t2/t4 arms ride inside slots 1-2 only if A/A at t1 is clean
and pod time remains (s704 data); they never displace the
t1 paired arms. Model = Qwen3-0.6B Q4_K_M pinned sha
`ac2d9771…524a` as in prior probe; no new downloads to VM
(pod fetches its own pinned assets, sha-verified).

## 4. Reprioritization checkpoints (5, until 07:30 IST)

Each checkpoint: fetch origin/main, recount board, check
todo<=10 refill trigger, re-rank §2 by measured evidence,
append dated amendment below, claim/park rows accordingly.
A checkpoint that changes nothing still records why.

| # | Time IST | Trigger / inputs | Decisions allowed |
|---|---|---|---|
| 1 | ~01:15 | s697 micro-confirm + slot-1 pod flavor known | Kill/continue B-tile; assign parallel lanes |
| 2 | ~02:45 | Slot-1 results, s699 reprofile | Re-rank candidates 4-6; pick slot-2 candidate |
| 3 | ~04:15 | Slot-2 results | Stack or park; promotion packet go/no-go draft |
| 4 | ~05:30 | KL/identity packet, board count | Freeze candidate for slot 3; refill if todo<=10 |
| 5 | ~07:00 | Slot-3 results | Promote per §5 or park with evidence; wrap + handoff by 07:30 |

## 5. Promotion without Jon (00:44 IST addendum)

Promotion is allowed tonight **iff all** hold; ambiguous or
noise-level evidence = park, no promotion:

1. Identity suite PASS: check.py ALL PASS, gen_sha f32
   `6f9867799d6f` all `--vnni` modes, f16 `4a9dee8c4031`,
   Paris correct (or new gen_sha only with KL parity +
   explicit numerics-change record).
2. KL parity vs shipped `engine-v20-residue` (s685 harness):
   bitwise logits (KL 0.0) for exact candidates; any
   non-exact candidate needs KL within s685 pre-registered
   line + top4-share reported (DEAD #30: never trim).
3. Paired same-machine speed win: pp >=1.05 vs shipped
   residue with decode >=0.99 (or decode >=1.05 with pp
   >=0.99), A/A in gate, on RunPod slot 3 and/or GH Actions
   stratum — never contended VM absolutes.
4. CI green on the pointer-flip PR; notebook synced same PR
   (rule 11) if shipped engine/method changes.
5. Pointer flip only, rollback = revert PR restoring
   `engine-v20-residue`, recorded in STATUS.md + promotion
   doc (`docs/PROMOTION-*-S*.md` convention).

## 6. Blocked-row dispositions (audit s696)

Claim-first: rows owned by claude/jewel are not edited;
unblocking takes the form of a new unassigned sub-step row
plus this record. s442 is quill-owned; its blocker stands.

| Row | Owner | Blocker as recorded | Disposition tonight |
|---|---|---|---|
| s38 Matvec Q4_K threading decision | claude | Needs built-Rattle matvec timings on Jon's Ryzen 3450U | **Re-scoped** s704: decision from RunPod t2/t4 fair arms + Actions strata (unquota'd hardware is the missing evidence, not the Ryzen specifically); Ryzen confirm becomes optional Jon-side check, not a gate. Original row untouched for claude to close against s704 evidence |
| s42 RMSNorm proof/contract | claude | "Proof needs the Rattle toolchain; not attempted" (2026-12-26) | **Stale blocker**: toolchain + proved crates exist (s509-s512), `proof-rmsnorm/` harness in CI (s330). Re-scoped s705: merge/verify proof against harness obligations; duplicate of s175, one proof closes both |
| s155 Embedding Q6_K row dequant bench | jewel | "blocked risk check Jo go-ahead" (2026-12-27) | **Unblocked by Jon tonight** ("try to unblock blocked") for a micro/oracle bench; re-scoped s706 with priced-null gate (embed = 0.01% of decode s673, so expect kill; cheap to settle). Jewel row untouched |
| s175 Proof: RMSNorm contract | jewel | Same risk-check note; proof authored in jewel worktree, unmerged (`proof-rmsnorm/README.md`) | **Re-scoped** s705 (shared with s42): verify/merge existing proof, discharge `docs/PRODUCER-OBLIGATIONS.md` obligation 3; if jewel worktree is unreachable, re-derive from CONTRACTS.md draft. No proof weakening (rule 5) |
| s209 Phone bench pack Termux | jewel | Risk-check note; execution needs Jon's realme | **Split**: pack preparation unblocked s707 (script, manifest, expected hashes, stepped/idempotent per Termux conventions); execution stays Jon-gated (his phone, his window, cf. s179). Exact external blocker for execution: Jon device time |
| s442 Qwen4 download+validate | quill | Shards 2/3 bandwidth; egress ~2MiB/s cap; log stalled 2026-12-28 19:33, chunks 22:33 | **Stays blocked, exact blocker**: VM downloads paused by Jon fence tonight + egress cap; clears when Jon unpauses broker resume (manifest/sha gates already recorded on row). Unblocked sub-steps already todo: s680/s681 header fences, s683 header ID; s684 waits on shard sha256. No resume attempted tonight |

Promotion-gated parked candidates (dispatchshape s676,
fusionw2 s587, session-prefix s612, q8tail s611) are
unblockable tonight only through §5 gates; none is promoted
on contended evidence.

## 7. Rows added tonight

s696 this plan+audit (quill, doing->done on merge);
s697 B-tile engine candidate; s698 g4 decode interleave;
s699 residue reprofile; s700/s701/s702 RunPod slots 1-3;
s703 promotion gate packet; s704 threading decision
(re-scopes s38); s705 RMSNorm proof merge/verify (s42/s175);
s706 embed Q6 micro (s155); s707 phone pack prep (s209);
s708 head Q6 dispatch post-s581; s709 quant/silu/qk diet
round 2; s710 B-tile transfer 1.7B/4B + s686 RAM;
s711 checkpoint log x5 (§4 amendments land here).

## 8. Wrap criteria (07:30 IST)

Plan amendments for all 5 checkpoints; 3 RunPod slots run
or explicitly inconclusive with A/A evidence; candidate
promoted per §5 or parked with kill-line evidence; board
recounted, todo>10 or refilled >=100; STATUS.md entry with
labelled paired numbers only; handoff names next lever and
exact blockers remaining. North star claimed only at
>=1.05 both axes paired same-machine, 3 runs, named stratum
— otherwise stated as not reached with the ratio.

## Hypotheses (s696, before the shift runs)

- H1: B-tile engine candidate paired pp128 >=1.15 vs shipped
  residue on first clean stratum (RunPod slot 2 or Actions),
  decode 0.99-1.01, gen_sha identical. Why: micro 1.53-1.71x
  exact, TU 70.4% of prefill, spill mechanism identified.
- H2: RunPod cpu5c (if probed) A/A IQR <=3% at t1, unlike
  cpu3c-8's 4.0-26.7%; if only cpu3c-8 is available, at
  least 2 of 3 slots produce A/A-clean paired ratios.
- H3: Residue/ggml pp on RunPod stratum lands 0.65-0.80
  paired t1 (near s648 Actions 0.713, stratum variance),
  decode >=1.0.
- H4: At least one exact candidate clears §5 by 07:30, or
  the kill evidence is decisive enough to park without a
  quiet-rerun debt. No ambiguous promotion.
- H5: Board todo stays >10 all night without refill
  (starts ~36 after s696-s711); if it hits <=10, refill
  fires before new work per rule 7.

## Checkpoint amendments

(appended during the shift; s711)

### Reprioritization #1 — 2026-12-29 ~01:10 IST (s711, checkpoint 1/5)

Board at origin/main `c9aa141` (PR #377 merged), last line
per id: **671 done / 34 todo / 0 doing / 6 blocked** (711
unique). Todo 34 > 10, so no rule-7 refill. s711 claimed
by quill for this checkpoint (board becomes 671/33/1/6).
Doing=0 on main while candidates run (below) means their
claims are still in flight, not merged — coordinator to
land claims before results, claim-first; this checkpoint
edits no other row.

What changed since the plan (PR #375):

- **RunPod slot 1 consumed, INCONCLUSIVE** (s700 done,
  PR #377; run 52402201098). Dispatched pre-plan on
  cpu3c-8 EU-RO-1, not the cpu5c probe §3 prescribed:
  preflight A/A IQR **16.86% >> 3% gate**, loadavg
  465-519, EPYC 9655P, stopped at preflight, **no paired
  ratio, no baseline denominator**. Pod deleted (both
  delete paths green), cost **~$0.010**. This reproduces
  the s455 cpu3c OUT verdict a second time. Per §3 it
  counts against Jon's exactly-3: **2 slots remain, no
  retry, no 4th**. `pod_bench` is now retargeted to
  shipped `engine-v20-residue` (Paris pass on pod); the
  pod harness gen_sha is not the §5 identity gate —
  slots 2-3 must assert §5 gen_sha explicitly.
- **Later-Qwen metadata lane landed** (s683 done,
  PR #378; GH Actions run 52403267068, metadata only,
  full downloads still paused): Qwen3.8 arch=`qwen35`
  (not qwen4exp), 65 layers, hidden 5120, 866 tensors;
  Qwen4 `qwen4exp` 40L/882 tensors histogram exact.
  H1/H2/H4 PASS, H3 PASS with geometry correction.
  s442 metadata scope unblocked; row stays blocked on
  the paused VM download (below).
- **Candidates running**: s697 B-tile (rank 1, wave1C
  `quill/s696-btile`, claim not yet on main) and s699
  residue reprofile lane. s698 g4 landed during this
  checkpoint (PR #379, main `2385408`; board becomes
  671/33/1/6 with s698 doing, still todo>10, no refill):
  micro re-priced vs current s674 Q8K form [VM t1
  contended, 5 sessions, exact bad=0], aggregate
  excl-head **0.937-1.069 epoch-sensitive** — the s676
  1.20-1.24x was mostly ab-load sharing s674 already
  harvested. Below its >=1.05 engine gate as measured;
  Actions confirm workflow filed. No engine work on g4
  unless Actions paired >=1.05 exact.
- Hypotheses: H1 pending s697; H2 untested (cpu5c never
  probed — slot 1 burned on cpu3c); H3 unmeasured (no
  RunPod ratio); H4 open; H5 holds (todo 34 > 10).

New order (supersedes §3 timing/flavor where they differ):

1. **Slots 2-3 (s701/s702) MUST be cpu5c.** No cpu3c
   substitution under any availability pressure — cpu3c
   is OUT twice (IQR 4.0-26.7% s455, 16.86% s700) and a
   cpu3c dispatch would burn a slot for a known-noise
   host. If cpu5c is unavailable in an allowed DC when a
   slot comes due: hold the slot, run the candidate gate
   on GH Actions paired stratum meanwhile, re-check
   cpu5c at the next checkpoint; never dispatch cpu3c.
2. **Slot 2 (s701) now carries the missing baseline**:
   residue A/A preflight gate first (IQR <=3% or abort
   inconclusive, counts), then paired interleaved
   candidate vs shipped residue vs ggml, t1 primary,
   pp128/pp512 + gen128 + ctx512 decode — so the
   residue/ggml denominator H3 wanted is recovered
   inside slot 2 instead of assumed from s648 Actions.
   Dispatch when s697 identity + local paired evidence
   is ready and cpu5c is available (target ~03:30 IST,
   pull forward if ready earlier; do not dispatch before
   the candidate is ready — an empty slot 2 wastes the
   scarcest resource left).
3. **Slot 3 (s702) unchanged**: ~06:00 IST, stacked
   exact wins only vs residue vs ggml, feeds s703
   promotion packet under §5 gates exactly as written
   (identity, KL parity, paired pp>=1.05/dec>=0.99 or
   dec>=1.05/pp>=0.99, CI green, rollback recorded;
   ambiguous/noise = park, no promotion without Jon
   beyond his conditional 00:44 IST approval).
4. **Candidate order revised**: s697 B-tile first
   (prefill gap, exact, micro 1.53-1.71x), s699 reprofile
   second in parallel (prices s709/s708), s709
   quant/silu/qk diet third, s708 head Q6 fourth (still
   gated on s581 quiet), s710 B-tile transfer 1.7B/4B
   after s697 verdict. **s698 g4 demoted below s709**
   pending its Actions confirm (0.937-1.069 contended vs
   >=1.05 gate, PR #379): Actions >=1.05 exact restores
   it as decode stack candidate for slot 3; <1.02 kills
   it (s674 harvested the win), 1.02-1.05 parks it. It
   does not displace s697 for slot 2 either way.
5. **s704 threading demoted to ride-along only**: t2/t4
   arms inside slots 2-3 solely if t1 A/A is clean and
   pod time remains; they never displace t1 paired arms
   now that one slot is gone and the baseline is owed.
6. **Parallel unblock lanes continue, off critical
   path**: s705 RMSNorm proof (s42+s175), s706 embed Q6
   priced-null micro (s155), s707 phone pack prep (s209,
   execution Jon-gated). Later-Qwen: s680/s681 loader
   fences next (metadata-only approved to morning);
   s682/s684 stay gated — s684 needs shard sha256 from
   the paused download, no resume tonight.

Blocked updates (still 6, none edited by this checkpoint):
s38 claude -> evidence via s704 ride-along arms, Ryzen
confirm optional Jon-side; s42 claude + s175 jewel ->
s705 (toolchain/harness exist, blocker stale); s155 jewel
-> s706 micro; s209 jewel -> s707 prep, execution blocker
is exactly Jon device time; s442 quill stays blocked,
exact blocker = Jon-paused VM download + ~2 MiB/s egress
cap, metadata scope now validated (PR #378), clears only
when Jon unpauses broker resume. No blocked row is
unblocked by assertion; each clears through its re-scoped
row's gate or its named external blocker.

Next checkpoint ~02:45 IST: s697/s698/s699 evidence,
cpu5c availability, slot-2 dispatch decision, board
recount + refill trigger.

### Reprioritization #2 — 2026-12-29 ~01:54 IST (s711, checkpoint 2/5, pulled forward from ~02:45)

Board at origin/main `4d572c4` (PR #389 merged) at claim,
last line per id: **674 done / 29 todo / 4 doing / 6
blocked** (713 unique); during writing PR #391 landed
(s697 done, s703 doing), board **675 / 28 / 4 / 6**.
Todo > 10 either way, so no rule-7 refill. Doing:
s696 (duplicate B-tile claim row, finisher to reconcile,
not edited here), s703 (promotion packet), s709
(primary lane), s711 (this checkpoint). Checkpoint pulled
forward because the §4 checkpoint-2 inputs (s699
reprofile, s709 verdict, s698 kill) all landed by ~01:52;
checkpoints 3-5 still owed, next ~04:15 IST or earlier
on s697/slot-2 verdict. This checkpoint edits no row but
s711.

What changed since Reprioritization #1 (PR #380, order
s697 > s699 > s709 > s708 > s710):

- **s698 g4 KILLED** (PR #382, row done): exact bad=0,
  excl-head [GH Actions t1 Xeon 6975P-C] 1.014-1.025 /
  [EPYC 9V45] 0.943-0.971 vs >=1.05 gate, both strata
  fail; s674 already harvested the s676 win. Removed
  from the order entirely — no decode stack candidate
  from g4, no revival without new mechanism evidence.
- **s699 reprofile DONE** (PR #389, row done;
  `profile-residue-s699/`, pooled n=16 [VM t1 contended,
  shares only], bucket sums 99.95-99.99, gen_sha
  `6f9867799d6f` every run): prefill TU **71.05%**, attn
  9.90, quant 7.13, transpose 3.37, qk 3.33, silu 3.15,
  quant+silu+qk pool 13.23; decode TU **85.40%** (head
  19.32), attn 10.53, glue 0.21. TU is still the dominant
  lever (s697 rank 1 confirmed); attn is now the second
  pool on both axes (9.90 pp / 10.53 dec) — covered by
  existing todo lane s567/s598/s617/s619, exact forms
  only, no new row while todo=29. Head re-priced
  26.5% -> 19.32% (s708 below).
- **s709 diet2 exact but sub-gate standalone** (PR #388
  bundle + PR #389 replication; primary lane still
  running, row doing): identity ALL PASS, KL 0.0 bitwise
  vs residue, paired [GH Actions t1, runs 52409406042 /
  52410285526] pp **1.0150 / 1.0110**, decode ~1.00
  (0.9987 / 1.0031), A/A ~0.99 in gate. Below the
  pre-registered 1.02 standalone gate and far below §5
  pp>=1.05: **PARK standalone, no re-run to chase the
  gate, no standalone promotion**. Its value is exactly
  as a stack component: exact + decode-held + ~1.1-1.5%
  pp on a pool (quant/silu/qk) disjoint from s697's TU
  tile pool.
- **s697 B-tile DONE, paired PASS** (PR #386 candidate +
  PR #391 evidence, row done): identity ALL PASS, KL 0.0
  vs residue both dirs f32/f16 32 pos flips 0, paired
  [GH Actions t1 EPYC 9V45 run 52410563374, 7 rounds,
  A/A 0.984-0.990] btile/residue pp128 **1.1852** /
  tg128 0.9905, pp512 **1.1248** / tg512 1.0066 — clears
  §5 speed line (pp>=1.05, dec>=0.99) on the Actions
  stratum. H1 pp>=1.15 held at pp128, not pp512.
  s703 packet drafted, **no pointer flip** until RunPod
  slot 2 cpu5c confirms. Primary s709 lane (PR #388
  lineage) still running.
- Hypotheses: H1 held at pp128 (1.1852) / partial pp512
  (1.1248); H2 untested
  (cpu5c never probed, slot 1 burned on cpu3c
  inconclusive ~$0.010, counts); H3 unmeasured (no
  RunPod ratio yet — slot 2 owes the baseline); H4 open
  but narrowed to one path (stack, below); H5 holds
  (todo 29 > 10).

New order (supersedes Reprioritization #1 candidate order):

1. **Build the stack s697+diet2 as the slot-2
   candidate** (s697 alone is already slot-2-ready per
   PR #391; the stack is the higher-EV arm, s697-alone
   is the fallback/attribution arm). Both components
   are individually exact (identity ALL PASS, KL 0.0);
   the stack must re-verify identity + KL 0.0 + Paris on
   the combined engine before any pod dispatch — exactness
   is measured on the stack, never assumed from parts,
   and pp gains are never multiplied on paper. Stack
   integration is claimed under s701 (slot-2 prep)
   claim-first by its lane; s697/s709 rows are not edited
   by this checkpoint. If stack identity/KL or its
   Actions paired check fails, slot 2 falls back to
   s697-alone (already PASS) — never to diet2 standalone
   (known 1.011-1.015, sub-gate).
2. **Slot 2 (s701) = stack vs shipped residue vs ggml,
   cpu5c only** (no cpu3c substitution, Reprioritization
   #1 rule stands): residue A/A preflight first (IQR
   <=3% or abort inconclusive, counts against exactly-3),
   then paired interleaved t1 pp128/pp512 + gen128 +
   ctx512 decode, gen_sha/Paris asserted every run —
   recovering the residue/ggml baseline denominator slot
   1 owed. An s697-alone attribution arm rides only if
   A/A is clean and pod time remains; it never displaces
   stack/residue/ggml rounds. Dispatch when stack
   identity+KL+Actions-paired evidence is ready and
   cpu5c is available (target ~03:30 IST, pull forward
   if ready; if cpu5c unavailable, hold the slot and run
   the gate on GH Actions meanwhile).
3. **Slot 3 (s702) + promotion packet (s703) unchanged**:
   ~06:00 IST, stacked exact wins only, cpu5c only,
   feeds §5 exactly as written (identity, KL parity,
   paired pp>=1.05/dec>=0.99 or dec>=1.05/pp>=0.99, CI
   green, notebook sync, rollback = revert to
   `engine-v20-residue`; ambiguous/noise = park, no
   promotion). Diet2's 1.011-1.015 contributes to a stack
   claim only inside a measured stack ratio.
4. **s709 primary lane closes the row, nothing more**:
   replication already parked diet2 standalone; primary
   verdict confirms or refutes that park, then the row
   closes with hypotheses checked. No third bench, no
   gate-chasing.
5. **s708 head Q6 stays gated on s581, demoted below
   stack/slot prep**: head is 19.32% of decode (s699),
   still material, but s581 quiet gate is unmet (parked
   inconclusive: TU decode paired 0.7614 gen128 / 0.954
   gen64 [VM t1 contended]). No dispatch change and no
   RunPod time until s581 quiet/Actions paired >=1.03;
   below that, s708 closes per its kill line. Next
   s581 attempt is a quiet-window/Actions lane, off the
   critical path.
6. **s710 after s697 verdict, split by outcome**: if
   B-tile wins, transfer 1.7B/4B proceeds; if B-tile
   kills, the transfer half dies with it and only the
   s686 auto-RAM portable-store drop survives as an
   independent lane.
7. **Parallel lanes continue, off critical path**:
   s705 RMSNorm proof (s42+s175), s706 embed Q6
   priced-null micro (s155), s707 phone pack prep (s209,
   execution Jon-gated), s695 quiet parity re-run,
   s680/s681 later-Qwen loader fences (metadata-only to
   morning; s682/s684 stay gated, no downloads resumed).
   s704 threading remains ride-along t2/t4 arms inside
   slots 2-3 only if t1 A/A clean and time remains.

Blocked updates (still 6, none edited by this checkpoint):
s38 claude -> s704 ride-along evidence, Ryzen confirm
optional Jon-side; s42 claude + s175 jewel -> s705
(toolchain/harness exist, blocker stale); s155 jewel ->
s706 micro; s209 jewel -> s707 prep, execution blocker
exactly Jon device time; s442 quill stays blocked, exact
blocker = Jon-paused VM download + ~2 MiB/s egress cap,
metadata scope validated (PR #378), clears only when Jon
unpauses broker resume; s684 waits on shard sha256. No
blocked row is unblocked by assertion; each clears
through its re-scoped row's gate or its named external
blocker. s698's kill does not unblock anything — it
removes a candidate.

Next checkpoint ~04:15 IST (3/5), or earlier on stack
verdict / slot-2 dispatch: stack identity+KL+paired,
cpu5c availability, slot-2 result or hold reason, board
recount + refill trigger, promotion packet go/no-go draft.

### Reprioritization #3 — 2026-12-29 ~02:57 IST (s711, checkpoint 3/5, pulled forward from ~04:15)

Board at origin/main `71ea4cc` (PR #400 merged), last
line per id: **681 done / 22 todo / 4 doing / 6 blocked**
(713 unique). Todo > 10, so no rule-7 refill. Doing:
s696 (duplicate B-tile claim row, finisher to reconcile,
not edited here), s701 (stack + slot 2, running), s703
(promotion packet), s711 (this checkpoint). Pulled
forward: the checkpoint-3 inputs (s709 park verdict,
s705/s706 unblock lane, s707/s680/s681 fences) all
landed by ~02:57, and slot 2 is already dispatched, so
waiting to 04:15 would only delay the attn/head order
below. Checkpoints 4-5 still owed (~05:45, ~07:00 or
earlier on slot-2/slot-3 verdict). This checkpoint
edits no row but s711 (claim-first).

What changed since Reprioritization #2 (PR #392, order
stack > slot 2 > slot 3/promotion > s709 close >
s708 gated > s710 > parallel lanes):

- **s709 diet2 PARKED, row done** (PR #397 close,
  DEAD-ENDS #31): exact identity ALL PASS + KL 0.0
  bitwise, but paired pp128 full bundle **1.0183** /
  dec 0.9850 [GH Actions t1 EPYC 7763 run 52413265770],
  skip-qk pp128 1.0025/dec 1.0039, pp512 1.0229
  [9V74 run 52416949907], A/A clean — below the 1.02
  row gate and the 1.05 promotion gate. Standalone
  diet2 is dead for tonight; it survives only inside
  the measured stack ratio (s701). No gate-chasing,
  no third bench. Reprio #2 item 4 is discharged.
- **s697 B-tile remains the promotion-grade win**
  (unchanged): paired [GH Actions t1 EPYC 9V45 run
  52410563374] pp128 **1.1852** / pp512 1.1248,
  dec >= 0.99, identity + KL 0.0 PASS. It is the
  fallback arm if the stack fails any gate.
- **Stack + slot 2 (s701) RUNNING**: stack candidate
  built (PR #394), bench-notices/gate fixes landed
  (PR #396, #399 — notices survive verdict failure,
  pod candidate=btile fallback arm), bench-s701 run
  52420522099 in progress at this checkpoint. Slot 1
  stays inconclusive-and-counted (s700, cpu3c, A/A IQR
  16.86%); slots 2-3 are cpu5c only, exactly-3 total,
  no 4th, no cpu3c substitution. Slot 2 still owes
  the residue/ggml baseline denominator slot 1 missed.
- **s703 promotion packet doing, no flip yet**:
  `docs/PROMOTION-BTILE-S703-PACKET.md` gates PASS on
  Actions evidence; flip waits on slot-2 cpu5c
  pp>=1.05/dec>=0.99 (stack or btile fallback) and/or
  coordinator word, then slot 3 confirms. Rollback =
  revert to `engine-v20-residue`. Ambiguous/noise =
  park, no promotion (Jon conditional pre-approval
  00:44 IST, gates intact).
- **Unblock lane discharged** (PR #398): s705 RMSNorm
  proof DONE (bound gamma_n/2+6u, obligation 3
  discharged by shipped `guard_finite(ss)` 5/5 sites,
  harness 888 cases; paper proof, not machine-checked)
  and s706 embed Q6 priced-null KILL (Amdahl ceiling
  0.01% decode, contig 16.7x RSS-invalid). s707 phone
  pack prep DONE + s680/s681 later-Qwen metadata
  fences DONE (PR #400; kernel_missing named, suites
  12/12 + 54/54, metadata only, no engine claim,
  downloads still paused). Parallel-lane item 7 of
  Reprio #2 is mostly discharged; what remains is
  s695 quiet parity + s704 ride-along only.
- Hypotheses: H1 held pp128 / partial pp512 (s697);
  H2 still untested until slot-2 cpu5c A/A reports;
  H3 unmeasured (slot 2 owes the ratio); H4 narrowed
  to stack-or-btile, diet2 standalone refuted; H5
  holds (todo 22 > 10, no refill).

New order (supersedes Reprioritization #2):

1. **Finish slot 2 (s701) and read it clean**: stack
   vs shipped residue vs ggml, cpu5c only, residue A/A
   preflight IQR <=3% or abort-inconclusive (counts).
   If stack identity/KL/paired fails, btile-alone is
   the arm (PR #399 fallback) — never diet2 standalone.
   Report stack/residue, btile/residue if run, and
   residue/ggml separately, machine+threads labelled;
   never multiply component gains on paper.
2. **s703 packet go/no-go on the slot-2 verdict**:
   PASS (pp>=1.05/dec>=0.99, identity, KL parity, CI
   green) -> promotion PR prepared, flip only per §5
   + slot-3 confirmation; FAIL/noise -> park, packet
   records why, residue stays shipped. Notebook sync
   and rollback line checked before any flip.
3. **Attn second pool is the next engine lever**
   (s699: attn 9.90% prefill / 10.53% decode, second
   pool both axes after TU): claim-first from existing
   todo lane — s567 kvouter quiet pp512 first (exact
   already, speed unmeasured), then s598 decode attn
   partition / s619 kv block layout / s617 kvread
   cvtph as priced. Exact forms only; paired gates on
   GH Actions t1 (VM contended numbers are shares/
   identity only, per s581/s697 VM inconclusives);
   A/A in gate or the result is inconclusive, not a
   win. No RunPod time for attn — slots are spoken for.
4. **s708 head Q6 stays gated, now explicitly
   kill-or-clear**: head pool 19.32% decode (s699)
   keeps it material, but dispatch requires s581
   quiet/Actions paired >=1.03 first; s581's contended
   0.7614/0.954 is not evidence either way. One quiet
   s581 attempt off the critical path; below 1.03,
   s708 closes per its kill line instead of lingering.
5. **Slot 3 (s702) ~06:00 IST + promotion**: stacked
   exact wins only, cpu5c only, same noise protocol;
   feeds §5 exactly as written. s704 t2/t4 threading
   arms ride along slots 2-3 only if t1 A/A clean and
   pod time remains — they never displace t1 rounds.
6. **s710/s686 after slot-2 verdict**: B-tile win ->
   1.7B/4B transfer proceeds; B-tile kill -> transfer
   half dies, s686 auto-RAM portable-store drop
   survives alone. s695 quiet parity re-run fills
   quiet windows only.
7. **Metadata to morning, nothing more**: s680/s681
   fences are the later-Qwen deliverable; s682 trunk
   and s684 Qwen4 full-file stay gated on kernels /
   shard sha256; no downloads resumed (Jon-paused,
   card spam + ~2 MiB/s egress cap), no 27B load.

Blocked dispositions (still 6, none edited here —
claim-first, owners close against evidence):
s42 claude + s175 jewel: evidence DONE via s705
(PR #398), closable by owners; s155 jewel: priced-null
KILL via s706, closable by owner; s209 jewel: prep
DONE via s707 (PR #400), exact remaining blocker =
Jon device time (~15 min sheet), s179 same gate;
s38 claude: s704 ride-along evidence in slots 2-3,
Ryzen confirm optional Jon-side; s442 quill: metadata
validated, exact blocker = Jon-paused VM shard
download (bitmaps preserved), clears only when Jon
unpauses broker resume, then s684. No blocked row is
unblocked by assertion.

Next checkpoint ~05:45 IST (4/5), or earlier on
slot-2 verdict: slot-2 ratios + A/A, s703 go/no-go,
attn lane claim + first paired, s581/s708 gate state,
board recount + refill trigger, slot-3 dispatch plan.

### Reprioritization #4 — 2026-12-29 ~03:53 IST (s711, checkpoint 4/5, pulled forward from ~05:45)

Board at origin/main `17de346` (PR #406 merged), last
line per id: **683 done / 23 todo / 4 doing / 6 blocked**
(716 unique). Todo 23 > 10, so no rule-7 refill; the
refill trigger stays armed (todo <=10 => refill to >=100
meaningful gated rows before new work). Doing: s696
(duplicate B-tile claim row, finisher to reconcile, not
edited here), s701 (stack + slot 2, still running long,
below), s703 (promotion packet), s711 (this checkpoint,
claimed by quill). Open PRs are only stale #219/#144;
no open s701/s715 PR. Pulled forward because the
checkpoint-4 inputs (attn pricing, s715 garnish verdict,
stack stratum split) all landed by ~03:53 and the
garnish/promotion decision below must freeze before
slot 3, not at 05:45. Checkpoint 5/5 still owed
(~07:00 IST or earlier on slot-3 verdict). This
checkpoint edits no row but s711 (claim-first); in
particular it does not touch s701's worktree or dispatch
any RunPod pod.

What changed since Reprioritization #3 (PR #401, order
slot 2 > s703 > attn pool > s708 > slot 3 > s710 >
metadata):

- **Slot 2 (s701) still running, NO verdict yet, and
  the stack is stratum-split.** Bench-s701 Actions runs
  since Reprio #3: 52420522099 success, 52424517141 and
  52426336761 gate-failure (notices landed PR #403/#405
  so numbers survive). Measured [GH Actions t1]: EPYC
  9V74 stack/residue pp128 **1.2032** (A/A 0.9930,
  run 52424517141); Xeon 6975P-C pp128 **0.9817**
  (52420522099); Xeon 8573C pp128 **0.9679** / pp512
  **0.9541**, tg128 1.0026 / tg512 1.0030 (52426336761,
  A/A 0.9959-1.0028, identity ok all shapes). Read:
  B-tile cap is an AMD-stratum pp win and an
  Intel-stratum pp loss (0.954-0.982); decode >=0.99
  held on Xeon. The s701 lane is actively fixing this
  in its own worktree (`quill/s701-vendor-cap`, H7
  vendor-cap amendment pre-registered locally at
  `fce53c3`, uncommitted `vnni_prefill.c` edit in
  flight at this checkpoint): cap B8/B4 only on
  AuthenticAMD, shipped lane16 elsewhere, cpuid
  vendor cached, exact by the same re-tiling argument;
  predicted Intel pp ~diet2-only 1.00-1.03 (below the
  1.05 promotion gate, no regression), AMD unchanged.
  **No second RunPod dispatch from this checkpoint**:
  slot 1 stays inconclusive-and-counted (s700 cpu3c,
  A/A IQR 16.86%), slot 2 is s701's to dispatch cpu5c
  only after the vendor-cap gate, slot 3 is reserved
  below; exactly 3 total, no 4th, no cpu3c substitution.
- **Attn lane priced out exact, garnish filed**
  (s714 done, PR #402): attn is the second pool
  (9.90% pp / 10.53% dec, s699) but exact headroom is
  harvested — pp1.02 needs a >=19.8% attn cut, existing
  s567/s598/s617/s619 price <=1.003 / 1.000 / f32-1.000
  / DEAD #14, exp is 7-11% of attn (vector-exp ceiling
  <=0.8% dec). Reprio #3 item 3 (claim s567 first) is
  superseded by this pricing: no exact attn candidate
  at pp128/gen128 f32 t1. Filed s715 (FMA+denom garnish)
  and s716 (cvtph/guardless long-ctx f16 exact, zero at
  f32 pp128, large at ctx>=2048, todo).
- **s715 garnish: paired PASS, KL drift gate FAILED
  as written** (done, PR #404 transform + PR #406
  close; `perf-attn-fma-s715/` H1-H4 checked): paired
  [GH Actions t1 EPYC 7763 run 52424982435, 15 rounds,
  A/A in gate] pp128 **1.0120** / tg128 **1.0053** /
  pp512 **1.0208** vs shipped residue. Identity drift
  declared: candidate gen_sha `2369151496d5` all
  `--vnni` modes, f16 `fa5235af3dd1`, Paris PASS,
  `--attn exact` bitwise both arms. KL(candidate||
  residue) mean **0.0210**, max 0.0686, top1 31/32 —
  the pre-registered H2 drift gate (mean <=1e-6)
  failed by ~4 orders (Q8K bin flips amplify attn
  rounding; micro rel_l2 does not survive the
  quantizer) and is not retroactively moved. Quality
  vs ggml is exact-class: KL(ggml||candidate) **0.0356**
  vs KL(ggml||shipped) 0.0501 vs KL(ggml||attn-exact)
  0.0349 [VM t1] — shipped simd rounding was the
  outlier. Denom-only ablation is bitwise exact
  (`6f9867799d6f`): the denom-fuse half is salvageable
  exact, the FMA dot+V half is what moves the pin.
- **Metadata fences stand** (s680/s681/s707 done
  PR #400, Reprio #3): later-Qwen is metadata-only to
  morning, s682/s684 gated on kernels / shard sha256,
  downloads Jon-paused, no 27B load. Nothing changed.
- Hypotheses: H1 held pp128 on AMD stratum only
  (1.1852-1.2032), refuted as a vendor-blind claim
  (Xeon 0.954-0.982); H2 still untested (cpu5c never
  probed, slot 2 not yet dispatched); H3 unmeasured
  (residue/ggml RunPod denominator still owed by
  slot 2); H4 narrowed to a stratum-conditional stack
  (below) — ambiguous evidence still parks, per §5;
  H5 holds (todo 23 > 10, no refill).

New order (supersedes Reprioritization #3):

1. **Slot-2 verdict first (s701, its lane owns it)**:
   finish vendor-cap, re-gate on the combined stack —
   identity ALL PASS + KL 0.0 vs residue + Paris
   [VM t1], paired [GH Actions t1] on both strata
   (AMD pp>=1.05 expected unchanged ~1.20; Intel pp
   1.00-1.03 no-regression, tg>=0.99 both). Only then
   dispatch slot 2 cpu5c only: residue A/A preflight
   IQR <=3% or abort-inconclusive (counts), paired
   stack vs residue vs ggml t1 pp128/pp512 + gen128 +
   ctx512 decode, gen_sha/Paris every run, pod vendor
   recorded in the verdict. The pp>=1.05 gate is
   **stratum-conditional and reported as such**: an
   Intel pod can prove no-regression + decode + the
   residue/ggml baseline, it cannot pass (or fail) the
   AMD pp gate; an AMD pod must clear pp>=1.05/
   dec>=0.99. Nobody else dispatches a pod meanwhile.
2. **Slot 3 (s702) reserved as the final slot**:
   ~06:00 IST, after the slot-2 verdict and the
   garnish freeze (item 4), cpu5c only, same noise
   protocol, frozen promotion candidate vs shipped
   residue vs ggml. If slot 2 lands on Intel, slot 3
   is the last chance at an AMD-stratum RunPod
   confirmation; if slot 3 is also Intel or
   inconclusive, that is the exactly-3 budget spent —
   no 4th, no cpu3c, promotion parks for Jon (item 3)
   with the stratum evidence, however good the Actions
   AMD numbers look. s704 t2/t4 arms ride along slots
   2-3 only if t1 A/A clean and pod time remains.
3. **Promotion (s703) no flip yet, packet updated
   with the stratum split**: flip only if every §5
   gate passes unambiguously — identity, KL parity
   vs residue, paired pp>=1.05/dec>=0.99 on a named
   AMD stratum (Actions and/or RunPod) with Intel
   no-regression shown, CI green, notebook sync
   (rule 11), rollback = revert to
   `engine-v20-residue`. Jon's conditional pre-approval
   (00:44 IST) does not cover moving the pp gate to
   "1.00-1.03 on Intel counts as a win": if both
   RunPod slots miss the AMD stratum, the packet goes
   to Jon in the morning as a decision (ship
   vendor-dispatched stack on Actions AMD evidence +
   Intel no-regression, or hold), it does not flip
   overnight. Ambiguous/noise = park, as written.
4. **Stack garnish decision: FMA garnish OUT of the
   promotion stack tonight; denom-fuse exact salvage
   only.** s715's paired pass (1.0120/1.0053/1.0208)
   does not override its failed H2 KL-vs-residue gate
   (mean 0.0210 vs pre-registered <=1e-6) under §5
   gate 2 — gates are not retroactively moved for a
   ~+0.5-1.2% garnish with a thin tg margin (1.0053)
   and a pin move (`2369151496d5`). The exact-class
   quality vs ggml (0.0356 vs shipped 0.0501) is real
   evidence, recorded for Jon's morning decision, not
   an overnight promotion input. What may enter the
   stack is only the denom-fuse half (bitwise exact
   alone, priced +0.1-0.5% pp, s714), and only if the
   stack integrator re-gates the combined engine
   (identity pin unchanged, KL 0.0, paired) before
   slot 3 freezes — measured on the stack, never
   multiplied from parts; if that re-gate cannot land
   before the freeze, the stack ships without it.
5. **s708 head Q6 stays gated, kill-or-clear**:
   head pool 19.32% of decode (s699) keeps it
   material, but dispatch still requires s581
   quiet/Actions paired >=1.03 first (s581 todo,
   parked inconclusive contended 0.7614/0.954 — not
   evidence either way). One quiet/Actions s581
   attempt off the critical path, no RunPod time;
   below 1.03, s708 closes per its kill line instead
   of lingering into the morning queue.
6. **After slot-2 verdict**: s710 B-tile transfer
   1.7B/4B + s686 auto-RAM proceeds only on the
   vendor-cap form (transfer the dispatch, not the
   vendor-blind cap); s716 long-ctx f16 widen is the
   next attn lever (ctx>=2048 stratum, exact on
   finite, guard-semantics decision named on the
   row); s567/s598/s617/s619 stay priced-out at this
   stratum per s714, s598 threading belongs to s704;
   s695 quiet parity fills quiet windows only.
7. **Metadata to morning, nothing more**: s680/s681
   fences are the later-Qwen deliverable; s682 trunk
   and s684 Qwen4 full-file stay gated; no downloads
   resumed (Jon-paused, approval-card spam + ~2 MiB/s
   egress cap), no 27B load, no new paid compute
   beyond the exactly-3 RunPod slots.

Blocked dispositions (still 6, none edited here —
claim-first, owners close against evidence):
s42 claude + s175 jewel: evidence DONE via s705
(PR #398), closable by owners; s155 jewel:
priced-null KILL via s706 (PR #398), closable by
owner; s209 jewel: prep DONE via s707 (PR #400),
exact remaining blocker = Jon device time (~15 min
sheet), s179 same gate; s38 claude: s704 ride-along
evidence in slots 2-3, Ryzen confirm optional
Jon-side; s442 quill: metadata validated, exact
blocker = Jon-paused VM shard download (bitmaps
preserved), clears only when Jon unpauses broker
resume, then s684. No blocked row is unblocked by
assertion; s714/s715 close no blocked row.

Next checkpoint ~07:00 IST (5/5), or earlier on
slot-2/slot-3 verdict: slot-2 vendor + ratios + A/A,
slot-3 dispatch/result, s703 flip-or-park packet,
denom-fuse salvage re-gate state, s581/s708 gate
state, board recount + refill trigger, wrap/handoff
by 07:30 with north-star ratio stated honestly
(>=1.05 both axes paired same-machine or not reached).

### Reprioritization #5 — 2026-12-29 ~04:50 IST (s711, checkpoint 5/5, pulled forward from ~07:00 on slot-3 verdict; wrap prep for 07:30)

Board at origin/main `f5c8eb8` (PR #411 merged), last
line per id: **686 done / 22 todo / 2 doing / 6 blocked**
(716 unique). Todo 22 > 10, so no rule-7 refill; the
refill trigger stays armed (todo <=10 => refill to >=100
meaningful gated rows before new work). Doing: s696
(stale duplicate B-tile claim row — the work landed via
s697/stack, finisher to reconcile, not edited here) and
s711 (this checkpoint, claimed by quill on
`quill/s711-reprio5`; closing it below makes the board
687/22/1/6). This checkpoint edits no row but s711
(claim-first), dispatches no RunPod pod, flips no
pointer, resumes no download. Pulled forward because
the checkpoint-5 inputs all landed by ~04:45 (slot-3
verdict + promotion park, PR #411); waiting to 07:00
would add no evidence, only delay Jon's morning
decision. Wrap prep is therefore done early; the
07:30 wrap itself is Jon's decision (item 1), not
another checkpoint.

What changed since Reprioritization #4 (PR #407, order
slot 2 > slot 3 > promotion > garnish freeze > s708 >
s710/s716 > metadata):

- **Exactly-3 RunPod budget spent, all inconclusive,
  total ~$0.185, no retry/4th.** Slot 1 cpu3c ~$0.010;
  slot 2 cpu5c run 52429290924 ~$0.069 (s701, PR #409);
  slot 3 cpu5c t1 stack vs residue vs ggml run
  52432006176 ~$0.106 (s702, PR #411; preflight clean,
  section A/A IQR >3%, numbers not quotable, pod
  deleted + cleanup success). Vendor-cap stack
  (AMD B8/B4, else shipped lane16) landed PR #408 with
  identity ALL PASS + KL 0.0 [VM t1]; notice-grep bug
  (`::notice title=` dropped, slot-3 vendor
  unrecovered) fixed + regression test 17/17 in
  PR #411. No clean AMD-stratum RunPod pod was ever
  measured, and no residue/ggml RunPod denominator
  exists — both are unmeasured, not estimated.
- **Promotion PARKED for Jon, no flip (s703 done,
  PR #411).** Packet `docs/PROMOTION-STACK-S703-PACKET.md`.
  Shipped stays `engine-v20-residue`, notebook
  unchanged (rule 11: shipped engine unchanged).
  Stack = residue + s697 vendor-dispatched B-tile cap
  + s709 diet2 exact; FMA garnish s715 stays OUT
  (KL-vs-residue drift gate failed, reprio #4).
  §5 gates: identity PASS exact (gen_sha
  `6f9867799d6f`, f16 `4a9dee8c4031`, Paris), KL vs
  residue PASS bitwise 0.0, paired speed stratum-split
  ([GH Actions t1] AMD EPYC 9V74 pp128 **1.2032**;
  Xeon pp128 0.9817/0.9679, pp512 0.9541
  pre-vendor-cap, tg128 1.0026/tg512 1.0030; Intel
  post-vendor-cap pp ~1.00-1.03 predicted, not
  measured), RunPod confirmation inconclusive x3.
  Jon's conditional pre-approval (00:44 IST) required
  the paired confirmation; ambiguous/noise = park, as
  written. The pp>=1.05 gate was not redefined.
- **North star NOT reached.** Best labelled paired
  residue/ggml remains s648 [GH Actions t1] pp128
  0.7130 / decode 1.0785; stack/ggml pp is ~0.7-0.85
  class (packet), decode below ggml on GH strata.
  No >=1.05 both-axes same-machine claim exists.
- Hypotheses checked (final, §8): H1 held on AMD
  stratum only ([GH Actions t1] pp128 1.2032, decode
  in band, identity exact), refuted vendor-blind
  (Xeon 0.954-0.982), RunPod unconfirmed; H2 FAILED
  (cpu5c slots 2-3 also A/A >3%; 0/3 slots clean —
  cpu5c is not a quiet stratum at t1 either); H3
  unmeasured (no clean RunPod residue/ggml ratio);
  H4 held in its park branch (no candidate cleared
  §5, park evidence decisive, no ambiguous
  promotion, no quiet-rerun debt owed overnight);
  H5 held (todo 22 > 10 all night, no refill).

New order — Jon's morning queue (supersedes
Reprioritization #4; nothing below starts overnight
without Jon, no new paid compute, no downloads):

1. **Promotion decision (s703 packet, Jon only).**
   Option A: ship the vendor-dispatched stack on
   [GH Actions t1] AMD evidence (pp128 1.2032,
   identity/KL exact, decode pass, Intel
   no-regression by construction lane16+diet2) —
   flip PR carries notebook sync + STATUS, rollback
   = revert to `engine-v20-residue`. Option B: hold
   for a clean AMD-stratum paired run (new RunPod
   budget, quiet AMD host, or Actions stratum
   replication incl. Intel post-vendor-cap pp
   measurement) and re-decide on that evidence.
   Option C: reject/park the stack and keep residue
   shipped; s697/s709 evidence stays on record.
   Sub-decisions, not bundled into any option: FMA
   garnish s715 (paired 1.0120/1.0053/1.0208
   [GH Actions t1], KL drift gate failed mean
   0.0210, quality vs ggml exact-class 0.0356 vs
   shipped 0.0501 [VM t1], pin move
   `2369151496d5`) and denom-fuse exact salvage
   (bitwise exact alone, only if re-gated combined).
2. **s708 head Q6, kill-or-clear via s581.** Head is
   19.32% of decode (s699 head-argmax pool). Gate
   unchanged: s581 quiet/Actions paired >=1.03
   first (s581 todo, contended 0.7614/0.954 is not
   evidence), then engine decode >=1.02 paired
   exact; below 1.03 s708 closes per its kill line.
   No RunPod time; quiet window or Actions only.
3. **s716 long-ctx f16 cvtph/guardless exact**
   (scopes s617, stratum s420): zero at f32
   pp128/gen128, large at ctx>=2048 (s506 fullcvt
   1.81-1.94x attn f16 [VM t1]). Needs Rattle F16C
   intrinsic exposure (upstream ask) or guardless
   with s277 inf/NaN semantics decided+proved —
   that semantics call is Jon's. Gate: ctx4096
   `--kv f16/auto` paired decode >=1.05, exact f16
   pin, f32 regression 1.000.
4. **s710 B-tile transfer 1.7B/4B + s686 auto-RAM:**
   transfer the vendor-cap dispatch, not the
   vendor-blind cap. Gate: 4B `--vnni auto` Paris
   within MemAvailable (s168 auto OOM rc-9,
   RSS 4.30 GB), 0.6B gen_sha `6f9867799d6f`
   regression, paired pp/dec vs ggml labelled by
   machine+threads. Sequenced after item 1: if the
   stack ships, transfer from shipped; if it parks,
   transfer is still valid candidate work.
5. **Rest of todo (22), in order:** s704 threading
   t2/t4 (RunPod ride-along evidence never landed
   clean — all 3 slots inconclusive — so the
   decision is still owed and needs Jon-approved
   unquota'd hardware; re-scopes s38); s695 harness
   parity quiet-window re-run (fills quiet windows
   only); s682 Qwen3.5 trunk / s684 Qwen4 load stay
   gated on kernels / shard sha256, downloads
   Jon-paused, no 27B load; s567/s598/s617/s619
   stay priced-out at pp128/gen128 f32 t1 per s714
   (s716 supersedes s617's live part); remaining
   refill-era rows (s179/s420/s444/s597/s600/s610/
   s611/s622/s628) unchanged, hypotheses-first,
   exact+paired gates as written. s696 stale
   duplicate doing row: finisher reconciles against
   s697/stack evidence, nobody else edits it.

Blocked dispositions (still 6, none edited here —
claim-first, owners close against evidence):
s42 claude + s175 jewel: evidence DONE via s705
(PR #398), closable by owners; s155 jewel:
priced-null KILL via s706 (PR #398), closable by
owner; s209 jewel: prep DONE via s707 (PR #400),
exact remaining blocker = Jon device time (~15 min
sheet), s179 same gate; s38 claude: threading
decision still open, s704 evidence did not land
clean in slots 1-3, Ryzen confirm optional Jon-side;
s442 quill: metadata validated, exact blocker =
Jon-paused VM shard download (bitmaps shard2
5459/6674, shard3 576/1168 preserved), clears only
when Jon unpauses broker resume, then s684. No
blocked row is unblocked by assertion; slot-3 /
promotion park closes no blocked row.

Wrap criteria (§8) check: 5/5 checkpoint amendments
appended; 3 RunPod slots run and explicitly
inconclusive with A/A evidence, ~$0.185 total;
candidate parked with packet + kill-line evidence,
shipped `engine-v20-residue` unchanged; board
recounted 686/22/2/6 at `f5c8eb8` (687/22/1/6 after
s711 closes), todo >10, no refill; STATUS.md entry
below with labelled paired numbers only; handoff
names next lever (Jon promotion decision, then
s708/s716/s710) and exact blockers above; north
star stated not reached with ratios. Estimate vs
actual: checkpoints 2-5 all pulled forward on
evidence landing early (5/5 at ~04:50 vs ~07:00
planned, wrap 07:30); RunPod spend ~$0.185 of the
exactly-3 budget, 0/3 clean vs H2's >=2/3 clean
predicted — the stratum, not the candidate, was
the night's failed assumption. Remaining to 07:30:
no new pod, no flip, no download; quiet-window
work only (s581/s695) if a lane picks it up, and
Jon's morning decision starts at item 1.
