# Lane 5/10 — Threading + hardware matrix + bench fairness (llm.rattle)

Planning only, 2026-12-28. Base origin/main `adbfb77`, shipped
`engine-v20-vnni`, Qwen3-0.6B Q4_K_M, `gen_sha 6f9867799d6f`,
board 570/92/1/6. No bench/spend/provisioning here. Hypotheses are
pre-registered shape: owning task copies into its README
`## Hypotheses` before first run (rule 12), fills checked after.
Estimates agent-minutes median (p10–p90), excl. quiet-machine wait.

## 0. Evidence baseline (all numbers keep their label; nothing new measured)

- Threading reference: `archive/engine-threaded2/` (v12-based,
  static row-group/tile partition, bit-identical `6f9867799d6f` at
  t1/t2/t4): t2 paired prefill +23–25% / decode +4–15% vs t1
  [VM t2]; t4 decode 0.74–0.79× is the VM ~1.5-CPU shared-quota
  artifact (4 vCPU visible), not a design verdict
  (`docs/THREADPOOL-DESIGN.md`, s136/s137). Threaded2 vs ggml t2
  (v17 era): pp 46.8% / dec 86.7% [VM t2] — decode is closer at
  t2 than t1, prefill is the bigger gap.
- Dispatch: spin-generation 0.144 µs vs condvar 31.8/40.2 µs,
  barrier 45.5/36.2 µs, spawn 30.0/27.1 µs [VM t2] (s138);
  197 dispatches/step ⇒ ~28 µs/step ≈ 0.09% of the 33.333 ms
  normed step [VM t1]. DEAD-ENDS #11 closes dispatch-count /
  sync-granularity reduction in that scope; reopen only if
  dispatch share re-measures >~2% of step on unquota'd hardware
  or the win is bandwidth, not granularity. DEAD-ENDS #12 closes
  widest-first AVX512-VNNI streaming decode on this VM
  (~0.47× streaming [VM t1]); per-machine measured dispatch is
  required — the same discipline applies to thread count.
- Profile shape: decode 85.93% matvec / 14.07% attention+rest,
  attention 10.39% at ctx ~191 and growing (`archive/profile2/`
  via THREADPOOL-DESIGN). Amdahl model: step = 33.333×(0.141+
  0.859/s) ms [VM t1 normed]; s=1.32⇒1.26×, s=1.5⇒1.40×,
  s=2.0⇒1.75×. This is the check model, not a promise.
- Actions variance is the central fairness problem. Same method,
  t1 pinned cpu0, 7 rounds interleaved: EPYC 9V45 runner gave
  vnni/ggml pp 0.8584 / dec 0.6512 [GH Actions t1] (run
  52243628725); Intel Xeon 6975P-C runner gave vnni-auto/ggml
  pp 0.6686 / dec 1.097 [GH Actions t1] (run 52248069045), with
  decode2/ggml dec 1.0093 there vs 0.7756 on EPYC. The ggml
  denominator swings by runner ISA/backend; paired candidate-vs-
  previous-shipped within one session (vnni pp 2.2151 / dec
  0.9854 vs kvauto [GH Actions t1]) is the portable claim.
  `docs/GITHUB-ACTIONS.md` already rules: Actions is a
  correctness/proof gate, never a perf source; bench numbers
  there are not comparable to [VM]/[Colab]/phone.
- Runpod cpu3c OUT (`bench-runpod/README.md`): 4 vCPU=2 phys×SMT; 8 vCPU A/A IQR 4.0–26.7%, ~10× slow runs, SKU lottery; steal 0.000% while slowing — A/A gate, not steal/loadavg, is the contention signal. Paired ratios transferred (<0.5%), absolutes fell 13–31%. Paid ~$0.078/26 min.
- VM fair bench anchor: kvauto/ggml paired pp 0.5382 / dec
  0.7734 [VM t1] (bench-fair6); decode2 dec 1.0639× paired
  quiet [VM t1] (s457). ggml arm there: `-p 128 -n 128 -r 1
  -t 1`, tg128 depth-0 vs engine decode ctx128–254 — engine
  handicapped on depth, disclosed, not yet fixed (P5-22).
- Colab: notebook static-validated (35 specs, CI check), never executed; no [Colab tN] numbers; MCP 401; rule 9 host restriction; s196 blocked.
- DigitalOcean: ephemeral per-second bench approved by Jo
  (s188 harness / s189 provision+baseline blocked / s190
  regression alert; defaults c-4-intel fra1, GH Actions
  nightly+dispatch, token as GH secret only, $5/mo spend
  alert); account/token creation is Jo's step; nothing
  provisioned or spent.
- Phone: realme RMX3741, Termux available, NEON SDOT modeled only, zero phone numbers; s179 todo, s209 blocked.
- Lemonbuds (methods, not numbers): ISA-tier table (AMX/AVX512-noAMX/AVX2/old-Xeon/M1) + barrier-free stages (+50% beside busy program, upstream). Adopt tier-labelled matrix, barrier-free design (P5-03), busy-neighbour as measured condition. Upstream tok/s ≠ local predictions.
## 1. The single quotable north-star claim format

One format, used everywhere (README, kanban, chat, release):

> **rat/ggml pp `R_pp` / dec `R_dec` paired-median [MACHINE tN,
> ISA-tier, pinning], Qwen3-0.6B Q4_K_M (sha `ac2d9771…d524a`),
> pp128/gen128 depth-matched, N rounds interleaved order-rotated,
> A/A IQR `x%`, loadavg `a→b`, gen_sha `6f9867799d6f` all rounds,
> ggml b13368 `-t N` same quant; session `<id/date>`.**

Rules that make it honest:

1. Ratio only, paired per round, median of pairs; absolutes may
   accompany but never travel across machines. Never compare
   across machines, thread counts, quants, or depths.
2. Same threads both sides (rat `--threads N` = ggml `-t N`),
   same model file sha, same pp size, decode depth matched
   (P5-22) or the handicap stated in the claim line itself.
3. A/A arm in the same session (shipped binary twice, or ggml
   twice at t>1 until rat t>1 exists): claim is quotable only
   if A/A paired-median ∈ [0.98, 1.02] and A/A IQR ≤3% for the
   metric quoted (Runpod rule, generalised). Otherwise the
   session is labelled `noisy — ratios indicative only`.
4. Fingerprint in the label: CPU model, ISA flags that change
   dispatch (avx512_vnni / avx_vnni / amx / vbmi / neon-sdot),
   physical cores vs SMT, cgroup quota, pinning. A claim
   without a fingerprint is a draft, not a claim.
5. Hypotheses committed before the run; identity gate
   (gen_sha + Paris) every round or the session is void.
6. "Faster than ggml" may be said only when: R_pp ≥1.00 **and**
   R_dec ≥1.00 in the same session, A/A gate passed, depth
   matched, on a machine with ≥2 physical cores unquota'd (or
   quota ≥ N), reproduced in a second session on the same
   fingerprint class (different day/runner instance), with the
   lower bound of the paired-ratio IQR ≥0.98 on both metrics.
   One metric ≥1.00 is "decode parity-or-better [label]" /
   "prefill parity-or-better [label]", never "faster".
   A single-session Actions result (e.g. dec 1.097 on Xeon
   6975P-C [GH Actions t1]) is explicitly not sufficient:
   runner lottery can manufacture it.
7. Threading claims use the same skeleton with rat tN / rat t1
   or rat tN / ggml tN; scaling efficiency = (tN/t1)/N stated
   beside it, prefill and decode separately, always.

## 2. Waves
- A (VM, no spend): harness P5-20..24 + pool P5-01/02 in parallel.
- B (VM t2, Actions stratified): scaling/autotune P5-05..11, P5-25.
- C (real multicore box): t4/t8, NUMA, barrier-free P5-03/04/07/08 — venue-gated (DO/Colab/phone; Actions t4 shape only).
- D (standing): matrix/cost/CI P5-27..34. E (unblocks): Colab/DO/phone P5-35..40, Jo steps named, no spend without them.
Owner J=Jewel lane, Q=other agent, Jo=Jo only. P0 blocks honesty/pool, P1 next-lever, P2 completeness.

## 3. Tasks — A. Threadpool design (stages, stealing, exactness)

### P5-01 Pool port to shipped lineage (static partition, spin-gen)
- Wave A · P0 · Depends: none (design s136 done) · Maps: s590,
  s591, s596, s597 (partial), THREADPOOL-DESIGN port plan.
- Files: new `engine-v21-threaded/` candidate (transform.py
  anchored on `engine-v20-vnni/engine.rt`; note design doc
  assumed kvauto base + `engine-v19-*` prefix auto-discovery —
  re-anchor and extend `tools/check_transforms.py` prefix list
  for v21, or name to match discovery; decide in-task, record),
  `docs/THREADPOOL-DESIGN.md` amendment, candidate README.
- Steps: range forms for kinds 0–9 (decode Q4 64-row, Q6 32-row,
  fallback 16-row; prefill tiles 4/1/8/1/64/32-row; argmax
  32-row kind 9 with padded slots, smallest-index reduce);
  Pool + `pool_new/run/exec/worker/start/shutdown`, SeqCst
  Dekker pairs on all four park edges (design §3 — Release/
  Acquire deadlocks, seen live in engine-threaded); main =
  worker 0; `--threads/--spin/--min-bytes` CLI + banner suffix;
  64 B-aligned out/KV alloc (s140 FS-4/FS-8); tlane `vec!` →
  stack `[i32;128]`; cache-padded pool fields
  `#[repr(C, align(64))]`; t1 fast path = today's serial code,
  no workers spawned. VNNI foreign-C TUs: confirm each TU entry
  is row-range callable and reentrant (no static scratch) —
  if a TU holds state, that kind stays serial in v1 and is
  listed, not silently shared.
- Hypothesis [VM t2]: dec t2/t1 paired 1.15–1.30, pp128 t2/t1
  1.20–1.30, t1 vs shipped 1.00±0.02 [VM t1], sync ≤0.5% of
  step [VM t2]. Why: threaded2 +23–25% pp / +4–15% dec vs v12
  t1; Amdahl s=1.32⇒1.26×; dispatch 0.09% [VM t2] (#11).
  VNNI prefill share is larger now, so pp scaling may beat the
  band — band is pre-registered, miss is information.
- Gate: gen_sha `6f9867799d6f` (f32) + `4a9dee8c4031` (f16)
  at t1/t2/t4; `--score` byte-identical; QA 30-prompt ids vs
  shipped; argmax 512 greedy tokens 0 diffs tN vs t1;
  check_transforms green; simplify notes ≤1; ASan/UBSan exact
  harness for any touched foreign TU.
- Kill: t1 regression >2% paired [VM t1] (fast path broken) or
  any exactness diff — stop, do not bench around it.
- Est: 240 (120–480) · Owner J · Risk: transform anchor drift
  v19→v20; foreign-TU reentrancy unknown. · Jo: promotion /
  default-threads flip only; build itself pre-authorized shape.

### P5-02 False-sharing + alignment closure
- Wave A · P0 · Depends P5-01 · Maps s592, s140 FS-1/2/4/6/8 · Files: alloc helper, FALSE-SHARING-AUDIT status, `tools/check_threadpool_audit.py` needles→v21, CI step.
- Steps: partition boundaries 64 B multiples on aligned base; argmax slots one line each; generation/done/parked separate lines; per-worker scratch stack-only re-inventoried vs v20 kernels.
- Hypothesis [VM t2]: padding moves dec t2/t1 +0.00–0.03 vs unpadded (slots written once/step); >0.05 ⇒ profile, likely noise.
- Gate: audit PASS + P5-01 exactness. Est 60 (30–120) · J · Risk low · Jo no.

### P5-03 Barrier-free stage pipeline design (Lemonbuds method #8)
- Wave C design / B spike · P1 · Depends: P5-01 landed ·
  Maps: new (no board row; propose s6xx), DEAD-ENDS #11 reopen
  scope check, s598/s599 adjacent.
- Files: `docs/BARRIER-FREE-STAGES.md` (design), spike dir
  `perf-stagepipe/` (micro only, no engine integration).
- Steps: design where the per-matvec barrier (`done==N-1`
  wait) is the cost on real multicore: straggler tail per
  dispatch ×197/step. Stages without global barriers:
  (a) layer-stage pipeline — worker groups own QKV / attn /
  gate-up / down stages with SPSC ring handoff, token k+1
  QKV overlaps token k down-proj only where dependencies
  allow (residual stream is the serial spine — price the
  true dependency graph first, most of a layer is chained);
  (b) split-K / split-row with late-join: main proceeds to
  independent work (quantize next input, rope) while tail
  workers finish, joining at first true consumer;
  (c) duplicate-late-lot: after a deadline, main recomputes
  the unfinished lot itself; first finisher wins via atomic
  claim per lot; loser result discarded. Exactness: lot
  output is a pure function of (weights, input) with fixed
  accumulation order, so duplicate computation is
  bit-identical by construction — prove by gen_sha at t2/t4
  with forced-late injection (test hook delays a worker).
  Busy-neighbour condition (upstream +50% claim shape):
  measure with one core saturated by a spinner — barrier
  design degrades to slowest core, duplicate-late-lot should
  degrade gracefully. That robustness, not peak tN, is the
  Lemonbuds lesson worth importing.
- Hypothesis [DO c-4-intel t4 or Colab t2]: barrier-free /
  barrier dec paired 1.00–1.05 quiet, 1.10–1.40 with one
  busy neighbour core; pp 1.00–1.03 quiet (tiles larger,
  tail amortised). Why: dispatch itself is 0.09% [VM t2]
  (#11 closed); only straggler tail + neighbour contention
  can pay. If quiet gain <1.02 and neighbour gain <1.10,
  close as dead-end entry with scope.
- Gate: exactness incl. forced-late + duplicate-winner races
  (1000-step soak, gen_sha stable); no busy-spin burning
  quota/battery beyond spin budget.
- Kill: dependency graph shows <5% of step overlappable, or
  micro <1.02 quiet and <1.10 busy — write DEAD-ENDS entry,
  do not integrate.
- Est: design 120 (60–240), spike 240 (120–480) · Owner J ·
  Risk: complexity/exactness race surface; VM quota makes
  local t4 measurement meaningless — needs Wave C box.
  · Jo: no (spike); integration = promotion-class decision.

### P5-04 Work-stealing vs static partition
- Wave B/C · P2 · Depends P5-01 · Maps s597, design §5 · Files: `perf-steal/`, `--partition static|steal|guided` (default static).
- Steps: instrument per-worker finish spread per kind; if p95/median >1.15 at t4, guided self-scheduling (chunk=remaining/2N, fetch-add per lot, lots = row-group multiples ⇒ 64 B boundaries + per-row order unchanged ⇒ bit-identical); price atomic vs smallest lot (~50 µs t1 class).
- Hypothesis [VM t2]: steal/static dec 0.99–1.02 (homogeneous groups, tiles ±1% [VM t1]); [t4 unquota'd]: 1.00–1.06 if imbalance exists.
- Gate: exactness t2/t4. Kill: <1.02 at t4 real box ⇒ keep static. Est 120 (60–300) · J/Q · Risk VM quota misleads, verdict on Wave C box · Jo no.

### P5-05 Attention + quantize partition (the serial 14%)
- Wave B · P1 · Depends: P5-01 · Maps: s598, s599, s600.
- Files: candidate transform (new kinds 10/11), design doc §4
  amendment.
- Steps: decode attention partition by KV head (nkv=8, d=128;
  per-head output disjoint, softmax per head unchanged ⇒
  exact); prefill attention by query-row block; quantize_input
  / rmsnorm_quant partition by 256-block groups (amax per
  block is local ⇒ exact); rope/KV-write stay serial until
  priced. This raises Amdahl ceiling: parallel share
  0.859→~0.95 at ctx191, more at long ctx where attention
  grows (s420 ctx4096 synergy).
- Hypothesis [VM t2]: dec t2/t1 gains +0.03–0.08 over P5-01
  pool at ctx128–254, +0.10–0.20 at ctx2048 (attention share
  larger); pp +0.00–0.03. Why: 10.39% attention share at
  ctx~191 (profile2), serial remainder halves the t2 win.
- Gate: gen_sha t1/t2/t4 both KV modes; long-ctx exactness
  ctx2048 gen64. Kill: <+0.02 dec at ctx2048 ⇒ keep serial,
  simpler pool wins.
- Est: 180 (90–360) · Owner J · Risk: KV layout false sharing
  across heads; f16 attn simplify-note interaction. · Jo: no.

## 4. Tasks — B. Scaling curves, topology, pinning, autotune

### P5-06 Scaling curve protocol + t2 curve on VM (prefill ≠ decode)
- Wave B · P0 · Depends: P5-01, P5-20 (A/A gate) · Maps:
  s590, s591, s644.
- Files: `bench-scaling/` (runner + README hypotheses),
  reuses `bench-actions/run.py` pairing core via P5-24.
- Steps: one session shape everywhere: arms rat t1, rat t2,
  ggml t1, ggml t2 (+A/A), pp128/gen128, ≥9 rounds
  order-rotated interleaved, pinned disjoint physical cores
  where topology allows; report pp and dec scaling separately
  (efficiency, not just ratio), per-kind stats line captured.
  VM run is t2-only quotable; t4 on VM recorded as
  quota-artifact demonstration, labelled non-quotable.
- Hypothesis [VM t2]: rat dec eff 0.58–0.65, pp eff 0.60–0.68
  (t2/t1 1.15–1.36); ggml dec eff higher (mature pool) —
  rat/ggml dec ratio improves t1→t2 by +0.03–0.10, pp ratio
  flat ±0.03. Why: threaded2 dec 86.7% of ggml t2 vs ~77%
  class t1 (v17 era); prefill gap is kernel, not threads.
- Gate: A/A IQR ≤3%; loadavg gate P5-21. Kill: none —
  measurement task; noisy session ⇒ rerun, not publish.
- Est: 90 (45–180) + idle-wait risk · Owner J · Risk: VM
  contention (steal/quota) inflates IQR; quiet window needed.
  · Jo: no.

### P5-07 t4/t8 scaling curves on an unquota'd box
- Wave C · P1 · Depends: P5-06 protocol, one of P5-35/37/39
  (Colab t2 only ⇒ t4/t8 need DO or phone or Actions-shape) ·
  Maps: s644 extension, new row.
- Files: `bench-scaling/` results per fingerprint; matrix
  table P5-27.
- Steps: t1/t2/t4(/t8 if ≥8 physical) rat vs ggml same N,
  pp128 + pp512 (prefill scaling improves with size) and
  dec ctx128 + ctx2048 (attention share moves scaling);
  SMT on/off arms separated (t4=4 phys vs 2 phys×SMT are
  different claims — Runpod 4-vCPU lesson); efficiency curve
  + knee identification (bandwidth saturation point).
- Hypothesis [DO c-4-intel t4]: rat dec eff 0.45–0.65, pp512
  eff 0.65–0.85; ggml dec eff 0.55–0.75. Decode is
  bandwidth-bound streaming (DEAD-ENDS #12 regime), prefill
  compute-bound — curves must diverge; if they don't, suspect
  quota/neighbour. [Actions t4, stratified]: shape only.
- Gate: fingerprint + A/A per t; quota ≥ N verified
  (cpu.max / nproc / siblings). Kill: A/A IQR >3% at t4 on
  DO ⇒ venue fails P5-38 gate, curves move to phone/Colab.
- Est: 120 (60–300) per venue · Owner J · Risk: venue noise;
  spend if DO (P5-37). · Jo: spend flag if DO/Runpod.

### P5-08 NUMA / cache-topology discovery + first-touch placement
- Wave C · P2 · Depends: P5-07 venue with ≥2 NUMA nodes or
  chiplet L3 domains (EPYC Actions/Runpod class; DO c-4-intel
  likely single node — record that) · Maps: new row.
- Files: `tools/topology.py` (lscpu/sysfs parser: cores, SMT
  siblings, L2/L3 sharing, NUMA node per CPU, cgroup cpuset+
  quota), bench README topology block auto-filled.
- Steps: repack allocation first-touch by the worker that
  will stream it (parallel load already partitions disjoint
  rep ranges — align load partition = compute partition so
  pages land node-local); interleave vs local A/B; L3-domain
  aware chunk assignment on EPYC (row groups to same-CCX
  workers first).
- Hypothesis [EPYC t4]: node-local first-touch dec +0.00–0.08
  vs main-thread alloc; single-node Intel: 0.99–1.01 (null
  expected, recorded). Why: decode streams ~weights/step;
  remote-node bandwidth is the only mechanism.
- Gate: exactness unchanged (placement only). Kill: <1.02 on
  a 2-node box ⇒ document, no code kept beyond topology tool.
- Est: 150 (75–300) · Owner J/Q · Risk: venue may never
  expose NUMA (containers hide it) — tool still pays for
  fingerprinting P5-25. · Jo: no.

### P5-09 Pinning policy (compute + bench)
- Wave B · P1 · Depends: P5-08 tool (siblings part) · Maps:
  s595 adjacent, new row.
- Files: engine `--pin auto|none|list` (sched_setaffinity via
  foreign TU or Rattle std if exposed — check first; if std
  lacks it, small audited TU, tested-not-proved label),
  bench runner pinning already taskset-based (extend to sets).
- Steps: pin workers to distinct physical cores (one per SMT
  pair first), main on core 0; bench arms pinned to the same
  set for rat and ggml; phone variant: pin to big cores only
  (P5-40). Measure pinned vs unpinned vs SMT-packed.
- Hypothesis [VM t2]: pinned/unpinned dec 1.00–1.05 (quota
  dominates); [DO t4]: 1.02–1.10, IQR halves. Why: migration
  evicts repack stream from L2/L3; ggml already benefits from
  its own affinity defaults — parity requires ours.
- Gate: exactness; pin failure = warn+continue, never crash.
  Kill: <1.01 and no IQR gain on DO t4 ⇒ default off, keep flag.
- Est: 120 (60–240) · Owner J · Risk: affinity API surface in
  Rattle std unknown; container cpuset may forbid. · Jo: no.

### P5-10 Quota + topology detection, autotune thread count
- Wave B · P0 · Depends: P5-01 · Maps: s593 (minbytes class),
  new row. DEAD-ENDS #12 discipline applied to threads:
  measured per-machine, never widest-first.
- Files: engine startup probe (`--threads auto` default
  candidate), `docs/THREADPOOL-DESIGN.md` § autotune.
- Steps: detect cgroup v2 cpu.max quota, cpuset size, SMT
  siblings, available_parallelism; candidate N =
  min(physical cores in cpuset, ceil(quota)); then measured
  calibration: 3× pp32/dec16 micro-runs at N∈{1,2,candidate}
  at load time (weights already resident), pick best dec
  with pp tiebreak, cache choice keyed by fingerprint in
  banner (`threads=auto→2 quota=1.5 phys=2`). Calibration
  cost budget ≤2 s, skipped with `--threads N` explicit.
  VM must choose t2 (quota ~1.5), never t4 (0.74–0.79× trap).
- Hypothesis [VM]: auto picks t2, dec within 0.98–1.02 of
  explicit t2, load+calibration ≤ load+2 s; [DO c-4-intel]:
  picks t4 if P5-07 eff ≥0.5 else t2. Why: quota arithmetic
  alone predicts VM; measurement guards SMT/neighbour cases
  arithmetic misses.
- Gate: exactness at chosen N; banner records decision inputs.
  Kill: calibration picks wrong N on 2 of 3 venues ⇒ ship
  quota-arithmetic only, calibration behind flag.
- Est: 180 (90–360) · Owner J · Risk: calibration noise under
  contention picks t1 on a good box (mitigate: median of 3,
  hysteresis toward larger N within 3%). · Jo: default-on
  flip is Jo's (promotion-class).

### P5-11 min_bytes / spin autotune per kind class
- Wave B · P1 · Depends: P5-01 · Maps: s593, s595.
- Files: candidate flags already exist (`--spin`,
  `--min-bytes`); add per-kind thresholds table + stats.
- Steps: sweep min_bytes ∈ {0, 0.5M, 1.5M, 4M} × spin ∈
  {0, 100, 1000, 10000} at t2 [VM] and t4 [DO/Colab];
  wk/wv-class small matvecs (~50 µs t1) are the serial/parallel
  boundary; spin trades quota/battery burn vs wake latency
  (park wake ~µs–10s µs class vs spin-gen 0.144 µs [VM t2]).
  Phone arm: spin=0/low default (battery, thermal P5-40).
- Hypothesis [VM t2]: dec optimum min_bytes 0.5–1.5M, spin
  100–1000, spread across grid ≤4%; spin=10000 costs ≥2%
  under quota (burns the 1.5 CPU). [DO t4]: optimum shifts to
  smaller min_bytes (more workers, less quota pressure).
- Gate: exactness all grid points (thresholds change schedule,
  never arithmetic). Kill: flat ±1% everywhere ⇒ freeze
  defaults 1.5M/1000, close row with data.
- Est: 90 (45–180) · Owner J/Q · Risk: grid × rounds time on
  contended VM. · Jo: no.

### P5-12 Load-path threading parity
- Wave B · P2 · Depends P5-01 · Maps s594/s589/s653 · Files: candidate load code.
- Steps: load threads = compute threads by default (`--load-threads` override kept); disjoint rep ranges aligned to compute partition (P5-08); cold vs warm separated (DEAD-ENDS #20: cold flat ~7.2–7.3 s [VM t1]); load s reported in every scaling session.
- Hypothesis [VM t2 warm]: load time 0.55–0.75× t1; cold 0.95–1.05 (null). [DO t4 warm]: 0.35–0.55×.
- Gate: gen_sha, RSS ±2%. Kill: load regression >5% at auto N ⇒ decouple defaults. Est 60 (30–120) · Q · Risk page-cache confound, order-rotate · Jo no.

## 5. Tasks — C. Bench harness hardening + ggml parity protocol

### P5-20 A/A gate as a first-class arm in every session
- Wave A · P0 · Depends: none · Maps: s640–s649 (all inherit),
  bench-runpod verdict rule.
- Files: `bench-actions/run.py`, shared runner P5-24,
  `docs/BENCH-PROTOCOL.md` (new, single source).
- Steps: every session includes A/A (shipped vs itself; at
  t>1 also ggml vs itself until rat tN is shipped); compute
  paired-median + IQR per metric; session verdict field
  `quotable|indicative|void` written into summary JSON +
  README block automatically; void if identity fails,
  indicative if A/A median ∉[0.98,1.02] or IQR >3%.
  Retro-label: Actions dec 1.097 session had no A/A arm ⇒
  indicative by this rule (state it, don't relitigate).
- Hypothesis [VM t1]: quiet A/A IQR 0.5–2.0%, contended
  >3% — gate separates the two regimes we already see
  (fair6 vs contended waves). [GH Actions t1]: IQR 1–4%,
  runner-dependent.
- Gate: unit tests on synthetic round data (known IQR ⇒
  known verdict). Kill: none — this is the honesty floor.
- Est: 90 (45–180) · Owner J · Risk: rounds budget +25%
  session time. · Jo: no.

### P5-21 Load / contention gate (loadavg is necessary, not sufficient)
- Wave A · P0 · Depends: P5-20 · Maps: s640–s649, s190 alert.
- Files: shared runner, BENCH-PROTOCOL.md.
- Steps: pre-session gate: loadavg1m < 0.7×quota (VM) /
  <2.0 (Actions, existing H6 shape); in-session: per-round
  loadavg + steal + cgroup throttling counters
  (`cpu.stat nr_throttled/throttled_usec` — quota burn is
  measurable even when steal lies, Runpod lesson); abort/
  flag rounds where throttling >5% of round wall; wait-for-
  quiet mode with timeout + honest no-run report (s190/s227
  precedent: no-run is a result, never silently retry until
  pretty — cap waits, log attempts).
- Hypothesis [VM t1]: throttled_usec share predicts A/A IQR
  better than loadavg (contended sessions show throttling
  >10%); [GH Actions t1]: loadavg <2.0 in ≥90% dispatches.
- Gate: gate decisions logged per round in summary JSON.
  Kill: if throttling counter unreadable in container, fall
  back A/A-only and say so in protocol.
- Est: 90 (45–180) · Owner J · Risk: over-gating starves
  sessions on VM (quota 1.5 ⇒ self-throttling at t2 is
  expected; threshold per-N, not absolute). · Jo: no.

### P5-22 ggml parity protocol: depth-matched decode, pp sizes, quant
- Wave A · P0 · Depends: none · Maps: s640, s641, s642,
  s643, s648, s649.
- Files: `docs/BENCH-PROTOCOL.md` parity section, runner
  ggml arm construction, bench-actions README template.
- Steps: fix the known handicap: ggml tg at depth 0 vs engine
  ctx128–254. Depth-matched form: llama-bench `-p 128 -n 128
  -d 128` (depth flag; verify b13368 support in-task, else
  `-p 256 -n 128` with pp reported separately and tg depth
  256 disclosed) — engine pp128+gen128 decode ctx128–254 vs
  ggml tg128@depth128: matched mean depth. pp ladder:
  pp128 (headline), pp512, pp1024 (s640/s641) — chunk 64
  engine vs ggml ubatch default disclosed, plus ggml
  `-ub 64` sensitivity arm once. Decode ctx ladder: ctx128
  headline, ctx512 (s642), ctx2048 (s643, KV-f16 arm separate
  claim). Same GGUF file sha both sides, `-ngl 0`, `-t N`
  = rat threads, ggml version+backend .so recorded
  (zen4/haswell/amx class), mmap/mlock flags disclosed and
  held constant. Sampler: greedy both (temp 0); engine
  argmax-fused vs ggml sampling disclosed as architecture,
  not hidden.
- Hypothesis [VM t1]: depth-matching moves rat/ggml dec ratio
  up +0.01–0.04 vs fair6 shape (0.7734 class → 0.78–0.82 for
  kvauto-class; v20 portable-dec similar); pp512 ratio >
  pp128 ratio by +0.03–0.10 (matmat amortisation, VNNI
  prefill); ctx2048 dec ratio falls −0.03–0.10 vs ctx128
  (attention share, ggml attn maturity).
- Gate: protocol doc + one full ladder session labelled per
  §1 format. Kill: if b13368 lacks depth control, upgrade
  ggml pin (hash-verified, Jo-noted) or disclose handicap in
  every claim line — never silently keep depth-0.
- Est: 120 (60–240) · Owner J · Risk: ggml flag semantics
  differ by version; verify with `--help` capture in session.
  · Jo: ggml pin bump only if needed.

### P5-23 Interleaving + statistics upgrade
- Wave A · P1 · Depends P5-24 · Maps s647/s648 · Files: shared runner stats + tests.
- Steps: ≥9 rounds headline, rotation + ABBA reversal (drift cancel), warmup discarded/stated; paired-median, IQR, bootstrap 95% CI (10k, seeded); first/second-half delta >3% ⇒ indicative; gen512 drift arm per venue.
- Hypothesis [VM t1]: ABBA+9 cuts paired IQR 20–40% vs 7-round rotation; quiet drift <2%, contended >5%.
- Gate: stats tests, CI coverage on synthetic pairs. Kill: IQR unchanged ⇒ 9+ only for headline. Est 90 (45–180) · J/Q · Risk session vs quiet-window length · Jo no.

### P5-24 One shared bench runner (VM/Actions/Colab/DO/phone)
- Wave A · P0 · Depends: P5-20/21/22 specs · Maps: s188
  (DO harness), bench-actions/run.py, bench-runpod/rp_bench.py,
  notebooks bench cell.
- Files: `bench/runner.py` (stdlib only), venue adapters
  (taskset pinning, fingerprint, load gate), old runners
  become thin wrappers or archived with pointers.
- Steps: single arm-spec format (name, cmd, parser, threads,
  pin set), fingerprint capture (P5-25), A/A + gates +
  stats (P5-20/21/23), summary JSON schema v1 + markdown
  claim block in §1 format auto-generated (no hand-typed
  ratios — hand-typing is how labels get lost); hypotheses
  file required input, runner refuses headline mode without
  it (rule 12 mechanised); identity gate per round.
- Hypothesis: n/a speed; correctness hypothesis — runner
  reproduces bench-actions ratios from archived round data
  within rounding (replay test), and refuses 3 malformed
  sessions in tests (no hypotheses, A/A fail, sha mismatch).
- Gate: replay + unit tests in CI python job; one live
  session per existing venue shape (VM t1, Actions dispatch).
- Kill: if unification stalls >2× estimate, ship protocol
  doc + A/A patch to run.py only, defer unification.
- Est: 300 (150–600) · Owner J · Risk: scope creep into
  venue provisioning (explicitly out; adapters only).
  · Jo: no.

### P5-25 Runner CPU fingerprinting + stratification (Actions)
- Wave B · P0 · Depends: P5-24 fingerprint capture · Maps:
  new row; bench-actions README evidence.
- Files: `bench/fingerprint.py`, `bench-actions/STRATA.md`
  (ledger), workflow summary step.
- Steps: fingerprint = CPU model, family/model/stepping,
  ISA flags (avx2/avx512f/avx512_vnni/avx_vnni/vbmi/amx/neon),
  physical/logical cores, siblings, cache sizes, quota,
  kernel, ggml backend .so chosen. Stratum key =
  (CPU model class, ISA tier, ggml backend). Ledger appends
  every dispatch: stratum, ratios, A/A verdict. Claims cite
  stratum; cross-stratum pooling forbidden; trend lines only
  within stratum (EPYC 9V45 dec 0.6512 and Xeon 6975P-C dec
  1.097 are different strata, not a regression/improvement).
  Dispatch input to request stratum? GitHub offers no CPU
  choice on hosted runners — stratify after the fact, and
  budget dispatches expecting ~half to land off-stratum.
- Hypothesis [GH Actions t1]: within-stratum candidate/
  shipped paired ratios repeat ±3% across dispatches;
  candidate/ggml repeats ±5% within stratum vs ±40% pooled
  (observed swing). Why: denominator backend fixed within
  stratum.
- Gate: ledger seeded with the 3 known dispatches
  (52238223158, 52243628725, 52248069045) correctly stratified.
  Kill: if a stratum never repeats in 6 dispatches, Actions
  bench downgraded to identity+smoke only, ratios indicative.
- Est: 120 (60–240) · Owner J · Risk: runner fleet churn
  creates singleton strata. · Jo: no.


## 6. Tasks — D. Hardware matrix, cost model, CI cadence

### P5-27 Hardware matrix definition (ISA tiers, Lemonbuds-shaped)
- Wave D · P0 · Depends: P5-25 fingerprint · Maps: new row.
- Files: `docs/HARDWARE-MATRIX.md`.
- Steps: tiers defined by dispatch-relevant ISA, each with
  venue, threads quotable, status, last claim:
  T1 AVX512-VNNI+VBMI (EPYC 9V45 Actions stratum; Runpod
  9655-class — venue OUT, tier still defined);
  T2 AVX512-noVNNI / AVX-VNNI-256 (Xeon 6975P-C Actions
  stratum; DO c-4-intel expected class — verify on first
  provision, do not assume);
  T3 AVX2-only (no venue yet: candidate = older DO/Runpod
  flavor or ggml-backend-forced haswell arm on T1/T2 box,
  labelled `forced-backend`, not a hardware claim);
  T4 AMX (no venue; Lemonbuds top tier — only if a venue
  exposes amx_tile flags; do not buy hardware for it);
  T5 NEON SDOT arm64 (realme phone P5-39; Colab arm64 not
  offered free-tier reliably);
  T6 old-Xeon/no-VBMI (Lemonbuds bottom tier; no venue,
  explicitly unclaimed until one exists).
  Per tier: rat dispatch path (VNNI/portable/NEON), ggml
  backend, quotable thread counts, A/A history. Matrix cell
  empty = "unmeasured", never extrapolated from another tier
  (DEAD-ENDS #12: streaming regime flips by machine).
- Hypothesis: none (definition task); each filled cell
  carries its own session hypotheses.
- Gate: matrix seeded with all existing labelled results
  (VM, Actions×2 strata, Runpod×2 pods) without pooling.
- Est: 60 (30–120) · Owner J · Risk: tier envy — chasing
  T4/T6 venues burns budget; matrix records gaps, Jo funds
  filling them. · Jo: venue spend decisions only.


### P5-29 Actions lane (stratified)
- Wave D · P1 · Depends P5-25 · Maps bench.yml s454/s416 · Files: bench.yml inputs (threads/pp/candidate), STRATA ledger.
- Steps: t2/t4 dispatch options (fingerprint decides phys/SMT label, shape only at t4); A/A default on; summary emits §1 claim block + stratum; summary JSON artifact. Free public runners, ~10–20 min/dispatch.
- Hypothesis [GH Actions t2]: rat dec t2/t1 1.15–1.35 within stratum; t4/t2 0.95–1.15 (SMT/quota ceiling).
- Gate: one t2 dispatch ledgered with verdict. Kill: A/A fail ×3 ⇒ identity-only. Est 90 (45–180) · J · Jo no.

### P5-30 Runpod cpu5c probe (only if DO fails)
- Wave D · P2 · Depends P5-38 verdict · Maps bench-runpod (cpu3c OUT; cpu5c $0.035/vCPU unprobed) · Files: bench-runpod addendum.
- Steps: two-pod probe, cpu3c method (A/A IQR ≤3%, physical-core rule, stopAt+delete, balance-delta cost), hypotheses pre-registered.
- Hypothesis [runpod-cpu5c-8 t4]: A/A IQR 1–4% (reserved cores ≠ quiet, cpu3c lesson).
- Gate: both pods pass or venue OUT. Kill: pod1 IQR >6% ⇒ stop. Est 90 (45–180), spend ~$0.10–0.30 · J · **Jo spend flag, explicit go.**

### P5-32 CI bench cadence (nightly shape, weekly headline)
- Wave D · P1 · Depends: P5-24, P5-25, P5-37 (DO nightly
  needs Jo token) · Maps: s190, GITHUB-ACTIONS.md jobs.
- Files: `.github/workflows/bench.yml` schedule,
  `bench-nightly.yml` (DO, s188/s190 shape), STRATA/ledger.
- Steps: per-PR: correctness only (existing python+unproved
  gates; no perf gate on PRs — runner lottery would flake).
  Nightly: Actions stratified t1 candidate-vs-shipped +
  A/A (free, ~15 min); DO ephemeral t1/t2/t4 if s189 done
  (provision→bench→destroy, hard timeout, cost logged).
  Weekly: headline ladder (pp128/512, dec ctx128/2048,
  depth-matched) on best venue + matrix refresh. Colab:
  manual/Jo-triggered until P5-35 unblocks automation.
  Cadence priced: Actions free; DO nightly est. P5-34.
- Hypothesis: nightly within-stratum dec ratio σ ≤3%
  week-over-week absent code change; larger σ ⇒ cadence
  drops to weekly (noise farming helps no one).
- Gate: 7 consecutive nightly summaries in ledger with
  verdicts. Kill: nightly A/A fail rate >50% ⇒ weekly only.
- Est: 150 (75–300) · Owner J · Risk: schedule runs on
  stale main if merge cadence pauses — bench the shipped
  tag, label sha. · Jo: DO token (P5-37) for DO leg only.

### P5-33 Regression alert thresholds (paired, stratified)
- Wave D · P1 · Depends: P5-32 ledger ≥7 points/stratum ·
  Maps: s190.
- Files: `tools/bench_alert.py`, workflow issue/comment step.
- Steps: alert iff within-stratum candidate/shipped paired
  dec or pp drops >4% vs rolling 7-session median **and**
  A/A passed **and** bootstrap CI excludes 1.00 vs shipped;
  single-session >8% drop with A/A pass = immediate alert;
  ggml-ratio moves alone never alert (denominator lottery);
  alert payload = claim block + stratum + diff link, no
  auto-revert, no auto-issue spam (one open alert issue,
  updated). Thresholds reviewed after 30 sessions.
- Hypothesis: false-alert rate ≤1/month at 4% threshold
  given σ≤3% (P5-32); a real 5% kernel regression alerts
  within 2 nightlies.
- Gate: backtest on ledger + synthetic injected −6% series
  alerts, −2% does not. Kill: >2 false alerts/month ⇒
  threshold to 6% + 2-session confirmation.
- Est: 90 (45–180) · Owner J/Q · Risk: alert fatigue.
  · Jo: no.

### P5-34 Cost model + ledger per venue
- Wave D · P1 · Depends none · Maps s188–s190 · Files: `docs/BENCH-COSTS.md`, ledger columns.
- Steps: measured $/session + minutes: VM $0 marginal (quiet-window scarcity); Actions $0 public runners, 10–20 min; Colab $0 free ~2 vCPU; Runpod cpu3c measured ~$0.078/26 min (OUT), cpu5c list $0.035/vCPU-hr; DO c-4-intel per-second, actual droplet-minutes logged, $5/mo alert, nightly ≤20 min target. Paid sessions log invoice/balance delta + destroy confirmation; list math never asserted as measured.
- Hypothesis: DO nightly ladder ≤$0.15/session; >$0.50 ⇒ weekly cadence (P5-32).
- Gate: doc seeded with actuals; DO row after P5-38. Est 45 (20–90) · J · Jo: envelope approved, increases are Jo's.

## 7. Tasks — E. Venue unblocks (Colab, DigitalOcean, phone)

### P5-35 Colab execution unblock (first real [Colab tN] numbers)
- Wave E · P1 · Depends: Jo go-ahead (s196 blocked scope) ·
  Maps: s196, notebooks/README final audit.
- Files: `notebooks/llm-rattle-bench-colab.ipynb` (rule 11
  same-PR refresh: shipped v20-vnni params, candidate specs),
  `notebooks/README.md` results section.
- Steps: refresh params to shipped engine + ggml same-session
  arm (LLAMA_BENCH path already specified); execution routes
  in order: (1) Jo opens notebook, Run all, pastes summary
  (2 min Jo time, zero agent risk); (2) agent via allowed
  Colab MCP hosts only (rule 9) if 401 resolved — retry once
  with fresh auth, log outcome; never google.com-subdomain
  routes. Session must emit fingerprint + A/A (add arm via
  P5-24 runner cell) or numbers are indicative. t1 pinned +
  t2 arms (free tier ~2 vCPU: t2 may be SMT pair — label
  topology honestly).
- Hypothesis [Colab t1]: rat/ggml pp 0.45–0.65, dec
  0.65–0.85 (VM/Actions class, new machine — wide band);
  [Colab t2]: rat dec t2/t1 1.10–1.30 if 2 physical, 1.00–
  1.10 if SMT pair. Identity gen_sha `6f9867799d6f`.
- Gate: summary block in §1 format committed to notebooks
  README + matrix T-tier filled. Kill: two failed execution
  attempts ⇒ park with exact blocker named, Actions+DO carry
  the lane; notebook static checks stay in CI.
- Est: 90 (45–240) · Owner J + **Jo step: run-all or auth
  refresh (named, ~2 min)** · Risk: free-tier assignment
  variance (CPU lottery again — stratify Colab too).
  · Jo: **decision flag (s196 go-ahead).**


### P5-37 DigitalOcean setup pack completion (Jo step named)
- Wave E · P0 for Wave C · Depends: **Jo creates DO account
  + API token, stores as GH secret + $5/mo spend alert**
  (approved shape s188–s190; token never in chat/repo) ·
  Maps: s188, s189, s190.
- Files: `bench-do/` (provision script, cloud-init, destroy
  script, README runbook), `.github/workflows/bench-do.yml`
  (dispatch + nightly, token via secrets only).
- Steps: agent-side pack completed before Jo's step so Jo
  time is account+token only: droplet spec c-4-intel fra1
  default (verify current size slug/price at provision time
  via API read, log it), ephemeral lifecycle create→
  fingerprint→bench (P5-24 runner)→summary artifact→
  destroy, hard TTL watchdog (destroy even on bench failure;
  orphan check lists droplets by tag), sha256-verified
  compiler/model/ggml downloads as bench.yml, no inbound
  ports beyond SSH key or none (cloud-init runs bench,
  uploads summary to workflow artifact via API from runner
  side — decide in pack, least credential surface).
- Hypothesis: pack dry-run (mock API) passes lifecycle tests;
  first real provision→destroy ≤25 min wall.
- Gate: dry-run tests in CI; runbook lists Jo's exact 3
  actions (account, token→GH secret, spend alert) and
  nothing else. Kill: if DO API/region unavailable, fall
  back P5-30 decision to Jo with costs.
- Est: 240 (120–480) agent + ~10 min Jo · Owner J + Jo ·
  Risk: credential surface (mitigated: GH secret only,
  scoped token if DO supports, rotate note). · Jo:
  **account/token/spend-alert step — the blocker.**

### P5-38 DO baseline + venue qualification (A/A or OUT)
- Wave E/C · P0 · Depends: P5-37 Jo step done · Maps: s189.
- Files: `bench-do/README.md` hypotheses+checked, matrix,
  STRATA ledger (DO stratum), BENCH-COSTS actuals.
- Steps: two sessions different days (Runpod second-pod
  rule): fingerprint (expect Intel, verify ISA tier —
  AVX512/VNNI/AMX flags decide T1/T2/T4), A/A at t1/t2/t4,
  scaling ladder P5-07, depth-matched ggml parity P5-22,
  cost delta logged, destroy confirmed both times.
- Hypothesis [DO c-4-intel t1]: rat/ggml pp 0.50–0.70, dec
  0.70–0.90; [t4]: rat dec eff 0.45–0.65, pp512 eff
  0.65–0.85; A/A IQR ≤3% at t1/t2, ≤4% t4. Why: dedicated
  vCPU class should beat shared-host noise; cpu3c proved
  that assumption can fail — hence qualification gate.
- Gate: both sessions A/A pass + destroy clean + cost
  ≤$0.50/session ⇒ DO becomes headline venue (Wave C home).
  Kill: A/A IQR >3% twice or orphan/cost surprise ⇒ venue
  OUT like cpu3c, P5-30 decision back to Jo, no nightly.
- Est: 120 (60–240) + spend ~$0.10–0.50 · Owner J ·
  Risk: Intel tier differs from expectation (record, adapt
  matrix). · Jo: spend inside approved envelope.

### P5-39 Phone Termux build+bench pack (realme RMX3741)
- Wave E · P1 · Depends: Jo go-ahead (s209 blocked scope) +
  Jo runs pack on phone · Maps: s179, s209, s180 pinning.
- Files: `bench-phone/` (Termux install script, build script,
  runner adapter, README with exact Jo steps), matrix T5.
- Steps: pack is agent-prepared, Jo-executed: Termux pkg
  deps, hash-verified compiler/model fetch (or sideload
  paths if network blocked), build shipped engine aarch64
  (check Rattle compiler aarch64 host/target support first —
  if compiler is x86_64-only, cross-build on VM + push binary
  via adb/Termux storage; decide in pack with evidence),
  NEON dispatch path status stated (portable first; SDOT
  kernel is separate lane, exact-modeled only today),
  ggml arm: llama-bench aarch64 build in Termux same session
  or no ggml ratio quoted (engine-only absolutes labelled
  [phone tN] still valuable). Thermal protocol: cooldown
  between rounds, battery >50%, screen off, airplane-mode
  option, round timestamps to expose throttling drift.
- Hypothesis [phone t1]: pp 8–25 / dec 4–12 tok/s class
  (0.6B Q4_K_M on Dimensity big core — wide band, first
  numbers); gen_sha `6f9867799d6f` if portable path exact.
  [phone t4 big-cores]: dec t4/t1 1.8–3.0 before thermal,
  drift −10–30% over 9 rounds without cooldown.
- Gate: identity + fingerprint (SoC, core topology via
  /sys, NEON flags) + A/A IQR reported; thermal drift
  quantified. Kill: compiler cannot target aarch64 and
  cross-build blocked ⇒ pack documents blocker precisely,
  phone lane waits on upstream/toolchain, no fake numbers.
- Est: pack 180 (90–360) agent + ~15 min Jo on-device ·
  Owner J + Jo · Risk: toolchain aarch64 support unknown —
  first pack step is that check. · Jo: **decision flag
  (s209 go-ahead) + on-device run.**

### P5-40 Phone threading: big-core pinning, spin/battery policy
- Wave E · P2 · Depends: P5-39, P5-01, P5-09, P5-11 ·
  Maps: s180, s179.
- Files: bench-phone arms, engine pin/spin defaults per
  fingerprint class.
- Steps: topology map (big/little clusters), arms: t1 big,
  t2 big, t4 big, t8 all-cores (little cores may hurt —
  straggler tail, P5-03 duplicate-late-lot candidate venue),
  spin 0 vs 100 vs 1000 battery/thermal cost per 128 tokens;
  autotune (P5-10) must pick big-core count, not nproc.
- Hypothesis [phone t4-big]: dec eff 0.50–0.75 sustained
  (thermal), t8-all ≤ t4-big dec (little-core tail);
  spin=1000 costs ≥5% sustained dec vs spin=0 (thermal
  budget) — opposite sign to server, hence per-class policy.
- Gate: exactness all arms; sustained (round 7–9) ratios
  quoted, not burst round 1. Kill: t2-big within 3% of
  t4-big sustained ⇒ phone default t2, simpler + cooler.
- Est: 120 (60–240) + Jo device time · Owner J + Jo ·
  Risk: thermal variance swamps A/A; cooldown protocol
  from P5-39 is load-bearing. · Jo: device time only.

## 8. Sequencing summary + Jo decisions

Do first (no Jo step, no spend): P5-20/21/22/24 (harness
honesty) in parallel with P5-01/02 (pool port). Then P5-06
t2 curve + P5-10 autotune + P5-25 stratification — together
these make every subsequent claim quotable under §1.
Wave C (t4/t8, barrier-free verdict, NUMA) is venue-gated:
fastest unlock is Jo's DO account/token step (P5-37→38);
Colab (P5-35) unlocks t2-class second machine + proved
backup; phone (P5-39) unlocks the only NEON tier.
Board: s590/591→P5-01/06, s592→02, s593→10/11, s594→12, s595→11, s596/597→01/04, s598/599→05, s640–649→20–23 (s644=P5-06, s648 superseded by depth-matched ladder, s649 re-based to v20), s179→39/40, s209→39, s196→35, s188→24/37, s189→38, s190→32/33. New rows: P5-03/08/25/27.
Jo decisions/spend flags, complete list: (1) DO account +
token→GH secret + $5 alert (P5-37); (2) s196 Colab go-ahead
+ run-all/auth (P5-35); (3) s209 phone go-ahead + on-device
run (P5-39); (4) Runpod cpu5c probe spend, only if DO fails
(P5-30); (5) default-threads/auto flip + any promotion
(P5-01/10); (6) ggml pin bump if depth flag missing (P5-22).
Everything else is agent-executable inside existing gates.
North-star honesty line: today we may say rat/ggml dec
0.6512–1.097 depending on Actions stratum [GH Actions t1,
indicative, no A/A] and pp 0.6686–0.8584 — i.e. decode is
near parity on some silicon, prefill is not; "faster than
ggml" requires §1.6 evidence, which P5-22+P5-38 are built
to produce or refute.
