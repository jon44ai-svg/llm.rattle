# profile-residue — s671 partition on shipped engine-v20-vnni

Worker 2/6 W-next. Base main `375f6d1`, shipped
`engine-v20-vnni` (foreign-C VNNI TU UNPROVED, Jon-approved;
rollback engine-v19-kvauto-decode2). Model Qwen3-0.6B
Q4_K_M `~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`, compiler
`~/workspace/tools/openrattle-ci-01736db1/one/rattle`.
Workload pp128 (`engine-v20-vnni/ids_pp128.txt`) + gen128,
`--vnni auto`, taskset t1 [VM t1]. No shipped-engine change:
instrumented copy derived by anchor-asserted transform in
this dir (main-segment timers) + TU copies with internal
timers (prefill bsum-prep vs lane body; decode ab/bsum prep
vs matvec body). Sub-shares by subtraction: matmat segment
minus TU = ActsT transpose+alloc; matvec segment minus TU
= alloc/copy glue. gen_sha gate `6f9867799d6f` every run.

Load gate (pre-registered): loadavg1m >= 2 at start
(measured 2.30-4.08, parallel W-next workers) =>
absolutes steal-affected/unquotable; only within-run
partition shares (median of rounds, ranges) and paired
ratios are claims. If shares do not reconcile (bucket sum
outside 90-110% of phase, or A/A control ratio outside
0.90-1.10 under this load), report honest no-run for the
affected axis instead of a partition.

## Hypotheses

Before any run (CLAUDE rule 12). Metric = share of phase
wall [VM t1], pp128/gen128, median of >=4 rounds.

- H1 prefill residue: non-TU share 35-55% of prefill.
  Why: lane-01 Amdahl: matmat 79.9% pre-VNNI (profile2),
  paired pp 2.2151x [GH Actions t1] => post TU ~55%,
  residue ~45% (sensitivity 36-58%).
- H2 prefill act-layout round-trip (ActsT->qs/ad transpose
  + fresh alloc/zero in matmat_any, by subtraction)
  5-15% of prefill; quantize_repack (4 sites) 3-8%
  (was 3.51% pre-VNNI, share roughly doubles as total
  halves); transpose_rt+resid_add_rt 6-14% (was
  2.01+5.14=7.15% pre-VNNI).
  Kill gate: act-layout+quantize combined <3% => stop
  prefill-diet branch (P1-03/P1-04), residue is elsewhere.
- H3 prefill attention 5-12% at pp128 (was 4.24%
  pre-VNNI); norm/RoPE/KV/SiLU/embed/logits-last rest
  5-12% combined. TU-internal scalar bsum recompute
  1-5% of prefill (inside TU time).
  Kill gate: attention <3% at pp128 => no attn row from
  pp128 evidence (pp512/1024 separate, s648 design).
- H4 decode glue: alloc/copy in matvec_q_rep (394
  alloc/free + zero+copy per token, by subtraction)
  plus TU ab/bsum prep (4.60MB ab writes/token) combined
  3-9% of decode step; argmax/sample pass 0.5-2%.
  Why: lane-02 gap c_step 0.82 observed vs 0.734
  modelled = ~0.086 step unattributed; glue+prep+argmax
  predicted 0.03-0.09.
  Kill gate: glue+prep <3% => stop decode-glue branch
  (P2-02/P2-06 as speed rows; scratch hygiene only),
  gap is kernel/cache-state, multi-acc/dispatch first.
- H5 decode matvec TU body 65-80% of step, head
  (logits matvec segment) 22-32% (26.1% of elems);
  non-matvec total 15-25% (was 14.07% pre-VNNI at
  longer step); attention 8-16% at ctx128-254 avg
  (was 10.39% pre-VNNI, share grows as matvec shrinks).
- H6 identity/overhead: gen_sha `6f9867799d6f` in
  instrumented and control runs; bucket sums 95-105%
  of phase wall; instrumented/control paired pp+dec
  ratio 0.95-1.05 median under load (timer count is
  ~28 layers x ~20 segments + TU calls, ns-scale each
  vs ms segments). Failure => shares suspect, say so.

Decision rule: branch continues only if its kill-gate
share >=3% (prefill diet / decode glue separately);
share >=8% = first lever, 3-8% = bundle/second.

## Method

`transform.py` derives `engine_profile.rt` from
`../engine-v20-vnni/engine.rt` (anchor-asserted, timers
only, no arithmetic/order/layout change) and
`vnni_prefill_prof.c` / `vnni_decode_prof.c` from the TU
sources (clock_gettime accumulators printed at exit via
destructor; prep/body split). `build.py` builds
instrumented + control binaries into /tmp/profile-residue
(compiler path above; library objects cached there).
`run_profile.py` interleaves prof/control rounds
(serialized, one heavy run at a time), parses buckets,
writes `results.json` + `summary.txt` (shares median+
range; absolutes labelled steal-affected when load>=2).
