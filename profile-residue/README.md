# profile-residue — s673 partition (claimed as s671, renumbered: prune assigned s671 to verify c(k)) on shipped engine-v20-vnni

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

## Results [VM t1, loadavg1m 2.3-4.5 steal-affected]

Absolutes unquotable (prof pp med 33.1 / dec 8.4 tok/s
auto; paired prof/ctl pp 1.06 range 0.68-2.76, dec 1.15
range 0.75-2.15 — steal + dispatch flips, overhead
inconclusive). Shares below are the claim: bucket sums
99.8-100.0% of phase, gen_sha `6f9867799d6f` all 14 runs
(5 auto prof + 5 auto ctl + 4 all prof), ids identical.
Deviation from method: `--vnni auto` load-time dispatch
picked portable decode in 7/10 auto runs under load
(coin noise, P2-03 evidence), so 4 extra `--vnni all`
prof rounds force the TU decode route H4/H5 address;
prefill TU route is on in both modes. Raw:
`results.json` (auto), `results_all.json`,
`summary.txt`, `summary_all.txt`.

Prefill pp128 partition, median % (range), n=9 prof:

| bucket | % |
|---|---:|
| TU matmat body+bsum (bsum 0.46) | 70.46 (69.86-71.09) |
| act transpose+alloc (mm segment - TU) | 3.65 (3.09-6.36) |
| attention | 7.80 (5.17-10.04) |
| quantize_repack | 6.75 (5.18-8.36) |
| qk_norm_rope_kv | 3.27 (2.40-5.58) |
| silu | 2.92 (1.77-4.06) |
| transpose_rt | 1.90 (1.42-4.48) |
| norm / final / resid / embed+zero | 0.85 / 0.86 / 0.29 / 0.04 |
| **non-TU residue** | **29.54 (28.91-30.14)** |
| act-transpose+quantize combined | 11.45 (8.26-12.25) |

Decode gen128 ctx128-254, VNNI route, median % n=5
(4 all + 1 auto-vnni); portable route n=4 in brackets:

| bucket | % |
|---|---:|
| TU matvec body | 86.17 (85.50-87.15) |
| TU prep ab+bsum | 1.79 (1.44-2.23) |
| alloc/copy glue (mv+head - TU) | 0.51 (0.42-0.54) |
| **glue+prep** | **2.21 (1.96-2.74)** |
| mv layer segment / mv head segment | 66.29 / 22.74 [port 60.06 / 26.60] |
| attention | 7.64 (7.05-8.63) [port 9.08] |
| qk / resid+silu / quant wo+down / norm_quant | 1.17 / 0.87 / 0.88 / 0.62 |
| sample argmax / embed | 0.07 / 0.00 |
| non-matvec total | 11.09 (10.89-12.41) |

## Hypotheses checked

- H1 FAILED low: residue 29.5% vs 35-55% predicted;
  TU is 70.5% of prefill, not ~55%. Amdahl model
  over-credited residue (paired pp speedup came more
  from matmat than the 79.9% share model implied).
  Consequence: halving residue caps pp at ~1.17x;
  TU kernel form (B-tile/multi-acc/broadcast) is at
  least co-first lever with the diet.
- H2 MIXED: act-transpose 3.65% (pred 5-15, failed
  low), quantize 6.75% (pred 3-8, held),
  transpose+resid 2.19% (pred 6-14, failed low;
  resid_add_rt already SIMD-cheap 0.29%).
  Combined act+quant 11.45% >> 3% kill gate:
  **prefill diet CONTINUES**, re-ranked quantize-first
  (quantize-once token-major deletes quant scatter +
  act transpose together; ceiling ~1.13x if both
  zeroed, realistic paired target 1.04-1.08x).
  Position-major epilogue (transpose 1.9%) drops to
  bundle-only. bsums ABI standalone KILLED (bsum
  0.46% inside TU; fold into diet ABI only).
- H3 HELD attn / FAILED bsum: attention 7.80%
  (pred 5-12) at pp128 — attn row justified even at
  pp128, share at pp512/1024 still owed (s648);
  norm/RoPE/KV/SiLU/embed/final ~7.8% combined held;
  TU bsum 0.46% (pred 1-5, failed low).
- H4 FAILED low, kill gate hit: glue+prep 2.21%
  (pred 3-9), glue alone 0.51%, sample 0.07%
  (pred 0.5-2). **Decode-glue branch STOPPED as a
  standalone speed row** (<3%): scratch reuse/ab diet
  bundle-only (ceiling ~1.02x), fused argmax killed
  as speed row. The c_step gap (0.82 vs 0.734 model)
  is therefore mostly inside TU body in-engine
  (cache state over 197 tensors / single-acc chains /
  ab re-read) or the s329 shard share model — kernel
  form + dispatch, not glue.
- H5 FAILED high: TU body 86.17% (pred 65-80), head
  segment 22.74% held low-end, non-matvec 11.09%
  (pred 15-25), attention 7.64% (pred 8-16, near).
  Decode is TU-body-bound; multi-acc (P2-05),
  256-bit form (P2-07), per-shape dispatch (P2-03)
  are the decode levers.
- H6 identity HELD (gen_sha `6f9867799d6f` 14/14,
  bucket sums 99.8-100.0%); overhead INCONCLUSIVE
  (steal range + dispatch flips confound prof/ctl;
  share stability across modes, TU 69.9-71.1% in all
  9 prefill runs, bounds timer distortion as small
  relative to share ranges).
- Dispatch finding (unhypothesised): auto coin chose
  portable decode 7/10 under load on a machine where
  TU decode is the shipped expectation — load-time
  dispatch robustness (P2-03 hysteresis/reps) is a
  real decode lever under contention, priced here
  only as flip rate, not tok/s.

Kill/continue: prefill diet CONTINUE (quant-first,
>=3% gate passed 11.45%); TU kernel CONTINUE co-first
(70.5% pp / 86.2% dec); attention CONTINUE (7.8/7.6%);
decode glue STOP standalone; bsums-ABI STOP standalone;
fused argmax STOP; transpose-epilogue bundle-only.
Quiet rerun still owed for absolutes + s648 fair suite
(design in FAIR-SUITE-s648.md, not run under load).
