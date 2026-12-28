# bench-threading-w2 — s590 t2 decode / s591 t2 prefill / s595 pool wake / s596 range-split logits t2

Wave2 worker D, 2026-12-28. Reuses archived candidate
`archive/engine-v19-kvauto-threaded` (s447, exact, NOT shipped;
shipped `engine-v19-kvauto-decode2` untouched, no promotion).
Prior confirms s489 (decode) / s490 (prefill) were INCONCLUSIVE:
wave contention saturated the VM ~1.5-CPU shared quota (4 vCPU
visible). This rerun is one serial experiment serving all four
rows, paired per-round ratios only; absolutes quota-affected.
[VM t2] is quota-affected, not unquota'd scaling truth.

Arms, pp128/gen128, Qwen3-0.6B Q4_K_M, `--prefill orig-drop
--chunk 64 --load-threads 1`, nested pins t1=`taskset -c 3`,
t2=`-c 2-3`, 5 rounds, arm order rotated per round:
- A: `--threads 1` (serial control)
- B: `--threads 2` defaults (spin1000, min-bytes 1500000)
- C: `--threads 2 --min-bytes 10000000` — only kind-9 fused
  argmax (range-split logits, work_bytes=repq6_bytes >>10MB)
  stays parallel; gate/up/down (1.87MB) go serial. Isolates
  s596: C/A decode delta = range-split logits + 1 wake/step.

Load gate: runner waits <=240s for zero sibling engine/llama
procs AND load1<=2.0; between rounds pauses <=120s if a sibling
appears. If gate fails, runs anyway and quiet claims are
inconclusive (paired ratios still reported, labelled).

## Hypotheses

Written before any run/build in this dir (Jon rule 12).
- H1 identity [VM t1/t2] (all rows): gen_sha `6f9867799d6f`
  exact every arm/round, 128 gen ids, rc=0. Why: s446/s447/
  s489/s490 H1 held; every kind is a pure row/range partition,
  per-row accumulation unchanged, argmax reduce smallest-index.
- H2 s590 decode [VM paired t2/t1]: B/A paired median
  1.05-1.40, >=4/5 rounds >1.0 = direction confirmed under
  quota; median >=1.15 = quiet-grade confirm (s446 1.2902,
  s447 bench 0.988 contended / sweep 1.244). Why: gate/up/down
  + logits parallelize, wk/wv/wq/wo serial at min1.5M, quota
  caps below 2x. Median <=1.0 or mixed = inconclusive under
  quota, NOT a refutation; unquota'd rerun owed.
- H3 s591 prefill [VM paired t2/t1]: B/A paired median
  1.10-1.40, >=4/5 rounds >1.05. Why: s446 1.2965, s447
  1.243/1.354, every prefill matmat clears min_bytes
  (work=weight x t_count); serial transpose/attn caps it.
  Median <1.10 = s446/s447 windows were lucky or quota ate it.
- H4 s595 pool wake [VM t2]: B decode dispatch_us_per_call
  median 1-25, wait median 20-200; B prefill dispatch median
  1-25. Why: s447 decode dispatch median ~12.6 (3.1-22),
  wait 137-159 contended; spin1000 expires between decode
  dispatches so most pay parked-check+unpark; s138 empty
  spin-gen 0.144us does not survive quota. Dispatch median
  >25 or wait >200 = quota starvation dominates, wake cost
  itself inconclusive. C decode par_calls/step == 1 (argmax
  only) checks the s596 isolation mechanically.
- H5 s596 logits [VM paired]: C/A decode paired median
  1.00-1.20, >=3/5 rounds >=1.0. Why: logits argmax is the
  largest single decode matvec (~22% of step, s138 profile);
  halving it at quota-capped ~1.3x section scaling gives
  ~+5-8% step, minus 1 wake/step. C/A > B/A would indict
  B's extra 84 dispatches/step; C/A <1.0 = wake/quota eats
  the split. Also C pp ~= A pp (prefill all serial at
  min10M except none): C/A pp median 0.90-1.10 sanity.
- H6 absolutes [VM t1/t2]: quotable only if median
  load_before_1m <=2.0 and no sibling pauses; then A tg
  25-35, B tg 30-45, A pp 50-75, B pp 65-95 tok/s
  (s446 quiet 31.84/39.49 tg, 65.12/84.65 pp). Else
  absolutes labelled quota-affected, paired only.
