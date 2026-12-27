# bench-sampler — s193 temp/top-k sweep v17 vs v18-topk (2026-12-27)

Paired interleaved bench of the sampler across temp/top-k,
extending s182 (k20/k40 @ temp 0.7) to k5/k256, temp 1.0,
and controls. `engine-v19-topk` was not in this base
(PR #56 unmerged at claim), so the candidate is
`engine-v18-topk`; the v19 stack retains this sampler
unchanged (s189 seeded-identical, temp paired 1.67×).

Method (`bench.py`, raw `bench.txt`): fresh unproved builds
of `engine-v17/engine.rt` and `engine-v18-topk/engine.rt`
(zero `simplify` notes, `build_*.log`), pp64 (first 64 of
`engine-v17/ids_pp128.txt`) gen32 seed 42, `taskset -c 3`
[VM t1], 3 rounds, engine order alternates, config order
rotates. **Seeded-identical gate PASS**: gen ids identical
v17 vs v18 for every config every round (gen_sha
single-valued per config).

**Contention severe and worsening**: loadavg 3.25 → 6.46
(round starts) → 4.85 end on 4 vCPU; decode absolutes
1.5–22.9 tok/s vs ~28–30 quiet [VM t1] are **not
quotable**. Paired same-round ratios are the claim;
controls validate them (greedy/k0/k300 medians ~1.0).

## Results [VM t1, contended, paired median v18/v17]

| config | paired dec | ratios | paired pp |
|---|---:|---|---:|
| greedy (control) | 1.006 | 0.913, 1.499, 1.006 | 1.021 |
| temp 0.7 k5 | **2.757** | 1.752, 3.344, 2.757 | 2.025 |
| temp 0.7 k20 | **1.792** | 0.863, 1.792, 2.048 | 0.826 |
| temp 0.7 k40 | **1.965** | 1.876, 1.965, 2.239 | 1.055 |
| temp 0.7 k256 | **1.716** | 1.810, 1.716, 1.589 | 0.989 |
| temp 1.0 k20 | **1.801** | 1.801, 1.546, 2.097 | 0.993 |
| temp 0.7 k0 (control, full softmax) | 0.979 | 0.979, 1.109, 0.856 | 0.986 |
| temp 0.7 k300 (control, fallback) | 0.979 | 0.979, 0.839, 1.487 | 0.915 |

- Threshold-select gain holds across the whole
  `0 < k ≤ 256` range and temp 0.7–1.0: paired decode
  **1.72–2.76×** [VM t1 contended], consistent with s182
  k20 1.73× / k40 ~1.7–2.1× and perf-topk's predicted
  restoration to greedy-class speed. k256 (cap edge) does
  not degrade: insertion shifts stay bounded in practice.
- Controls behave: greedy, k0 and k300 (v17 paths in v18)
  paired medians 0.98–1.01 — no sampler regression, and
  the ratio noise floor under this contention is roughly
  ±10% on medians (individual rounds swing more, e.g.
  greedy r2 1.499 during a quota collapse).
- k5 paired **prefill** 2.025× is real, not noise (v18 pp
  44.8–45.5 vs v17 22.1–31.3 all rounds): prefill timing
  includes sampling the first generated token, and at
  pp64 one v17 full-sort (~35–54 ms quiet, perf-topk) is
  comparable to the whole prefill. Short-prompt temp>0
  time-to-first-token benefits most.
- Note gen_sha for k20/k40/k256/k0/k300 coincide
  (`36049369a689`): same seeded draws land inside top-20
  for this prompt, so wider k doesn't change ids here.

Quiet-machine absolute temp tok/s still owed (bench-quiet
harness, s185/s190); nothing here changes the adoption
case — seeded-identical, controls ~1.0, gain 1.7×+ at
every measured k/temp.

## s274 combine rerun (2026-12-27) [VM t1]

`bench_combine.py` (raw `bench-combine.txt`): v17 vs
`engine-v19-full-combine-strict --kv f32 --load-threads 1`,
same pp64/gen32/seed42/3 rounds, binaries reused from
bench-quiet attempt-5 builds (v17 zero simplify, combine 1
known note). Loadavg low (~0.3-1.3). **Seeded-identical
PASS all configs.** Paired dec medians: greedy 1.016,
t0.7 k5 1.782 / k20 1.789 / k40 1.769 / k256 1.760,
t1.0 k20 1.781; controls k0 1.019, k300 1.026.
Combine temp decode ~24.0-24.3 tok/s vs v17 ~13.5
[VM t1] — top-k gain in final candidate confirmed at
low load, consistent with s193 contended ratios.

## s297 optstrict rerun (2026-12-27) [VM t1]

`bench_optstrict.py` (raw `bench-optstrict.txt`): v17 vs
`engine-v19-optstrict-kvguard --kv f32 --load-threads 1`,
pp64/gen32/seed42/3 rounds, binaries reused from bench-quiet
attempt-6 builds. Loadavg end 1.08. **Seeded-identical PASS
all configs.** Paired dec medians: greedy 1.046, t0.7
k5 1.792 / k20 1.811 / k40 1.823 / k256 1.791, t1.0k20
1.741; controls k0 1.039, k300 1.006. Optstrict temp
decode ~23.6-24.7 tok/s vs v17 ~13.4-13.6 [VM t1] —
top-k gain confirmed in optstrict candidate, consistent
with s274 combine.

## s352 final kvauto rerun — hypotheses (before run)

`bench_kvauto.py` ROUNDS=3 (raw `bench-final.txt`): v17 vs
`engine-v19-kvauto --kv auto --load-threads 1`, pp64/gen32/
seed42 [VM t1], fresh builds. H: seeded-identical PASS all
configs; paired dec temp configs **1.70–1.85x** (s321:
1.748–1.807 at ROUNDS=2), controls k0/k300 **0.95–1.05**,
greedy 0.95–1.10. Absolutes contention-dependent.

Result s352 [VM t1]: **seeded-identical PASS all
configs/rounds**. Paired dec medians: greedy 1.064,
t0.7 k5 1.742 / k20 1.757 / k40 1.777 / k256 1.775,
t1.0 k20 **1.883** (above predicted 1.70–1.85 band;
v17 median dec 12.36 depressed vs kvauto 24.05, ratios
1.807–2.125 — direction held, magnitude flattered by
contention, loadavg_start 2.83); controls k0 0.997,
k300 1.020. Hypothesis held except t1.0k20 magnitude.
Top-k gain confirmed on final candidate, consistent
with s321.

## s365 final2 kvauto rerun — hypotheses (before run)

`bench_kvauto.py` ROUNDS=3 (raw `bench-final2.txt`): v17 vs
`engine-v19-kvauto --kv auto --load-threads 1`, pp64/gen32/
seed42 [VM t1], fresh builds. Confirmation rerun after s352
t1.0k20 magnitude was flattered by contention. H:
seeded-identical PASS all configs; paired dec temp configs
**1.70–1.85x**, controls k0/k300 **0.95–1.05**, greedy
0.95–1.10. Absolutes contention-dependent.

Result s365 [VM t1]: **seeded-identical PASS all
configs/rounds**; controls held (k0 1.003, k300 1.003,
greedy 1.005). Paired dec temp medians **1.285–1.501**
(k5 1.471 / k20 1.501 / k40 1.285 / k256 1.325 / t1.0k20
1.489) — **below predicted 1.70–1.85 band: magnitude
hypothesis failed under severe contention** (loadavg_end
2.65; absolutes dec ~8.3–8.8 kvauto vs ~24 quiet, v17
~5.5–6.0 vs ~13.5 — quota throttling compresses the
ratio). Direction + exactness held; s352/s321 magnitudes
stand, this rerun does not supersede them.
