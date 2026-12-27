# perf-prefill5 — s408 Q6 unpack-once pair, s409 quant_repack fusion, s410 phase profile (2026-12-28)

Foreign-C micro spikes + engine timing, [VM t1] taskset, paired
same-round ratios are the claim (siblings contended, absolutes
unquotable). Nothing integrated; shipped engine-v19-kvauto untouched.

## Hypotheses (written before runs, rule 12)

- H1 (s408): Q6 6-bit unpack-once shared across a pair of token
  blocks (2x64, T=128, 1024x3072) vs unpack-per-block: paired
  >=1.15 [VM t1] gate, bit-identical int32 out. Why: unpack is
  per-element shift/mask work repeated per use in current n8 path.
  Risk: dot dominates, unpack share may be <13% capping gain <1.15.
- H2 (s409): fused quantize+repack (single pass, write ActsT
  layout directly, no tmp Q8 roundtrip) vs engine-form
  quantize-to-tmp+scatter: bit-identical acts (qs/d/bsums),
  micro paired >=1.3 [VM t1]. Prefill translation: quant_repack
  was 3.51% of prefill (profile2, v11), so gate paired prefill
  >=1.02 needs micro >=1.75x or a larger current share; expect
  micro win but prefill gate likely FAIL on arithmetic alone.
- H3 (s410): shipped kvauto vs v17 pp128/gen128 paired [VM t1]:
  prefill ratio 0.98-1.05, decode 1.00-1.06 (quiet s332 dec
  1.040), gen_sha both 6f9867799d6f, quant share of step <5%.
  Bucket shares: measured prefill/decode/quant split; matmat
  share modelled from profile2 (79.89% pp / 85.93% dec, v11),
  labelled modelled, not measured on v19.

## Hypotheses checked

Loadavg ~5 (siblings), absolutes unquotable, paired medians only.

| # | Predicted | Measured [VM t1 contended] | Verdict |
|---|---|---|---|
| H1 s408 | unpack-once pair >=1.15, exact | exact=1 all runs; medians run3 1.140 [0.918..1.412], run4 0.885 [0.744..1.664] | **failed/inconclusive** — gate not met; unpack share too small vs dot in this form, contention swamps. Do not integrate on this evidence; quiet rerun owed if pursued |
| H2 s409 | fused micro >=1.3, exact; prefill gate >=1.02 needs micro >=1.75 | exact=1; micro medians 1.373 / 1.514 | micro held, **prefill gate failed on arithmetic**: 3.51% share x 1.37-1.51 micro = prefill x1.010-1.012 modelled, <1.02. Worth fusing only bundled with resid/transpose movement |
| H3 s410 | pp 0.98-1.05, dec 1.00-1.06, sha pin, quant <5% | sha 6f9867799d6f both, all rounds; quant share v17 ~1.97% / kvauto ~2.72% median; pp_share ~37/36%, dec ~63/64%; paired pp 1.156 dec 1.103 run2 (1.248/1.204 run1) | sha+quant held; ratios **failed as measurement** — contention-flattered, absolutes 11-24 tok/s vs 64/28 quiet-era. Quiet s332 (pp 1.014 dec 1.040) stands; this profile's claim is bucket split only |

Bucket shares (measured split, modelled matmat): prefill ~36-37%
of pp128+gen128 wall, decode ~63-64%, quant ~2-3% of step;
matmat modelled 79.89% of prefill / 85.93% of decode (profile2
v11). Next lever remains matmat, not quant/unpack micro-fusion.
