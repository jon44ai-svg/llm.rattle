# s867 smallt exact vs pad: paired e2e pp n=1..128, default-gate evidence

Bench/doc only, $0, no default flip (Jo's call). s856 shipped
`--smallt exact` (default pad) on contended matmat evidence
n=1..32 + e2e spots n=1,3,40. This row: quiet-ish paired e2e
prefill sweep every n=1..128, shipped engine-v20-residue,
Qwen3-0.6B Q4_K_M, auto chunk (=128, single chunk for n<=128),
gen=1, [VM EPYC-9D25 t1] taskset, flock quiet-bench lock,
ABBA 2 pairs/n (start arm alternates with n parity).
Metric: prefill ms = n/prefill_tok_s (finer than prefill_s
3dp); ratio = pad_ms/exact_ms per pair, median of 2.
Exactness: gen ids + checksum identical pad vs exact, every run.

## Hypotheses (written before any run, rule 12)

- H1: n=1..16 ratio large despite e2e dilution (attn/norm/
  embed/head not padded): n=1 >=3x (s856 spot 9.4x contended),
  n=8 >=2x, n=16 >=1.4x. Matmat pad lanes cost ~full price.
- H2: n=17..31 ratio 1.05-1.6, weakest n=29..31 (rung
  decomposition 16+8+4+1 etc, matmat 1.08-1.15x s856);
  e2e min over n<32 >=1.02 (default-flip gate).
- H3: n=32,64,96,128 ratio 1.00+-0.03: identical t_count,
  pure A/A noise calibration.
- H4: n=33..127 non-multiple-of-32 ratio 1.00+-0.03 NO-OP:
  exact gate is chunk-tail n<32 only (engine.rt s856), auto
  chunk 128 => one chunk, t_count=ceil(n/32)*32 both arms.
  Pad waste (e.g. 33->64 lanes) survives a default flip;
  fixing it needs an exact-for-all-n extension row.
- H5: exactness bitwise at output level: gen ids + checksum
  equal all n, all runs (same lane kernels, zero pad acts).

Default-flip recommendation gate (pre-registered): recommend
iff min median ratio n<32 >=1.02, n>=32 medians within
0.97..1.03 (no regression where exact is no-op), H5 holds.

Design amendment (before main runs; hypotheses unchanged):
e2e-every-n = 256+ runs x ~8s load/repack each under host
contention (loadavg ~2-3.5, prefill steal spikes 44->193ms
same n=3). Instead: (A) TU-level paired sweep EVERY n=1..128
one layer matmat set via shipped vnni_prefill_matmat_bs
(bench.c, ABBA 5 pairs x 6 reps, bitwise cols 0..n): arms
pad T=ceil(n/32)*32 vs flag T=(n<32?n:pad); for n>=33 also
price hypothetical exact-all T=n vs pad (H4 extension size).
(B) e2e anchors ABBA 2 pairs gen=4 at n=1,2,3,4,8,16,24,
29,30,31,32,33,48,63,64,65,96,100,127,128 (bench.py).

## Hypotheses checked ([VM EPYC-9D25 t1], loadavg ~2.1-2.8 contended, not quiet; results-tu.txt, results-e2e*.txt)

TU sweep every n=1..128 exact bitwise cols 0..n all n.
E2E anchors gen ids identical pad vs exact every run.

- H1 held: TU flag ratio n=1 15.7x, n=8 5.42x, n=16 1.73x;
  e2e n=1 9.42x, n=8 3.79x, n=16 1.82x.
- H2 held: TU n=17..31 median 1.36x, weakest n=31 1.107x;
  e2e rerun (3 pairs) n=29 1.171, n=30 1.048, n=31 1.060.
  Min median n<32 >=1.02 gate PASS both levels.
- H3 held within noise: TU n=32 0.996, 64 1.008, 96 1.020,
  128 0.990; e2e rerun n=32 1.014 (first sweep steal spike
  pair 0.498, discarded by rerun, kept in results-e2e.txt).
- H4 held: flag is no-op n>=33 (TU A/A median 1.004,
  p10-p90 0.95-1.075; e2e anchors 0.95-1.03). BUT exact-all
  T=n priced: TU median 1.309x n=33..63 (max 2.28 at 33),
  1.181x n=65..95, 1.146x n=97..127, weakest near block
  tops (127: 0.987). Pad waste above 32 is the bigger prize.
- H5 held: TU bitwise all 128 n; e2e gen4 ids equal all runs.

Verdict: default-flip gate PASS for shipped flag (recommend
Jo flip `--smallt exact` default: huge n<32 win, no-op
elsewhere, exact). Bigger follow-up filed s868: exact-all
t_count=n for any chunk n (needs vnni_pre_ok all weights +
portable-fallback guard), gate TU medians above, e2e paired
n=33/48/65/100. No default flipped here (bench/doc only).
Absolutes contended/unquotable; ratios paired only.
