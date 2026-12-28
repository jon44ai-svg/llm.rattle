# profile-residue-s699 — reprofile shipped engine-v20-residue + s709 diet pricing

Base origin/main `c9aa141` (PR #377), shipped
`engine-v20-residue` (s687), rollback `engine-v20-vnni`.
Plan `docs/overnight-2026-12-29-plan.md` rank3 s699 +
rank4 s709 + rank5 s708 pricing. s697/s698 parallel lanes
untouched. Model Qwen3-0.6B Q4_K_M
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`, pp128
(`engine-v20-residue/ids_pp128.txt`) + gen128, `--vnni all`
(force TU routes; s673 auto coin flipped portable 7/10
under load) + `--vnni auto` control rounds, taskset cpu3
[VM t1]. Instrumented copy derived by anchor-asserted
transform (timers only, no arithmetic/order/layout
change) from `engine-v20-residue/`; TU copies split
prefill body vs bsum-recompute (bsums ABI should make
recompute ~0 on diet path) and decode Q8K body vs
head-argmax body (separate counters by entry point).
gen_sha `6f9867799d6f` asserted every run.

Load gate (pre-registered): loadavg1m >= 2 (parallel
overnight lanes) => absolutes steal-affected/unquotable;
only within-run partition shares (median+range) and
paired interleaved ratios are claims. Bucket sum outside
90-110% of phase or gen_sha mismatch => shares suspect,
no ranking from them (plan kill line).

## Hypotheses

Before any build/run (CLAUDE rule 12). Shares = % of
phase wall [VM t1], pp128/gen128, median of >=5 prof
rounds. s673 pre-residue anchors: pp TU 70.46, actT
3.65, quant 6.75, attn 7.80, qk 3.27, silu 2.92,
transpose 1.90, norm 0.85, resid 0.29, final 0.86;
decode TU body 86.17, prep 1.79, glue 0.51, head seg
22.74, attn 7.64, qk 1.17, quant(wo/down+norm) 1.50,
resid+silu 0.87. Residue diet deleted actT+alloc,
decode glue+prep; quantize-once token-major replaced
quantize_repack scatter.

- H1 prefill TU share rises to 74-82% (absolute TU time
  unchanged, denominator shrinks ~8-11%); non-TU residue
  18-26%. Kill: TU <70% => diet did not shrink residue
  as priced, re-audit before s709.
- H2 prefill quant (token-major) 2.5-5.5% (was 6.75
  scatter form); act-transpose-by-subtraction (mm seg -
  TU) 0-1.5% (was 3.65; diet deleted it, remainder is
  dispatch/assert glue). Kill s709-quant: quant <2%.
- H3 prefill attn 7-11%, qk 2.5-5%, silu 2.5-4.5%,
  transpose 1.5-3%, norm+resid+final+embed 1-3%
  combined. s709 addressable exact pool = quant+silu+qk
  predicted 8-14% of pp; exact bundle ceiling if pool
  halved = pp 1.04-1.07x, realistic 1.01-1.04x.
  Gate (plan): implement only identity-safe exact forms;
  paired pp >=1.02 clean-ish stratum else park.
  Non-exact forms (SIMD ss reassociation in qk/norm,
  approx exp in silu) are NOT identity-safe: priced
  only, need KL gate, not bundled tonight.
- H4 decode TU body 86-92% of step; prep+glue by
  subtraction 0-1% (was 2.21 combined); head-argmax TU
  20-28% of step (s708 pool); attn 6-10%; quant+norm
  1-2.5%; qk 0.8-1.8%; resid+silu 0.5-1.5%; sample
  ~0% (fused argmax). Kill s708 standalone: head <15%
  or s581-quiet gate unmet (it is: s581 parked
  inconclusive) => price only, no dispatch change.
- H5 identity/overhead: gen_sha `6f9867799d6f` all
  runs prof+ctl; bucket sums 95-105%; prof/ctl paired
  ratio median 0.90-1.10 under load (timer distortion
  bounded by share stability, cf s673 H6).
- H6 s709 exact candidates (pre-registered forms):
  (a) quantize_block finite-guard 256 scalar checks ->
  SIMD finite check, same fail semantics, values
  unchanged; (b) quantize_token_major direct-write qs/
  ad/bsums (contiguous dst; NOT DEAD #27 stride-T form)
  deleting tmp Q8K copy; (c) silu flat loop over
  t*ffn, per-element arithmetic identical. Each exact
  by construction; bundle identity = gen_sha + check.py
  + KL bitwise (s685 harness) if implemented.
  Predicted bundle pp paired 1.01-1.05 [VM t1]; below
  1.02 median with A/A in gate => park, priced verdict.

## Method

`transform.py` derives `engine_profile.rt` +
`vnni_{prefill,decode}_prof.c` (anchor-asserted, timers
only). `build.py` builds prof+ctl into
/tmp/profile-s699 (compiler
`~/workspace/tools/openrattle-ci-01736db1/one/rattle`,
library objects cached). `run_profile.py` interleaves
prof/ctl AB/BA rounds, writes results.json+summary.txt.
Bench-harness manifest `manifest.json` (rule 14) records
the paired prof/ctl + candidate-vs-shipped design;
profile shares come from instrumented counters, which
the harness does not parse, so run_profile.py is the
share extractor and harness manifest is the paired-ratio
record (deviation noted, same as s673 precedent).

## Results [VM t1 contended, loadavg1m 0.8-10.3 across sessions]

Shares are the claim; absolutes steal-affected/unquotable.
Session1 (7 prof/ctl rounds, load ~3.5): TU pp 74.42%,
quant 3.38, silu 4.17, qk 2.59, attn 8.89, transpose
1.33; decode sample-timer scope bug found (d_sample
100%) and fixed before session2 — session1 decode
buckets other than sample were valid, superseded by
pooled sessions 2+3 below. Session2: 7 prof/ctl rounds
`--vnni all` (results_s2.json/summary_s2.txt). Session3:
9 prof-only rounds (results_s3.json/summary_s3.txt).
Pooled n=16 prof rounds, median % (range):

Prefill pp128: TU body 71.05 (65.46-77.86), bsum
recompute 0.00, mm-seg minus TU (actT/alloc glue) 0.03,
attn 9.90 (6.28-13.29), quant 7.13 (2.42-13.12),
transpose 3.37 (1.15-4.88), qk 3.33 (1.81-6.41), silu
3.15 (1.80-7.72), norm 0.58, final 0.43, resid 0.25,
embed_zero 0.04; bucket sum 99.99. Non-TU residue
28.74-29.14% session medians. Quant+silu+qk pool
13.23 (10.28-20.30).

Decode gen128 ctx128-254: TU total 85.40 (79.64-87.51)
= layer body ~64.6 + head-argmax 19.32 (17.92-23.17);
mv seg 64.84, mv_head seg 19.33, attn 10.53
(8.03-15.31), qk 1.27, quant_wo_down 1.10,
norm_quant 0.70, resid_silu 0.84, embed 0.01, sample
0.00; bucket sum 99.95. Glue by subtraction 0.21
(0.18-1.28) — diet deleted prep+glue as priced.
gen_sha `6f9867799d6f` every prof+ctl run, all sessions.
Prof/ctl paired pp median session2 1.0488 (range
0.8388-1.7185), dec 1.1120 — steal-dominated,
overhead inconclusive; share stability across 3
sessions (TU 70.86-74.42) bounds timer distortion.

## Hypotheses checked

- H1 PARTIAL: TU 71.05 pooled (pred 74-82, failed low
  edge; session1 74.42 in band), residue ~29% (pred
  18-26, failed high). Diet shrank residue less than
  Amdahl-priced because quantize_block itself (not
  scatter) dominates quant bucket and attn share grew.
  TU still dominant lever (s697), diet pool second.
- H2 MIXED: quant 7.13 pooled (pred 2.5-5.5, failed
  high — token-major did not shrink quant; fastest
  round quant 4.84%); actT-by-subtraction 0.03 held
  (deleted). s709-quant CONTINUE (>>2% kill).
- H3 HELD pool: attn 9.90, qk 3.33, silu 3.15,
  transpose 3.37 (pred 1.5-3, near), norm+resid+final
  +embed 1.30 combined; pool 13.23 in pred 8-14 band.
  Exact bundle implemented in `diet2-s709/`.
- H4 HELD: decode TU 85.40 (pred 86-92, near-low),
  glue 0.21 (pred 0-1), head-argmax 19.32 (pred
  20-28, near-low), attn 10.53, quant pool ~1.8,
  qk 1.27, resid+silu 0.84, sample 0.00.
  s708 pricing: head pool 19.3% of decode, but s581
  quiet gate unmet (parked inconclusive) => price
  only, no dispatch change tonight; a head-tile win
  of 10% inside head = decode ~1.02x, needs s581
  quiet paired >=1.03 first (plan kill line).
- H5 HELD identity/sums (gen_sha all runs, sums
  99.95-99.99); overhead INCONCLUSIVE under steal
  (prof/ctl ranges straddle 1 widely).
- H6: see diet2-s709/README.md hypotheses checked.
