# s871 rung-aware smallt guard + s868 exact-all flag spike

Flag-only, $0, default unchanged (pad; no flip without Jo).
Note: s868 exact-all merged to main during this spike;
this row is the rung-guard verdict on top of it.
s856/s867: `--smallt exact` = t_count=n only n<32, no-op above;
exact-all priced TU [VM t1] median 1.309x n=33..63, 1.181x
65..95, 1.146x 97..127, weakest near 32-block tops (127:0.987).
This spike: (a) s868 exact-all: `--smallt exact` extends to any
chunk n (t_count=n iff vnni_pre_ok every layer weight, else pad;
portable fallbacks keep %32 assert). (b) `--smallt rung`:
exact-all except rung guard pads when remainder r=n%32==31.
Rationale: TU dispatch = 16-lane rungs + binary remainder
(pad_rung {3,5,6,7}); each rung re-streams weights. r=31 exact
adds +3 passes (8+4+2+1 vs pad 16+16) to save 1 lane; r=30
+2 passes/2 lanes, r=29 +2/3. Cost model cost=k*passes+T fit
on s867 TU: k~0.5 lane/pass best separates wins/losses, guard
iff 3k>1. Only r=31 guarded; r=30 kept exact (measured wins).

## Hypotheses (written before any run, rule 12)
Paired e2e pp [VM EPYC-9D25 t1] taskset, flock lock, Qwen3-0.6B
Q4_K_M, gen=4, arms pad/exact/rung rotated, 2 pairs/n (rerun tops if spread>5%), n near
tops 29,30,31,32,61,62,63,64,93,94,95,96,125,126,127,128 +
s868 anchors 33,48,65,100. Ratio=pad_ms/arm_ms paired median.
- H1 anchors exact>=1.02 e2e at 33/48/65/100 (s868 gate; TU
  2.28/1.3/1.43/1.2 diluted by attn/norm/head).
- H2 near tops exact ratio declines with r and n: r=29/30
  >=1.0 all blocks; r=31 weakest, 127 <=1.01, 31/63 may still
  win 1.0-1.08 (s867 TU 1.07/1.03/1.01/0.99).
- H3 rung == exact bitwise + timing where r!=31 (same t_count);
  at r=31 rung == pad (ratio 1.00+-0.03, A/A calibration);
  rung never <0.97 vs pad anywhere (guard removes only loss).
- H4 exactness: gen ids + checksum identical all arms/runs/n.
- H5 gen_sha/default arm: no-flag default == pad arm, pp128/
  gen128 gen_sha pin 6f9867799d6f; exact/rung same pin (n=128
  t_count identical; flag must not perturb default path).
Gate: ship flag iff H4+H5 and H1; recommend rung over exact
for any future default iff exact r=31 median <=1.01 at >=2
blocks or rung>=exact-0.01 everywhere with 127 saved.

## Hypotheses checked ([VM EPYC-9D25 t1], loadavg 1-5 contended;
results.jsonl e2e 2 pairs, results-rerun.jsonl tops 4 pairs,
results-tu.txt TU 9 pairs x3 reps, results-gen-sha.txt)
E2E host steal swamped 1-3% top effects (A/A n=32/128 paired
ratios 0.64-2.13 rerun; absolutes unquotable). TU paired
medians are the top evidence; e2e anchors + exactness stand.
- H1 held e2e: exact 33:1.534, 48:1.263, 65:1.333, 100:1.199
  (all >=1.02, s868 gate PASS); TU 1.92/1.33/1.41/1.29.
- H2 FAILED at r=31: TU exact 31:1.207, 63:1.082, 95:1.062,
  127:1.078 — wins every block top, not <=1.01. r=29/30 TU
  1.29-1.31/1.13/1.07-1.09/1.05-1.06. Small remainder rungs
  are cheap (weights cache-resident, compute-bound); pass-
  count cost model over-penalises. s867 127:0.987 was noise.
- H3 guard rejected: rung(=pad at r=31) TU 1.004/0.985/0.998/
  1.011 vs exact above — guard sacrifices 6-21% TU at r=31,
  saves nothing. `--smallt rung` arm removed before ship;
  exact-all needs no rung guard. E2E r=31 inconclusive
  (steal), TU + anchors decide.
- H4 held: TU bitwise cols 0..n all 20 n; e2e gen ids +
  checksum identical pad/exact/rung every run (120 runs).
- H5 held: default == pad == exact pp128/gen128 gen_sha
  6f9867799d6f (gen_sha.py ALL PASS, comma-join check.py
  method); default arm untouched. s868's 78028ad31720
  not reproduced on any arm here (s881 investigates).
Verdict: s868 exact-all behind `--smallt exact` stands as
shipped, default pad unchanged, NO rung guard, no default
flip (Jo). Future default candidate is plain exact, r=31 incl.
