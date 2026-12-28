# bench-parload2-s653 — s653 parallel load2 [VM load tN]

Wave2-F, branch quill/session-load, base origin/main a06513e.
No engine edit (fresh build of shipped decode2), no promotion/
downloads/notebooks. s531 confirmed parallel load on kvauto
under heavy decaying contention (t3/t1 0.917, t4/t1 0.893
paired load_s; A/A spread huge; quiet rerun owed before any
auto-cap change). Lane09 merged s589 (origdrop load parallel)
and s594 (load t3 confirm) into s653: one load experiment.
s653 = decode2 binary, repack arms t1/t2/t3/t4/auto x 6 rounds
rotated + orig-drop t1/t3/t4 x 3 rounds (orig-drop ignores
--load-threads today: serial repack_one; price that slice) +
guards. pp128/gen16, NO taskset (load threads need cores;
label [VM load tN], t1 arm is the baseline, paired ratios
only — never absolutes vs [VM t1] benches). Loadavg per run;
loadavg at writing ~1.6, quieter than s531 session 1.

## Hypotheses

Written before any s653 build/run (rule 12).

- H1 identity: all repack+orig runs rc=0, fallback=0,
  q4=168 q6=29, single gen_sha a029403d25f2 (s493/s531
  gen16 pin; decode2 gen identical by promotion gate),
  printed load_threads == requested, auto prints 4.
- H2 parallel pays, quieter [VM load tN]: paired load_s
  t3/t1 median 0.65-0.95, t4/t1 0.65-1.00, t2/t1 0.75-1.00;
  confirm = t3 or t4 median < 0.95 with majority rounds <1.
  Why: s493 t3/t1 0.756, s531 contended 0.917/0.893.
- H3 auto == t4 [VM load tN]: paired auto/t4 load_s median
  0.92-1.08 (s531 A/A median 1.0498, spread 0.77-1.61).
- H4 t4 vs t3 [VM load tN]: paired t4/t3 median 0.90-1.10;
  <0.90 = t4 really better quiet (cap 4 vindicated),
  >1.10 = s493 anomaly real (cap-3 candidate for Jon).
  No cap change on this row either way.
- H5 RSS flat: median peak HWM across repack arms within
  +/-40,000 KiB, 460-530k KiB (s531 ~495k); orig HWM
  830-920k KiB (arena resident).
- H6 orig-drop serial slice (s589) [VM load tN]: orig
  paired load_s t3/t1 and t4/t1 medians (3 rounds) each
  0.90-1.10 (flag unused there — thread invariance), and
  orig median load_s / repack-t4 median load_s > 1.1
  (zero-fill + serial repack tax; s452 contended 1.854x,
  s530 mechanism). If orig/t4 <= 1.1 quiet, parallelizing
  orig-drop load is low-value; if >= 1.5, it is the
  biggest load slice left.
- H7 guards: --load-threads 9 / abc reject rc != 0 naming
  (0..8), no weights line.

Gate: parallel load on decode2 confirmed iff H1+H2+H7 hold.
Cap/orig-parallel changes are Jon decisions, evidence only.
