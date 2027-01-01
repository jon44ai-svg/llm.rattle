# s885 R4 lazy paired decode quiet rerun (s870 gate)

s870 (`r4lazy-s870/`) left H3 inconclusive: lazy/off decode
paired median 0.9911 [VM EPYC-9D25 t1] over 9 rotated rounds
pp128/gen256, but rounds 6-8 lazy arms ate steal
(loadavg to 4.67); quieter rounds 2-4 gave
1.1003/1.0546/1.0913, eager/off median 1.1166 same session.
This row is the exact rerun: same binary source
(`engine-v20-residue`, `RATTLE_R4` off/eager `=1`/lazy),
same `r4lazy-s870/bench_paired.py` unmodified (9 rotated
rounds, pp128/gen256 `--vnni auto`, taskset cpu3, bench
flock, gen_sha asserted every run), fresh build to
`/tmp/r4quiet-s885`. No code change, flag stays default
off, promotion is Jo's. $0, [VM t1] only.

## Hypotheses

Written and committed before the rerun. Host
[VM EPYC-9D25 t1], taskset cpu3, bench flock, loadavg
recorded per round; paired rotated off/eager/lazy, same
binary, pp128/gen256 (241 gen ids).

- H1 identity: gen_sha `6f9867799d6f` (first 128 ids) and
  241 gen ids every arm every round; banner bytes lazy =
  off = 648,509,440, eager = 1,297,018,880. Why: rerun of
  s870 H1/H4, already held; script asserts sha.
- H2 decode gate [VM t1]: paired GEN=256 decode lazy/off
  median **>=1.02** (expect 1.05-1.11). Why: s870 quiet
  rounds 2-4 were 1.05-1.10 and eager (same R4 kernel,
  2x footprint) median was 1.1166 contended / 1.0839 in
  s848 quiet; in-place lazy conversion costs ~nothing
  (s870 H4/H5), so lazy should track eager minus noise.
  Gate: median >=1.02 passes; <1.02 fails the s870 H3
  gate as-is (no cherry-picking quiet rounds — median of
  all 9 paired rounds is the number).
- H3 prefill/load/RSS [VM t1]: lazy/off paired medians pp
  0.99-1.01, load_s 0.95-1.05, rss_end/HWM 0.95-1.05.
  Why: s870 H2/H4/H5 held (0.9908 / 0.9824 / 1.0002 /
  1.0000); rerun should reproduce within steal noise.
- H4 session quality: if loadavg 1-min stays >3 for most
  rounds or any arm dec collapses <15 tok/s (steal
  signature in s870 rounds 6-8), verdict is inconclusive
  again regardless of median — report, don't quote.

## Hypotheses checked

[VM EPYC-9D25 t1] taskset cpu3, flock, 9 rotated rounds
pp128/gen256, fresh build `/tmp/r4quiet-s885` from
`ef02c66` (origin/main at claim), script unmodified;
full log `results.txt`. Loadavg 1-min 3.41 -> 1.59 across
rounds (other night lanes; not fully quiet, see H4).
Medians: off pp 112.98 dec 34.42, eager pp 112.97 dec
33.44, lazy pp 114.62 dec 33.20 tok/s.

- H1 identity: **held.** gen_sha `6f9867799d6f` + 241 ids
  asserted all 27 runs; bytes lazy = off = 648,509,440,
  eager = 1,297,018,880 every round.
- H2 decode gate >=1.02: **failed.** lazy/off paired
  median **0.9841** [0.8249..1.0166; rounds
  0.8249/0.9038/1.0144/1.0166/0.9808/0.9822/0.9841/
  0.9988/0.9972]. No round reached the 1.05-1.11
  expectation. Control arm says this is not a lazy-only
  defect: eager/off median **0.9722** [0.8997..1.0749]
  same session — the R4 kernel itself no longer beats
  shipped layout on current main in this session, vs
  eager 1.0839 (s848) / 1.1166 (s870 contended). Either
  shipped decode improved since (merged lanes) or host
  state changed; this rerun cannot separate those, and
  does not need to: the gate as pre-registered fails.
- H3 pp/load/RSS: **mixed.** pp lazy/off median 0.9840
  (just under 0.99 band), load_s 1.1577 (over 1.05;
  rounds 0-1 lazy load 3.74/3.53s under loadavg >3,
  later rounds ~off), rss_end 1.0003, HWM 1.0001,
  rss_pp 1.0001 (all held, exact s870 reproduction);
  lazy/eager rss_end 0.5357.
- H4 session quality: **not triggered** by the
  pre-registered rule (loadavg >3 only rounds 0-1, no
  arm dec <15; dec stable 28.60-36.33). Honest caveat:
  loadavg 1.59-3.41 is not "quiet" in absolute terms, so
  a truly idle-host rerun could shift the median — but
  eager control <1 too, and rounds 2-8 (loadavg
  2.78->1.59) lazy/off median is still ~0.984. Quoting
  only quiet rounds would not pass either.

Verdict: **gate FAIL, flag stays off, no promotion.**
`RATTLE_R4=lazy` still removes every eager cost
(RSS/HWM/bytes = flag-off, s870), but on current main
there is no decode win to promote: lazy 0.9841x, eager
0.9722x paired [VM EPYC-9D25 t1]. Next R4 work should
first explain the eager-control regression vs s848
(shipped-path improvement vs host drift) before any new
layout work; do not re-run this gate hoping for noise.
No notebook change (defaults unchanged), $0 spent.
