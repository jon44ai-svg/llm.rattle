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

Pending rerun.
