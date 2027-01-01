# s864 opt-in --tiled prefill arm, packed mmap, e2e (from s855)

s855 verdict KEEP: orig-layout tiled unpack bitwise exact 7/7,
paired matmat pp median 1.049-1.067, persistent 0.563x, workspace
4,864B [VM EPYC-9D25 t1]; next row = engine integration opt-in
--tiled reading packed mmap, decode keeps repack, e2e gates.
This row: that integration in shipped engine-v20-residue, default
OFF (no flag = shipped path verbatim), no promotion/default flip,
no Quill/KV/qwen4/proved surface, $0. Tiled TU = s855 kernel
generalised T<=128 any tail, zmm tier only (else banner+fallback
to repack); packed bytes via foreign-C mmap of the GGUF file
(PROT_READ/MAP_PRIVATE, file-backed/reclaimable), repack still
built for decode/embed, so anon RSS unchanged this row — the
RSS win needs a later decode-orig row, not claimed here.

## Hypotheses (before any build/run, rule 12)

Gate (row): keep-checkpoint if e2e paired pp tiled/repack
>=1.02 [VM EPYC-9D25 t1] AND exact; else checkpoint-record
(opt-in stays, default untouched either way; promotion=Jo).

- H1 exact [VM t1]: --tiled pp128/gen128 gen_sha 6f9867799d6f
  and Paris, same as --vnni auto arm. Why: s855 bitwise 7/7,
  identical S/M + epilogue association; only operand source
  (mmap packed tile vs persistent repack) differs.
- H2 pp [VM t1]: paired pp ratio tiled/repack 1.02-1.06.
  Why: s855 matmat-only 1.05-1.07 diluted by attn/norm/quant/
  transpose share of prefill, minus mmap first-touch faults
  (page-cache warm from load reads, so small). Below 1.02 =
  dilution/faults ate the matmat win; gate fails honestly.
- H3 HWM: tiled HWM >= repack HWM, delta <= ~300MB (touched
  packed layer bytes ~270MB file-backed resident; repack anon
  retained for decode). No HWM win predicted this row; a win
  would mean pages were reclaimed/not resident. Anon unchanged.
- H4 load: loadavg ~2 (parallel lanes); paired ABBA median
  only, absolutes unquotable; A/A halves 0.97-1.03 or pp
  magnitude inconclusive.

## Iteration 2 (before rerun): prefault at load
Cold-mmap bench (results-cold.txt, 6 rounds): exact/Paris PASS,
pp ratio 0.657-0.842 — H2's "faults small" wrong: ~270MB packed
first-touch inside timed prefill swamps s855 matmat win; HWM
tiled ~961MB vs repack ~868MB. Fix symmetric with repack
(materialised at load, excluded from pp): prefault mmap in
tiled_mmap_file (WILLNEED+touch), cost in load_s, bench reports
load_s both arms. H2b: pp ratio 1.00-1.06 [VM t1], load_s delta
+0.1-0.5s; gate unchanged >=1.02.

## Results [VM EPYC-9D25 t1, taskset cpu3, bench flock]
Raw: results.txt (prefaulted, 9 ABBA rounds), results-cold.txt
(6 rounds, killed), test.txt. Same binary both arms.
- Exact: gen_sha 6f9867799d6f every run both arms, Paris both;
  TU unit 20/20 BITWISE vs repack (Q4/Q6, T=1/16/32/37/128).
- Paired pp ratio tiled/repack median **0.8033** (0.767-0.847);
  med pp 91.76 vs 115.37, dec 35.54 vs 34.09 (decode unchanged
  arm, noise), load_s 2.36 vs 2.31. Cold-mmap median ~0.77.
- HWM med tiled 1,103,116 kB vs repack 867,624 kB (+236MB:
  prefaulted file-backed packed resident atop decode repack).

## Hypotheses checked
- H1 exact: **held.**
- H2 pp 1.02-1.06: **failed** (0.8033; H2b prefault 1.00-1.06
  also failed — faults were not the cause). Why s855 misled:
  one synthetic layer-set (9.7MB packed) is L3-resident and
  re-run warm; e2e streams 28 layers from DRAM where tiled's
  strided per-row block reads (144/210B blocks at ~1-3KB row
  stride, 3-4 cachelines/block) waste bandwidth vs repack's
  sequential lane stream. Matmat-only warm != e2e cold-stream.
- H3 HWM: **held** direction (tiled higher, +236MB <= ~300MB).
- H4 load: loadavg ~1.5-2.7, paired median only; ratio range
  tight enough that gate verdict is not load noise.

Verdict: **CHECKPOINT, gate FAIL (<1.02)** — opt-in --tiled
stays default-off in this unmerged PR, no promotion/default
flip. Value kept: exact packed-mmap arm + measured e2e price;
revisit only with sequentialised packed layout (which is
repack by another name) or larger-T/multi-chunk reuse, or as
low-anon mode if decode-orig ever drops the repack (RSS case
unpriced here since repack retained). Next: none queued.
