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
