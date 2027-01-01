# s755 by-lane / multi-row accumulators on x86 (rows in lanes, no hsum)

Refill H ref #12: numallama ARM SDOT-by-lane 4-row packing
avoids horizontal reduction. On x86 shipped already does the
literal form: `engine-v20-residue/vnni_decode.c`
`matvec512_q8k` is lane=row (16 rows/zmm, `vpdpbusd` per
(gc,16 rows), no hsum anywhere in decode/prefill; prefill
`laneB` adds B token accumulators on the same layout).
s746 R4x16 (merged, keep-direction) then showed sharing one
activation broadcast across **4 row-groups** (64 rows) with an
**interleaved repacked layout** beats shipped in paired
medians (contended [VM EPYC-9D25 t1], magnitude owed quiet).

## Slice (builds on s746, does not duplicate it)

Decompose the R4x16 mechanism: is the win (a) accumulator
multiplicity + broadcast sharing, or (b) the single
interleaved weight stream? Candidate = multi-row-group
accumulators on the **shipped layout, no repack**: process
G g16 groups at once (G in {2,4,8} = 32/64/128 rows), one
broadcast register feeds G `vpdpbusd`, G independent
acc/S/M/out chains, weight streams strided by group.
Plus split-acc variant G4S2 (2 acc per group, chunk-parity,
summed at j end) attacking the serial dpbusd chain within j.
Reference arms: shipped (G=1) and s746 R4x16 verbatim logic.
Experiment dir only (rule 13); no shipped file touched
(s848 owns R4 integration, s748 bias, KV/Quill/qwen4/proved/
sampler untouched); no promotion. If no-repack G4 matches
R4x16, s848 integration gets cheaper (no new layout, rows%16
not %64, embed/head paths unchanged); if not, layout
contiguity is the mechanism and s848 stands as planned.
Arithmetic per row unchanged (integer acc/S/M reassociation
is exact; f32 epilogue per row, same b-order) => bitwise
identical by construction, verified not assumed.

## Hypotheses

Written before any build/bench. Paired interleaved AB/BA
in-process rounds vs shipped, median ratio, taskset one CPU,
loadavg recorded; other night lanes may run => absolutes
unquotable, paired ratios only, host labelled from
/proc/cpuinfo at run time [VM host t1].

- H1 identity: every variant (G2/G4/G8/G4S2/R4) BIT-identical
  to shipped on Q4_K 3072x1024, 1024x3072, 2048x1024 and
  Q6_K 151936x1024 head, random in-range data. Why: only
  scheduling/stream order changes; per-row ops identical.
- H2 Q4 cache-resident shapes [VM host t1]: G4 paired ratio
  vs shipped **1.03-1.15x**, and >=0.98x of R4x16's ratio.
  Why: s746 mechanism on L2/L3-resident weights is broadcast
  loads + serial acc chain, both fixed without repack;
  strided streams still hit cache.
- H3 Q6 head 151936x1024 [VM host t1]: G4 ratio vs shipped
  **1.00-1.10x** but **below R4x16** (G4/R4 <=0.98). Why:
  155MB stream is prefetcher/DRAM sensitive; 4 strided
  streams should track worse than R4's one interleaved
  stream, unlike cache-resident Q4.
- H4 G sweep: G2 < G4, G8 <= G4 (register pressure: 8x
  acc/S/M/out = 32 zmm before scales/broadcast => spills).
  G4S2 >= G4 on Q4 (C=8 serial dpbusd halved) by 0-3%,
  ~G4 on Q6 head.
- H5 keep gate: byte-weighted (Q4 ~74% / Q6 head ~26% per
  s746) best no-repack variant **>=1.02x vs shipped** =>
  KEEP as s848 alternative; <1.02 => kill-record. Either
  way verdict states G4-vs-R4 so s848 picks layout or not
  on evidence. No engine integration/promotion in this row;
  shipped gen_sha untouched (no shipped file modified;
  candidate gen_sha follows from H1 if integrated unchanged).

## Hypotheses checked

PENDING
