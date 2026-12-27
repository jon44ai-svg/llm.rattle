# perf-vnni-decode — s317 foreign VNNI decode prototype (2026-12-27)

Gate (1) of docs/DISPATCH-FOREIGN-TRUST.md option B: a repacked-layout
foreign-C VNNI body, labelled **unproved**, beating the current
row-lane decode matvec paired same-session before any integration.
This is a prototype only: no engine call, no trust decision taken
(Jon), rollback = delete this dir.

`vnni_decode.h/.c` is the foreign TU: opaque handle, repack at
create from decoded source (Q4 u 0..15 / Q6 u=c+32 0..63, scales,
mins, d/dmin), one-token matvec (AVX512-VNNI `vpdpbusd`, lane=row,
16-row lanes, engine-v17 integer epilogue order), boundary
`requires` runtime-checked at create/matvec (type, rows%16,
cols%256, value ranges, finite d/ad; error codes, no assert-abort).
`bench.c` holds the s200/s232 row-lane baseline (extracted from
perf-verify-vnni) + scalar oracle; aggregate = s200 decode-step
shapes/counts, sharded in halves so both layouts fit, variants
interleaved per shard, order alternated per round.

## Hypotheses (written before the run)

- Exactness [VM t1]: foreign vs scalar oracle (Q4 128x512, Q6
  64x512) and vs row-lane on every aggregate shard mat: bitwise
  bad=0. Same integer epilogue order as s232, so identity must hold.
- Speed [VM t1]: paired c = T_foreign/T_rowlane median 0.55-0.70.
  s302 measured vnni512 N=1 c_matvec 0.606/0.614 in-process; ABI
  call + in-matvec activation broadcast prep should add <2%.
- Layout bytes: foreign/rowlane ~1.42 (u8 weights 648.5 MB vs
  nibble row-lane 457.7 MB aggregate, s232 arithmetic).
- Boundary: bad type/shape/range/non-finite inputs rejected with
  error codes, no crash.

## Hypotheses checked

| hypothesis | predicted | measured [VM t1] | verdict |
|---|---|---|---|
| exactness | bad=0 | oracle bad=0; both aggregate shards bitwise vs row-lane, 10/10 mats, both runs | held |
| paired c | 0.55-0.70 | run1 med **0.670** [0.489..1.300], run2 med **0.637** [0.514..1.178], 9 rounds each | held (median); wide range = sibling spikes, absolutes ~2x s302 quiet, unquotable |
| layout ratio | ~1.42 | 648.5/457.7 MB = **1.417** | held |
| boundary | rejects, no crash | bad=0 (type/shape/u-range/NaN d/NaN ad) | held |

s305 gate (1) met at prototype level: foreign body beats row-lane
decode matvec paired same-session, median c ~0.64-0.67 (~1.5x
matvec; c_step_est ~0.69-0.72 with 0.857 matvec share). Slightly
worse than s302 in-process 0.606/0.614 — ABI + activation prep +
contention not separated. Remaining s305 gates: (2) boundary checks
done here, (3) kill-switch + gen_sha CI at integration, (4) wording.
Trust decision still Jon's; nothing integrated.

Reproduce: `bash build.sh && taskset -c 3 ./bench 9`
(`--exact-only` for CI: skips cleanly without AVX512-VNNI).
Files: `vnni_decode.h/.c`, `bench.c`, `build.sh`, `run1.txt`, `run2.txt`.
