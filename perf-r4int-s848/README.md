# s848 R4x16 integration behind flag + paired decode gate

From s746 (`perf-r4-s746/`): R4x16 4-row-group interleave,
bitwise-exact micro, contended paired 1.13-1.26x [VM EPYC-9D25
t1]. This row integrates it into shipped `engine-v20-residue`
behind env flag `RATTLE_R4=1` (default OFF; promotion is Jo's),
then quiet-ish paired engine decode gate >=1.02 else kill-record.

Design: shipped layout retained untouched (prefill/embed/ymm/
non-q8k paths unchanged); when flag on at `vnni_mat_create`,
tier zmm and rows%64==0, extra R4 buffers
`w4[g64][block][gc][s4][lane][4]`, sc4/mn4/d4/dmin4 likewise,
are built alongside (weights duplicated in RAM while flag on —
priced in `vnni_mat_bytes`). `matvec512_q8k` (incl. bias argmax)
dispatches to the R4 kernel iff buffers present; rows%64!=0 or
ymm tier => shipped path. Per-row integer/f32 ops identical to
s746/shipped => bitwise by construction, verified not assumed.
UNPROVED foreign C, same status as shipped TU; no proof touched.

Note: kanban id s848 collided (Quill qwen4-c5 row, later line
wins); this work tracked as s854 referencing s848. Quill/KV/
qwen4/proved/sampler untouched.

## Hypotheses

Written before integration build/bench. Host [VM EPYC-9D25 t1],
taskset cpu3, bench flock, loadavg recorded; paired interleaved
AB/BA flag on/off, same binary, pp128/gen128.

- H1 identity: gen_sha `6f9867799d6f` + Paris exact in ALL
  `--vnni` modes (off/auto/prefill/decode/all) with flag OFF
  and flag ON; f16 auto `4a9dee8c4031` flag on. Why: per-row
  ops unchanged (s746 H1 held bitwise on all shapes).
- H2 decode [VM EPYC-9D25 t1]: paired median flag-on/off
  **1.03-1.15x** quiet-ish (loadavg <~1.5). Why: s746 contended
  kernel medians 1.13-1.26; engine decode also pays attn/KV/
  sampler glue outside matvec, diluting kernel win; quiet
  magnitude likely below contended. Gate: >=1.02 keep flag
  (default still off, promotion Jo); <1.02 kill-record.
- H3 prefill [VM EPYC-9D25 t1]: paired pp ratio **0.99-1.01x**.
  Why: prefill path/layout untouched; only extra RAM footprint
  from duplicated weights could perturb caches.
- H4 load/RAM: flag-on load_s within +10% of flag-off (extra
  repack copy at create); mat bytes ~2x weights when on.
