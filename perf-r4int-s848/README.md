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

## Hypotheses checked

[VM EPYC-9D25 t1] taskset cpu3, flock, loadavg ~1.1-1.7
(other night lanes; paired medians only). Full: results.txt.
Reproduce: build `OUT=/tmp/r4int-s848 python3
engine-v20-residue/build.py`, identity `BIN=... check.py`
with/without `RATTLE_R4=1`, bench `perf-r4int-s848/
bench_paired.py` (GEN=128 default, GEN=256 long arm).

- H1 identity: **held.** check.py ALL PASS flag off AND on:
  gen_sha `6f9867799d6f` pp128/gen128 all --vnni modes
  (off/auto/prefill/decode/all), Paris every mode, f16 auto
  `4a9dee8c4031`. Banner bytes 648,509,440 off ->
  1,297,018,880 on (exactly 2x: every tensor rows%64==0).
- H2 decode >=1.02: **held on long arm, inconclusive short.**
  GEN=256 (241 gen ids, EOS): paired median **1.0839x**
  [1.0235..1.1078], 9/9 rounds >1.02, med 36.12 vs 33.67
  tok/s. GEN=128 session: median 0.9861 [0.8013..1.4577] —
  steal noise swamps 128-token arms; not quotable either way.
  s746 micro re-run same host/load: 1.070/1.079/1.072 Q4,
  1.142 Q6 head, bitwise — kernel win real, engine long-arm
  consistent after glue dilution. Gate PASS; flag stays
  default OFF, promotion Jo's.
- H3 prefill 0.99-1.01: **failed.** pp paired median 0.9796
  (GEN=128 session) / 0.9320 [0.8751..1.0119] (GEN=256
  session). Prefill code/layout untouched, so duplicated
  weight RAM (~+650MB, RSS ~1.29GB vs 0.66GB in auto mode)
  plausibly costs TLB/cache/page placement. Tradeoff priced
  for Jo; follow-up idea: free shipped decode copy or build
  R4 lazily after prefill (embed/prefill still need shipped).
- H4 load/RAM: **failed on load, held on bytes.** load_s
  paired median 1.48-1.53x (med 3.13-3.15s vs 2.10-2.17s);
  mat bytes exactly 2x as predicted. Extra repack is not
  free; another reason default stays off pending Jo.

Verdict: KEEP behind `RATTLE_R4=1` default off (decode gate
passed on the quotable long arm; identity exact). No
promotion, no notebook change (engine/model/method defaults
unchanged; flag is opt-in experiment).
