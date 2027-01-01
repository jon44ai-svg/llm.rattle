# s859 — blocks>64 decode crash hazard (from s858 census row)

Shipped `engine-v20-residue`, $0, no Quill/KV/Qwen4/proved change.

## Hypotheses (before any run)

- H1 (hazard): a decode tensor with cols=16640 (65 Q8_K blocks,
  rows%16==0, Q4_K/Q6_K) is accepted by `vnni_build_one` and
  routed `vnni_dec=1`, but `vnni_matvec_q8k`/`vnni_argmax_q8k`
  reject blocks>64 (`q8k_args_ok`), so `matvec_q_rep`'s
  `assert!(rc==0)` / argmax `assert!(bid>=0)` panics on first
  decode token. Prefill does not crash: `vnni_pre_ok` caps
  blocks<=64 and the legacy TU branch falls back on rc!=0.
  Plausible shape: ffn_down cols=ffn>16384 on larger Qwen.
- H2 (root cause): the cap is real only for non-Q8K
  `vnni_matvec` (stack `bsum4/6[64][*]` in matvec512/256).
  Q8K kernels (512/256/R4) read `acts[b].bsums` and loop b
  unbounded with sequential per-block f32 epilogue, so dropping
  their guard is exact, not an approximation.
- H3 (split-cols fix): chunking non-Q8K matvec into <=64-block
  slices, carrying the f32 accumulator through out[] between
  slices (load instead of zero-init), preserves the exact
  sequential addition order for any blocks; blocks<=64 takes
  one slice and is bitwise unchanged. Guard+fallback in the
  engine alone cannot work: when TU serves decode+prefill no
  portable repack/fb copy is retained to fall back to.
- H4 (gates): synthetic cols=16640 Q4_K+Q6_K matvec/q8k/argmax
  bitwise vs scalar oracle replicating epilogue order; shipped
  model gen_sha `6f9867799d6f` + Paris unchanged [VM t1].

## Method

Synthetic C test (`test_blocks.c`) links shipped
`vnni_decode.c` directly, deterministic LCG inputs, scalar
oracle. Then build shipped engine, run check.py identity gates.

## Hypotheses checked

- H1 held: pre-fix synthetic cols=16640 create ok, matvec/
  matvec_q8k rc=-1, argmax -1 (Q4+Q6) — engine assert panic
  path confirmed at TU level; s858 census same finding.
- H2/H3 held: fix in `vnni_decode.c` only — q8k guard cap
  dropped (kernels unbounded), non-Q8K matvec512/256 take
  <=64-block slices [b0,b1), accumulator carried via out[].
  Prefill unchanged: blocks>64 still guarded portable fallback
  (exact, soft cliff only; split-prefill not in this row).
- H4 held: `blocks-s859/check.sh` ALL PASS x3 (default,
  RATTLE_R4=1, RATTLE_VNNI_TIER=ymm): Q4+Q6 cols=16640
  matvec/q8k bitwise vs scalar oracle, argmax exact.
  Shipped check.py [VM t1] ALL PASS: gen_sha `6f9867799d6f`
  off/auto/prefill/decode/all + Paris, f16 `4a9dee8c4031`.
- Timing (contended VM, min-of-9, direction only): Q4
  5120x16384/17408/25600 decode rc=0, ns/elem 0.142/0.107/
  0.082 — no blocks>64 cliff; absolutes steal-affected,
  not quotable vs s858 census numbers.
