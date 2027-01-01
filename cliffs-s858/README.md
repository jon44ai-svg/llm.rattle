# s858 shape-cliff census: rows%64/32/16, blocks<=64

Doc+tool only, no engine change. $0, [VM t1]. Rungs in shipped
engine-v20-residue (code-read, census.c probes them live):
- VNNI TU create: rows%16==0 && cols%256==0 else NULL
  (vnni_decode.c:76, vnni_prefill.c:66) -> whole tensor portable.
- VNNI run: blocks=cols/256<=64 else rc=-1 (decode q8k_args_ok,
  prefill matmat_bs); prefill routing guards it (vnni_pre_ok
  cols/256<=64) but decode routing does NOT (vnni_dec set on
  vnni!=0 alone, matvec_q_rep asserts rc==0).
- Portable repack: Q4 nib64 needs rows%64, Q6 r32 needs rows%32,
  else retained-orig int-simd fallback (repack_one/repack_stream);
  portable Q6 prefill n8 needs rows%32.
- R4x16 (opt-in, default off): rows%64 + zmm else shipped lane16.

## Hypotheses (written before any run, rule 12)

Metric: census.c eligibility probes (create/rc) + timed ns/elem
decode matvec_q8k and prefill matmat_bs T=32, interleaved pairs,
[VM t1] EPYC-9D25. Gate (row): fix only >10% cliffs on plausible
Qwen shapes; this row ships census + next rows, no fix.

- H1: rows%64/%32 are soft under VNNI: rows=1008 (%16=0,%32=16,
  %64=48) and 2032 vs aligned 1024/2048 at cols=1024/3072,
  ns/elem within +-10% decode+prefill (lane16 groups linear in
  rows; only portable repack/R4 rungs are lost, not VNNI).
- H2: rows%16!=0 (e.g. 1000, 151937) and cols%256!=0 are hard:
  create NULL, 100% of tensor falls to portable; no partial rung.
- H3: blocks cliff is hard and plausible: cols=16384 (64) runs,
  16640 (65) create-ok but decode+prefill rc=-1. Qwen ffn widths
  17408 (68 blocks, in-repo geometry docs) and 25600 (100) put
  ffn_down cols past it; decode side is an assert hazard, not a
  graceful fallback. This is the only >10% plausible-shape cliff.
- H4: Plausible Qwen dense rows are %64-clean (1024/2048/3072/
  5120/17408/25600/151936/248320 all %64==0; kv 512/1024 too),
  so rows rungs cost ~0 on real shapes; ragged rows only via
  pruned/merged/expert-sliced tensors.
- H5: R4 rows%64 gate: RATTLE_R4=1 decode at rows=2048 beats
  R4-off by >=2% (s854 median 1.084 e2e), rows=2032 silently
  shipped-lane (no error, no R4) — cliff = lost opt-in gain only.
