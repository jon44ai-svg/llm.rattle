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

## Census ([VM t1] EPYC-9D25, contended loadavg ~2.5,
results.txt + results2.txt; min-of-9 = least-contended)

Eligibility (probe, exact): rows=1008 create ok dec/pre rc=0
(portable rung lost: Q4 fallback rows%64, Q6 fallback rows%32);
rows=1000 create NULL; cols=1000 create NULL; cols=16384
(blocks=64) rc=0, cols=16640 (65) create ok but dec/pre rc=-1
Q4+Q6; 5120x17408 (68) and 5120x25600 (100) rc=-1, transposes
17408x5120 / 25600x5120 rc=0; 9728x2560, 2560x9728, vocab
151936/248320 (cols=256), kv 512 all rc=0.

Timed ns/elem min-of-9, ragged vs aligned (run1/run2):
decode 1008x1024 0.0244/0.0243 vs 1024x1024 0.0260/0.0251;
2032 0.0254/0.0247 vs 2048 0.0248/0.0252; 1008x3072
0.0261/0.0255 vs 1024x3072 0.0256/0.0257; 3056 0.0258/0.0255
vs 3072 0.0252/0.0265; Q6 1008 0.0235/0.0237 vs 1024
0.0243/0.0245; 5104x5120 0.0323/0.0460 vs 5120x5120
0.0310/0.0355 (cache-size effect, both). Prefill T32 mins
0.0173-0.0192 ragged and aligned alike. Blocks=64
1024x16384 dec min 0.0274/0.0286 (streaming), pre 0.0247/0.0235.
Medians steal-noisy (max 3-6x min); no median claim made.
R4=1 decode min 2048x1024 0.0239/0.0238 vs off 0.0248/0.0252;
2032 R4=1 0.0257/0.0254 = shipped lane, silent.

## Hypotheses checked

- H1 held: ragged %16-clean rows within ~+-5% ns/elem (min)
  of aligned, decode+prefill, Q4+Q6. Rows%64/%32 cliff exists
  only in portable repack + R4 eligibility, not VNNI speed.
- H2 held: rows%16!=0 / cols%256!=0 create NULL, whole tensor
  portable, no partial rung.
- H3 held, the finding: blocks>64 hard rc=-1 both regimes;
  ffn_down at ffn=17408/25600 is past it while gate/up are
  fine. Prefill routing guards (portable fallback); decode
  routing does not guard blocks (vnni_dec on vnni!=0,
  assert rc==0) = crash hazard on such a model, not slowdown.
  >10% plausible-shape cliff: yes (100% of down-proj VNNI).
- H4 held: every probed plausible Qwen dim %64==0; rows rungs
  cost ~0 until pruned/sliced/expert shapes appear.
- H5 held directionally: R4 micro gain ~4-6% at rows%64
  (min, noisy; s854 e2e 1.084 is the quotable number),
  rows=2032 silently loses it. Opt-in only, so soft.

Verdict: no rows fix warranted. One real cliff: blocks<=64.
Next rows filed s859 (blocks>64 split-cols + decode guard),
s860 (rows%16 pad-row repack, gated on a real ragged shape),
s861 (portable Q4%32/Q6%16 rungs for non-VNNI hosts).
Reproduce: cc -O3 -march=native -o /tmp/census858
cliffs-s858/census.c engine-v20-residue/vnni_decode.c
engine-v20-residue/vnni_prefill.c -lm && taskset -c 0 /tmp/census858
