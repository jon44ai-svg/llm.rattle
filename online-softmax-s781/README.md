# s781 single-pass online-softmax decode attention (spike/flag)

FlashAttention-style (arXiv:2205.14135) CPU analogue for decode:
one pass over s<=pos per KV-head pair (group==2, d==128, the
shipped `attn_decode_pair` shape): score -> running max m ->
rescale (denom, acc[2 heads]) by exp(m_old-m_new) only when m
moves -> acc += exp(score-m)*V[s]. Scores/probs never
materialized. Behind `--attn online` in `engine-v20-residue`
(decode only; prefill keeps shipped simd path, so pp is a
control). Default unchanged. No KV-dtype/proved/qwen4 touch.

## Hypotheses

Written before any build/bench run of this spike.

- H1 exactness: NOT bitwise vs shipped (rescaling reorders f32
  rounding: acc built at shifting scales, final divide by denom
  vs shipped probs[s]/denom splat). Bounded: python f32 model of
  both orders, random scores/V ctx2048, max rel err < 1e-5;
  end-to-end gen ids at ctx512 and ctx2048 prompts identical to
  shipped arm (same gen_sha per ctx). Why: both are exact
  softmax in reals; f32 reassociation error ~1e-7..1e-6 rel.
  Fail = gen_sha differs at either ctx (then bounded claim only,
  no keep without KL follow-up row).
- H2 speed ctx512 [VM t1]: paired decode ratio online/shipped
  0.99-1.01. Why: K+V bytes unchanged and dominant (per token
  28 layers x 8 kv x 512 x 128 x 4B x 2 = 112MB KV traffic vs
  scores/probs ~16KB/head-pair already L1/L2-resident); exp
  count identical; saved score/prob passes are cache hits.
- H3 speed ctx2048 [VM t1]: paired decode ratio 0.99-1.02.
  Why: KV traffic 448MB/token, scores/probs 64KB/head-pair
  still cache-resident; online adds rescale vec-mults on max
  updates (expected ~ln(2048)~8/head if scores were random
  order, more early) and interleaves K/V streams (prefetch
  risk), offsetting the saved passes.
- Gate (row): keep only if paired median >=1.02 at BOTH ctx512
  and ctx2048 [VM t1] with H1 gen_sha equal; else kill (flag
  stays unmerged / recorded dead), no promotion either way
  without Jo.
- H4 control: paired pp ratio ~1.00 (prefill untouched); a pp
  move >1% indicts bench noise/contention, not the spike.

Method: same binary, shipped arm `--attn simd`, cand arm
`--attn online`, `--vnni auto`, taskset t1, AB/BA paired
rounds, prompt ids = ids_pp128 tiled to ctx, gen 32, decode
tok/s from engine report, gen_sha asserted per arm/ctx.

## Hypotheses checked

[VM AMD EPYC 9D25 t1, taskset cpu3, --vnni auto, 5 AB/BA
rounds/ctx, gen32 EOS-stopped at 18, loadavg 1.0-2.5
contended; absolutes unquotable, paired median is claim.
Full log: results.txt]

- H1 HELD: gen_sha identical both arms both ctx
  `d58d6e2e9553` (18 ids); f32 model max rel err (vs RMS)
  7.9e-6 < 1e-5, max-updates median 8 max 18 (ctx2048,
  200 trials). Not bitwise by construction; bounded as
  predicted.
- H2 FAILED (worse): ctx512 dec paired median **0.8704**
  range 0.7258-0.9637, all 5 rounds <1. Predicted 0.99-1.01.
- H3 FAILED (worse): ctx2048 dec paired median **0.8180**
  range 0.7908-0.9586, all 5 rounds <1. Predicted 0.99-1.02.
- H4 pp control median 1.0247 ctx512 / 0.9967 ctx2048 with
  +-9-17% round swings: contention noise confirmed, but dec
  sign is 10/10 negative and magnitude >> pp median drift.
- Gate: **KILL**. 0.87/0.82 << 1.02 at both ctx. Do not merge
  as a keep; flag recorded dead. Default shipped path
  untouched on main.

Why slower (belief update): shipped 3-phase loop keeps live
vec regs per phase (dot: 16 q/r + 8 acc; V: 16 acc); online
pair keeps 16 q/r + 16 acc + dot accs live simultaneously
(>16 ymm) => spills every s, plus interleaved K/V streams.
Scores/probs materialization was never the cost on CPU
(cache-resident); FlashAttention IO win does not transfer
to single-token decode where K/V bytes are unchanged.
Follow-up only if revisited: block-tiled online (rescale
per 64-block, phases separated) or single-head online
(8q+8acc, K re-read from cache) -- neither predicted >=1.02
by this evidence; no new row filed.
