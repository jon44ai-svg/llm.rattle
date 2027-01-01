# s778 q8_0 K+V KV cache behind `--kv q8` (default unchanged)

Shipped engine-v20-residue, opt-in only: `--kv q8` stores K and V
as ggml q8_0 blocks (32 elems, f16 scale + 32 i8 = 34 B, 1.0625
B/val) instead of f32 (default) / f16 (`--kv f16`). No q4-K, no
q8-K/q4-V in this row. Lossy: quality gate below, not bit-identical.
s777 budget: q8 ceiling 2.08x vs f32 at ctx4096 (bytes only).

## Hypotheses (pre-registered 2027-01-01, before implementation/bench)

- H1 quality [VM EPYC-9D25 t1]: teacher-forced `--score` on
  bench-perplexity text (315 scored): q8 mean NLL within +0.01 of
  f32 (KL-proxy = delta cross-entropy on true tokens; full-vocab
  KL not dumped by engine), ppl within +1%, top1 within 2 tokens.
  Why: q8_0 per-32 scale keeps K/V rel. error ~0.2-0.4%, far
  below f16-KV's already-accepted perturbation scale in effect.
- H2 speed ctx512 [VM EPYC-9D25 t1, paired AB/BA decode]:
  q8/f32 decode ratio 1.00-1.10. Bytes ceiling is 1.20x
  ((391+117)/(391+31) MB/token) but weights+compute dominate at
  512 and dequant adds ops, so realised << ceiling; may miss the
  >=1.02 keep gate at this ctx.
- H3 speed ctx2048 [VM EPYC-9D25 t1, paired AB/BA decode]:
  q8/f32 ratio 1.10-1.35 (ceiling 1.67x: (391+470)/(391+125)),
  clearing >=1.02. Why: KV read is >half of bytes/token at 2048
  on f32, q8 cuts it 3.76x; attention is BW-bound there (s785).
- H4 default unchanged: no-flag gen_sha pp128/gen128 stays
  6f9867799d6f and Paris holds; `--kv f16` sha unchanged.
  Why: q8 code paths only reachable via the new flag value.
- H5 q8 vs f16 ctx2048 ratio >=1.03 (ceiling 1.24x). Why: same
  bytes argument, half the KV bytes of f16.

Gate: keep (as opt-in, no promotion/default change) only if
ctx2048 paired >=1.02 and H1 holds; else record kill. ctx512
reported either way.

## Implementation

`--kv q8` (alias q8_0) in engine-v20-residue: q8 attention fns
are a mechanical transform of the s234 f16 copies
(`transform.py`, then two dequant fixes below); write path
quantizes K (post-RoPE) and V per 32-block in
`qk_norm_rope_kv`; scalar `--attn exact`/d!=128 fallbacks read
via `kv8_elem`. Bytes stored biased +128 (block shape = ggml
q8_0, byte values differ) so dequant is widen + magic-number
subtract + scale: core int->float Simd cast is by-lane scalar
and cost 0.47x decode before this fix; per-load div/mod +
branchy f16 scale decode cost most of the rest. Default and
`--kv f16` paths untouched.

## Results [VM EPYC-9D25 t1, taskset -c 1, sibling-contended]

Identity pp128/gen128: f32 gen_sha 6f9867799d6f (pin held),
f16 4a9dee8c4031 (held), q8 5fcd83d9c71b (lossy, expected).
Paris holds in all three modes.

Quality `--score` Gettysburg, 315 scored: f32 mean_nll
3.147353 ppl 23.2744 top1 128/315; f16 3.091005 / 21.9992 /
126; q8 3.043722 / 20.9832 / 129. Delta-NLL (KL-proxy) q8-f32
= -0.104: no quality loss on this text (improvement is
small-sample noise, same direction as f16; not a claim q8 is
better). Greedy gen agreement vs f32: 32/32 at ctx512 and
ctx2048 in every paired round.

Paired AB/BA decode, Alice ids prompt+gen32, 3 rounds
(`results-paired.txt`; loadavg 0.9-2.2, siblings on same VM,
ratios noisy): ctx512 q8/f32 median 1.275 (0.80-1.68);
ctx2048 median 0.666 (0.42-0.81). Prefill also slower q8
(ctx2048 round2: 21.1 vs 33.2 tok/s).

## Hypotheses checked

- H1 HELD: delta-NLL -0.104 (within +0.01), ppl -9.8%,
  top1 +1. Quality is not the blocker.
- H2 INCONCLUSIVE/noisy: ctx512 median 1.275 above the
  1.00-1.10 range but round spread 0.80-1.68 under sibling
  contention; direction positive, magnitude untrusted.
- H3 FAILED: ctx2048 median 0.666, all rounds <1, vs
  predicted 1.10-1.35 and gate >=1.02. Dequant compute
  (~6 vector ops/16 elems vs plain f32 load) outweighs the
  3.76x KV byte cut once attention dominates; s777 bytes
  ceiling does not realise with f32-domain dequant.
- H4 HELD: default + f16 gen_sha pins unchanged.
- H5 NOT MEASURED: f16 paired dropped under contention;
  no claim.

Verdict: KILL as a speed feature (gate missed at ctx2048);
keep only as opt-in capacity mode (KV footprint 3.76x below
f32, 1.88x below f16, quality-clean here) if Jo wants it —
no default change, no promotion. Speed would need integer
QK dot (quantized query / maddubs-class) so K never
dequantizes to f32, a different row.
