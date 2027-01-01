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
