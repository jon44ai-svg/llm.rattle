# quality-kl-residue-s685 — KL parity gate, residue vs v20 [VM t1]

Jon 2026-12-28 21:21 IST: "Wait for KL parity before
promoting" engine-v20-residue. No promotion, no default
flips in this row; evidence + verdict for Jon's decision.
Residue already passed s648 speed/identity gate [GH Actions
t1] (pp 1.0446 / decode 1.0182 paired, gen_sha exact).

Method = s630/s639 harness shape, widened to all 32 alice
positions 16..47 (s639 corpus; s630 8-pos subset reported
for comparability): exact full-vocab KL both directions,
top1 agreement, top-20 overlap, top4-share (DEAD-ENDS #30:
mean + top4 + flips, never trimmed). Ours: full-logits
`--score` dump transform (anchor-asserted) applied to
copies of shipped `engine-v20-vnni` and candidate
`engine-v20-residue` (shipped/candidate sources untouched),
arms by flag: kv f32/f16 x attn simd (shipped default) /
exact, `--vnni auto` (shipped default). ggml: pinned
b13368 llama-server `-t 1`, default and f32-KV+FA-off
(s630 apples-to-apples pairing). Model cached
Qwen3-0.6B-Q4_K_M.gguf sha256 ac2d9771... (verified in
harness log). Token-id alignment gate: ggml ids file from
archive/quality-kl (s430/s630). gen_sha gate pp128/gen128
`6f9867799d6f` on both dump binaries (dump is score-only).
All [VM t1], taskset -c 3; KL is load-independent, loadavg
recorded. Raw ours_*.log (~49 MB/arm) not committed;
harness.py regenerates. Deviations from s630: 32 pos not 8
(s639 widening), vnni auto not off (shipped default; s630
H3 proved auto==off bitwise), residue arm added.

## Hypotheses

Written before any s685 build/run (CLAUDE rule 12).

- H1 parity identity [VM t1]: residue vs v20 direct
  KL(f32 simd) mean over 32 pos <= 1e-6 nats and max
  |logprob diff| <= 1e-5, top1 agreement 32/32. Why:
  residue = prefilldiet+decodeglue, identity-exact by
  construction, gen_sha `6f9867799d6f` equal every
  shape/round in s648; score path should be bitwise or
  near. Falsified by mean KL > 1e-4.
- H2 vs ggml ranges [VM t1]: KL(ggml-default || ours f32
  simd) mean 32-pos in 0.03-0.08 for BOTH v20 and
  residue, |residue - v20| <= 0.001; top-20 overlap
  16.5-18.5/20, top1 flips <= 6/32. Why: s430 mean
  0.0498 (kvauto, 32 pos), s630 8-pos subset 0.1052
  outlier-heavy; v20/residue numerics == kvauto at
  gen_sha level.
- H3 attn-exact delta [VM t1]: attn exact cuts
  KL(ggml-default || ours) by 30-60% vs simd for both
  engines (s630: -46% on 8 pos), and KL(ggml
  f32KV+FAoff || ours exact) is the lowest pairing,
  mean 32-pos <= 0.03. Why: SIMD QK dot reorder is a
  root half (s630); residue does not touch attn order.
- H4 f16-KV cost [VM t1]: KL(f32 || f16) simd mean
  0.03-0.10, flips 3-8/32, both engines, residue-v20
  delta <= 0.005. Why: s639 measured 0.0631 / 5 flips
  on decode2; same KV path in v20/residue.
- H5 pin [VM t1]: both dump binaries pp128/gen128
  gen_sha == `6f9867799d6f`, Paris correct. Else harness
  suspect, no verdict.

## Promotion parity pass line (pre-registered)

PASS iff all: (a) H1 holds (residue-v20 direct KL mean
<= 1e-6, flips 0); (b) residue KL vs ggml-default and
vs ggml f32KV+FAoff each within +0.001 nats of v20's
(no worse than shipped); (c) residue top1 flips and
top-20 overlap vs ggml no worse than v20 by >1 flip /
>0.25 overlap; (d) H5 pin holds. Attn-exact default flip
is priced separately (KL gain here; speed cost measured
only if a paired bench fits the slot, else stated
unpriced) and is Jon's decision, NOT bundled into the
residue verdict. f16-KV cost reported, no default change.

## Results

Pending run.
