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

## Results [VM t1] 2026-12-28 (harness.log, results.json)

Both dump binaries check.py ALL PASS (gen_sha
`6f9867799d6f` all vnni modes, f16 `4a9dee8c4031`, Paris).
Model sha256 ac2d9771...d524a verified. Loadavg 1.82->2.98
(KL load-independent). s630 8-pos subset reproduces
exactly (0.1052 / 0.0563 / 0.0512 / 0.0445 / 0.0309),
harness trusted. Residue logits are BITWISE identical to
v20 in every arm (max logprob diff 0.0, 32/32 pos).

KL(ggml || ours), 32 pos, identical for v20 and residue:

| ggml \\ ours | f32 simd (default) | f32 exact | f16 simd |
|---|---:|---:|---:|
| default | 0.0501 | 0.0349 | 0.0305 |
| f32KV+FAoff | 0.0302 | 0.0312 | 0.0421 |

Default pairing detail: p95 0.1674, max 0.3189@pos30,
flips 4/32, top1 agree 28/32, top-20 overlap 17.78,
top4-share 0.491. f32KV+FAoff pairing: p95 0.0872,
max 0.1549@pos30, flips 6/32, top20 18.19.
Direct residue||v20 and v20||residue: KL 0.0 all arms
(f32 simd/exact, f16 simd), flips 0, top20 20.00.
KL(f32||f16) simd 0.0631, max 0.5712@pos30, flips 5/32
(s639 reproduced exactly), both engines.
KL(exact||simd) f32 0.0257, flips 4/32.

Attn-exact pricing [VM t1 contended, paired AB/BA x3,
attn-price*.log]: exact/simd median pp 0.584 / decode
0.467; w/simd median pp 0.737 / decode 0.733. Ratios
noisy under steal (load 2.8-3.8) but cost is tens of
percent, not single-digit: no cheap exact-order default
today. KL gain for that cost: -30% vs ggml-default
(0.0501->0.0349), but vs ggml f32KV+FAoff exact is
slightly WORSE on 32 pos (0.0312 vs simd 0.0302; the
s630 8-pos exact advantage 0.0309 vs 0.0445 does not
survive widening). Recommendation: do NOT flip attn
default; exact/w buys ggml-default-matching at ~0.5-0.7x
speed and no gain vs the apples-to-apples pairing.
Jon's call, not bundled.

## Hypotheses checked

| # | predicted | measured [VM t1] | verdict | what it changes |
|---|---|---|---|---|
| H1 | residue-v20 KL <=1e-6, diff <=1e-5, flips 0 | KL 0.0, max diff 0.0, flips 0, all arms | held (bitwise) | parity is exact, not approximate |
| H2 | KL vs ggml-default 0.03-0.08 both, delta <=0.001, top20 16.5-18.5, flips <=6 | 0.0501 both, delta 0.0, top20 17.78, flips 4 | held | s430 0.0498/17.78 reproduced on v20/residue |
| H3 | exact cuts KL 30-60%; f32KV+FAoff+exact lowest <=0.03 | -30% vs default (0.0349); f32KV+FAoff exact 0.0312 > simd 0.0302 | held / failed | exact advantage is ggml-default-specific; widened corpus kills best-pair claim |
| H4 | f16 KL 0.03-0.10, flips 3-8, delta <=0.005 | 0.0631, flips 5, delta 0.0 | held | s639 cost stands, identical both engines |
| H5 | gen_sha pin + Paris both | ALL PASS both | held | harness trusted |
| H6 | exact/simd dec 0.90-1.00 | median 0.467 contended | failed | exact-order attn is expensive, not minority-share |
| H7 | w/simd dec 0.90-1.00 | median 0.733 contended | failed | scalar QK dot itself is the cost |

## Verdict: PASS

Pre-registered line: (a) direct KL 0.0 <= 1e-6, flips 0;
(b) residue vs ggml both pairings delta 0.0 <= +0.001;
(c) flips/top20 identical; (d) pin held. **KL parity
PASS — residue is promotion-ready on quality** (with
s648 speed/identity PASS). Promotion is Jon's decision;
attn-default flip recommended against (above); f16-KV
cost 0.0631 named, no default change made.

## Attn-exact speed pricing hypotheses

Written after KL results, before the pricing bench (separate
experiment; KL hypotheses above untouched). Residue binary,
pp128/gen128 ids, AB/BA x3 interleaved [VM t1 contended,
paired ratios only], `--attn simd` vs `--attn exact`,
default kv/vnni. Note exact changes gen_sha by design
(numerics), so identity gate is Paris + KL table above.

- H6 [VM t1]: exact/simd paired decode ratio 0.90-1.00,
  pp ratio 0.95-1.00. Why: exact QK dot is scalar-order
  but attention is a minority share at ctx<=256 (profile
  s673: decode TU body 86.2%); cost should be single-digit
  percent, not 2x.
- H7 [VM t1]: `--attn w` (bitwise == exact in s630) paired
  vs simd decode ratio 0.90-1.00. Why: w keeps SIMD
  weighted-V, only QK dot order exact; if w is also slow,
  the scalar QK dot itself is the cost and no cheap
  exact-order default exists today.
