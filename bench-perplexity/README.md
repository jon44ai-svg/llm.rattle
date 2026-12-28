# bench-perplexity — s83 perplexity sanity on fixed text

Fixed text: Gettysburg Address (1863, public domain),
`text.txt` sha256 `9e3902db…4520`, 316 tokens via the in-engine
tokenizer, raw (no ChatML/system; model has no BOS). Teacher-
forced NLL with `../engine-v18-ppl` `--score`, model
Qwen3-0.6B-Q4_K_M.gguf sha256 `ac2d9771…524a`. `run.sh`
reproduces; per-token lines in `result.txt`.

## Result [VM t1] 2026-12-27

```
ppl tokens_scored=315 mean_nll=3.145201 ppl=23.2243 top1=129/315
```

Top-1 next-token accuracy 41.0%. Cold start included: pos0
NLL 16.66 (no context), first-10 mean NLL 6.05; excluding the
first 10 scored tokens ppl = 21.12. Independent Python
recompute from the `score` lines in `result.txt` matches
mean/ppl/top1 exactly.

Sanity read: ppl ~23 for a 0.6B Q4_K_M on 19th-century oratory
with zero warmup context is plausible (not a wikitext number;
no ggml/llama-perplexity cross-check on this VM — that remains
the open comparison if someone wants the delta vs ggml on the
same text/tokenization). Scoring runs the decode path per
token (37.7 s wall under sibling contention [VM t1]); it is a
correctness sanity, not a speed bench.

## Larger corpus gate — s204 [VM t1] 2026-12-27

Extends the s83/s188 single-text gate (315 scored tokens) to
8 fixed public-domain texts, 2,605 scored tokens: Gettysburg
+ `corpus/` (Alice, Constitution, Declaration, Hamlet
soliloquy, Moby-Dick, Pride and Prejudice, Tale of Two
Cities openings; transcriptions as committed, sha256 per
text in `corpus_result.txt`). `corpus_gate.py` scores each
text separately, raw teacher-forced, v17 (`engine-v18-ppl`)
vs KV-f16 (`archive/perf-kvf16-gate/engine_kvf16ppl`), sequential
`taskset -c 3` [VM t1]; model sha256 `ac2d9771…524a`.
Gettysburg reproduced s83/s188 exactly (23.2243 / 21.9530),
anchoring the run. Per-run logs in `corpus_logs/`.

| text | n | v17 ppl | kvf16 ppl | delta NLL |
|---|---:|---:|---:|---:|
| gettysburg | 315 | 23.2243 | 21.9530 | -0.0563 |
| alice | 318 | 34.2368 | 34.4681 | +0.0067 |
| constitution | 257 | 11.1981 | 11.3441 | +0.0130 |
| declaration | 321 | 18.5008 | 18.4450 | -0.0030 |
| hamlet | 356 | 42.5315 | 42.2574 | -0.0065 |
| moby-dick | 327 | 92.6970 | 88.9573 | -0.0412 |
| pride-and-prejudice | 371 | 24.5598 | 24.1213 | -0.0180 |
| tale-of-two-cities | 340 | 35.3582 | 35.2818 | -0.0022 |
| **aggregate** | **2605** | **30.3212** | **29.9003** | **-0.0140** |

Aggregate mean NLL 3.411848 -> 3.397868, ppl ratio 0.9861,
top1 967/2605 -> 970/2605, teacher-forced top1 agreement
2335/2605 (89.6%). Per-token dNLL median -0.0002, mean
|dNLL| 0.2332, sd 0.3931, max 4.7105, 13.6% move >0.5,
signs 1338/1266. **Not an improvement claim** (same caveat
as s188): perturbation is per-token large, roughly unbiased;
mean delta is ~1.8 naive SE (0.0077, understated under
autocorrelation) and 6/8 texts move negative, 2 positive.
What the larger corpus does establish: no measurable KV-f16
degradation at 8.3x the s188 sample — a true +0.01-NLL
regression would now be ~1.3 naive SE against the observed
sign, vs undetectable at n=315. Still not a wikitext number
and no ggml cross-check (s164 blocked).

## Combine-strict spot s268 [VM t1] 2026-12-27

`engine-v19-full-combine-strict --score` on Gettysburg
(`text.txt`), taskset -c 3: `--kv f32` ppl **23.2243**
(mean_nll 3.145201, top1 129/315), score+ppl lines
byte-identical to s83 `result.txt`; `--kv f16` ppl
**21.9530** (mean_nll 3.088904, top1 127/315), matching
s188/s247 exactly (not an improvement claim). Full 8-text
corpus rerun not done — spot gate only; identity follows
from the exact f32 lines + pinned f16 summary.

## Optstrict-kvguard corpus spot s291 [VM t1] 2026-12-27

`engine-v19-optstrict-kvguard --score`, taskset -c 3, two
corpus texts x both KV modes; score+ppl lines byte-identical
to s204 corpus_logs in all 4 runs: Gettysburg f32 ppl
23.2243 / f16 21.9530 (316 lines each), Alice f32 34.2368 /
f16 34.4681 (319 lines each; f16 not an improvement claim).
Spot gate only, full 8-text rerun not done; identity follows
from exact lines.

## Shapepolicy corpus spot s316 — hypotheses (before run)

`engine-v19-shapepolicy --score`, taskset -c 3 [VM t1],
Gettysburg + Alice x both KV modes. H: score+ppl lines
byte-identical to s204 corpus_logs in all 4 runs
(Gettysburg 23.2243/21.9530, Alice 34.2368/34.4681;
f16 not an improvement claim) — load-time-only change.

Result s316 [VM t1]: all 4 runs byte-identical to s204
corpus_logs (Gettysburg 316 lines, Alice 319 lines,
both modes; ppl as predicted). Hypothesis held. Spot
gate only, full 8-text rerun not done.

## Kvauto corpus spot s327 — hypotheses (before run)

`engine-v19-kvauto --score`, taskset -c 3 [VM t1],
Gettysburg + Alice x `--kv f32|f16` (plus auto spot:
cap <<4096 resolves f32). H: score+ppl lines
byte-identical to s204 corpus_logs in all runs
(Gettysburg 23.2243/21.9530, Alice 34.2368/34.4681;
f16 not an improvement claim) — resolution-only change.

Result s327 [VM t1]: all 6 runs (f32/f16/auto x2 texts)
score+ppl lines byte-identical to s204 corpus_logs
(Gettysburg 316 lines, Alice 319 lines; auto banner
`kv=f32 kv_auto=cap317<T4096` / `cap320<T4096`, ppl as
predicted). Hypothesis held. Spot gate only, full
8-text rerun not done.

## Final candidate kvauto s351 — hypotheses (before run)

Fresh `engine-v19-kvauto --score`, taskset -c 3 [VM t1],
Gettysburg + Alice x `--kv f32|f16|auto`. H: score+ppl lines
byte-identical to s204 corpus_logs in all 6 runs (23.2243/
21.9530, 34.2368/34.4681; f16 not an improvement claim),
auto resolves f32 (cap <<4096) — deterministic rerun of s327
on final tree. Spot gate only.

Result s351 [VM t1]: all 6 runs score+ppl lines
byte-identical to s204 corpus_logs (Gettysburg 316 lines,
Alice 319 lines; auto banner `kv=f32 kv_auto=cap317<T4096`
/ `cap320<T4096`, ppl as predicted). Hypothesis held.
Spot gate only, full 8-text rerun not done.
