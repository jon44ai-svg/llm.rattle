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
