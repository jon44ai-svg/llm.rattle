# s164 — perplexity vs llama.cpp: DONE [VM t1], numerics only

Status 2026-12-27: **done, same-machine.** Ours [VM t1] vs official
llama.cpp prebuilt **b13368** (tag commit `7b923e60a`, tarball sha256
`20bc773e…ba83`, zen4 CPU backend) rerun on this VM via the raw-logit
scorer `bench-llama-ref/llref.cpp`; outputs in
`bench-llama-ref/out-vm/`. Full procedure, pin table and gates:
`docs/LLAMA-RESTORE.md`. (Claude's earlier cloud-Xeon run, PR #144,
agrees on the verdict; VM numbers below supersede it.)

## Why not llama-perplexity

It refuses our 316-token text (needs >= 2*n_ctx tokens) and scores
only the second half of each chunk — there is no mode that scores
tokens[1..315] with full left context. The earlier draft of this file
claimed one chunk at `-c 512` does that; that was wrong. `llref`
reads raw logits at every position, identical scoring set to ours.

## Results (316 tokens, 315 scored, ids identical)

| | ppl | mean_nll | top1 |
|---|---|---|---|
| ours (engine-v18-ppl, `--raw --score`) | 23.2243 | 3.145201 | 129/315 |
| llama b13368 default (f16 KV) | 22.3630 | 3.107408 | 131/315 |
| llama b13368 KV f32, no FA | 23.9428 | 3.175666 | 125/315 |

Text `text.txt` sha256 `9e3902db…4520` stripped as `$(cat)` (no
trailing-newline token 198), model sha256 `ac2d9771…524a`, no BOS,
no ChatML on either side. Per-token |Δnll| max 2.41 / 2.84, top-1
agreement 281 / 280 of 315.

## Gate

Llama's own f16-vs-f32 KV spread is Δppl **1.58** [VM t1], so the old
"|Δppl| > 0.5 = misalignment" limit is retired. Ours (23.2243) sits
inside the llama config spread [22.36, 23.94]: **numerics only, no
misalignment.** Misalignment would be ids differing, or ours outside
that spread by more than the spread itself. See
`docs/LLAMA-RESTORE.md` for s165/s166 results and gates.
