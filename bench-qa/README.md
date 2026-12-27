# bench-qa — 30-prompt QA suite (s205)

Static factual/math/code prompts with an expected-substring gate,
for candidate quality checks (promotion, numerics changes like
KV-f16). Supersedes the ad-hoc 8-prompt set in `perf-kvf16-gate/`
for pass-rate purposes; that gate's agreement method lives on
here as multi-engine gen-id agreement.

## Run

```sh
python3 run_qa.py                                   # v17 default binary
python3 run_qa.py --engine cand=../engine-v19-topk/engine_v19topk
python3 run_qa.py --engine v17=BIN --engine cand=BIN2   # + agreement
python3 run_qa.py --only cap-france,add-17-25       # subset
```

Defaults: greedy (`--temp 0 --seed 42 --top-k 40`), `--gen 48`,
`taskset -c 3` [VM t1], model
`~/workspace/models/Qwen3-0.6B-Q4_K_M.gguf`. Writes
`results-<label>.txt` (full answers, gen_sha per prompt, loadavg)
and prints pass rate overall + per category. Exit 0 on a
completed run — pass rate is data; exit 2 on harness error.

CI subset (s235): `python3 tools/check_qa.py` in the python job —
questions schema, scorer semantics, this baseline re-scored, and a
5-prompt stub-engine harness run; no model/compiler. The real run
above stays local.

## Scoring

`questions.json`: 30 prompts (geography 6, science 10, math 7,
history-lit 5, code 2). Pass = any `expect_any` substring
(case-insensitive) or any `expect_regex` hit (case-sensitive,
for short symbols Au/Fe/i where substring false-positives) in the
raw `text_begin..text_end` answer. No current-fact questions —
those rot and belong to `qa-bench/` with runtime injection.

Judging candidates: bit-identical stacks must agree 100% on gen
ids; numerics-changing candidates (kvf16) are judged on
pass-rate parity vs the v17 baseline below plus agreement.
A single prompt flipping is noise at n=30 — treat ±2 as parity,
investigate beyond that. Timings are not a bench (contention);
loadavg is recorded per run.

## Baseline v17 [VM t1]

**28/30 = 93.3%** (geography 5/6, science 10/10, math 7/7,
history-lit 5/5, code 1/2), greedy gen48, `results-v17.txt`.
Fails: cap-australia (answers Sydney), js-vs-ts (no "superset"
within 48 tokens; also wrongly calls JavaScript statically
typed). Full run twice: all 30 gen_sha identical across reruns
(greedy determinism check). Loadavg ~5–9 during runs —
wall time (~8–10 min for 30) is contention, not a bench.
