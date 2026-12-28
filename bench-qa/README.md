# bench-qa — 30-prompt QA suite (s205)

Static factual/math/code prompts with an expected-substring gate,
for candidate quality checks (promotion, numerics changes like
KV-f16). Supersedes the ad-hoc 8-prompt set in `archive/perf-kvf16-gate/`
for pass-rate purposes; that gate's agreement method lives on
here as multi-engine gen-id agreement.

## Run

```sh
python3 run_qa.py                                   # v17 default binary
python3 run_qa.py --engine cand=../archive/engine-v19-topk/engine_v19topk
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

## Candidates s223 [VM t1]

One multi-engine run 2026-12-27 (greedy gen48, loadavg ~1.5–7.9,
contention; timings not a bench). Binaries built unproved -O3
pinned compiler to /tmp: v19-topk 755,944 B zero simplify;
kvf16 (`engine-v18-kvf16`) 760,120 B, 1 known simplify note
(`attn_head_prefill_simd`, s149). v17 rerun in same session
reproduced baseline.

| engine | pass | gen-id agree vs v17 | exact answers |
|---|---|---|---|
| v17 (rerun) | 28/30 = 93.3% | — | — |
| v19-topk | 28/30 = 93.3% | 707/707 = 100% | 30/30 |
| kvf16 | 27/30 = 90.0% | 565/694 = 81.4% | 22/30 |

- v19-topk: all 30 gen_sha identical to v17 — bit-identical
  stack confirmed on QA prompts; same 2 fails (cap-australia,
  js-vs-ts). `results-v19topk.txt`.
- kvf16: numerics-changing, judged on parity: −1 prompt is
  inside the ±2 parity band. Extra fail largest-ocean flips
  Pacific→Atlantic; cap-australia/js-vs-ts fail as in v17.
  Geography 4/6, all other categories at baseline.
  `results-kvf16.txt`. Consistent with s188/s204 gates (no
  measurable degradation); single-prompt flip is noise at n=30,
  not a quality claim either way.

## Candidate combine-strict s267 [VM t1]

`engine-v19-full-combine-strict` (default `--kv f32`), built
unproved -O3 pinned compiler to /tmp (865,920 B, 1 known
simplify note), multi-engine run vs fresh v17 build
2026-12-27, greedy gen48, loadavg ~1.8–2.4 (timings not a
bench): **28/30 = 93.3%**, gen-id agreement **707/707 =
100%**, exact answers 30/30, same 2 fails (cap-australia,
js-vs-ts). `results-combine.txt`. Bit-identical stack
confirmed on QA prompts.

## Candidate optstrict-kvguard s292 [VM t1]

`engine-v19-optstrict-kvguard` (default `--kv f32`), built
unproved -O3 pinned compiler to /tmp (871,216 B, 1 known
simplify note), greedy gen48, loadavg_start ~1.63 (timings
not a bench): **28/30 = 93.3%**, all 30 gen_sha + answers
identical to committed v17 baseline (707 generated tokens),
same 2 fails (cap-australia, js-vs-ts).
`results-optstrict.txt`. Bit-identical on QA prompts.

## Candidate shapepolicy s315 — hypotheses (before run)

`engine-v19-shapepolicy` default `--kv f32`, greedy gen48
[VM t1]. H: **28/30**, all 30 gen_sha + answers identical
to v17 baseline (707 tokens), same 2 fails
(cap-australia, js-vs-ts) — s299 is load-time-only, real
model ne0 1024/3072 passes policy, pp128 pin already
exact. Timings not a bench.

Result s315 [VM t1]: **28/30 = 93.3%** (geography 5/6,
science 10/10, math 7/7, history-lit 5/5, code 1/2),
all 30 gen_sha + answers identical to v17 baseline
(707 tokens), same 2 fails. `results-shapepolicy.txt`.
Hypothesis held; bit-identical on QA prompts.

## Candidate kvauto s326 — hypotheses (before run)

`engine-v19-kvauto` default `--kv f32` (QA cap <<4096, so
auto would also resolve f32), greedy gen48 [VM t1]. H:
**28/30**, all 30 gen_sha + answers identical to v17
baseline (707 tokens), same 2 fails (cap-australia,
js-vs-ts) — s314 is resolution-only, default unchanged,
pp128 pin already exact. Timings not a bench.

Result s326 [VM t1]: **28/30 = 93.3%** (geography 5/6,
science 10/10, math 7/7, history-lit 5/5, code 1/2),
all 30 gen_sha + answers identical to v17 baseline
(707 tokens), same 2 fails, loadavg_start ~1.59.
`results-kvauto.txt`. Hypothesis held; bit-identical
on QA prompts.

## Final candidate kvauto s350 — hypotheses (before run)

Fresh build of `engine-v19-kvauto` (post-quiet s332, no source
change since s326), default `--kv f32`, greedy gen48 [VM t1].
H: **28/30**, all 30 gen_sha + answers identical to v17
baseline (707 tokens), same 2 fails — deterministic rerun of
s326 on final tree. Timings not a bench.

Result s350 [VM t1]: **28/30 = 93.3%** (geography 5/6,
science 10/10, math 7/7, history-lit 5/5, code 1/2),
all 30 gen_sha + answers identical to v17 baseline
(707 tokens), same 2 fails, loadavg_start ~1.34.
`results-final.txt`. Hypothesis held; final candidate
bit-identical on QA prompts.

## Final2 kvauto --kv auto s365 — hypotheses (before run)

`engine-v19-kvauto` with explicit `--kv auto --load-threads 1`
(new `run_qa.py --extra`), greedy gen48 [VM t1]. s326/s350 ran
default `--kv f32`; this exercises the auto resolution path on
QA prompts (cap <<4096, so auto must resolve f32). H: **28/30**,
all 30 gen_sha + answers identical to v17 baseline (707
tokens), same 2 fails (cap-australia, js-vs-ts). Timings not
a bench.

Result s365 [VM t1]: **28/30 = 93.3%**, all 30 gen_sha
identical to v17 baseline (707 tokens), same 2 fails,
loadavg_start ~2.43 (timings not a bench).
`results-final2.txt`. Hypothesis held; `--kv auto`
resolution path bit-identical on QA prompts.
