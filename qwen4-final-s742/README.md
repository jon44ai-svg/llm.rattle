# Qwen4 final pod tooling (s742)

C4 + final-pod prep only in this wave; the pod itself is
dispatched separately (workflow `runpod-final.yml`, manual).
Jon cap: **$1.00 total, refuse hourly >$0.70, cpu3g-16
EU-RO-1, wrap-up $0.80/75 min**, one pod, terminate-don't-stop,
deletion verified. Hypotheses (bench + eval) pre-registered in
`docs/qwen4-tier-c-waves.md` before any pod.

- `pod_final.py` — pod-side sequence: download+sha model →
  build candidate+ggml → Paris sanity candidate (gen ids exact
  vs session 2, else flagged suspect) → tokenize/freeze MMLU
  prompts via ggml server → stop server → candidate
  `--score-batch` adaptive n∈{100,75,50} by first-3 projection
  with hard stop → ggml MMLU paired set → paired pp128/tg32 ×5
  interleaved t8+t1 + tg128 anchor round 1 (candidate
  `--bench-stdin` units interleaved with llama-bench, order
  alternating by round) → metrics. Evidence incremental:
  `results.json` per step, `scores.jsonl`/`ggml_scores.jsonl`
  append+fsync per question, `prompts.jsonl`/`subset.json`/
  `metrics.json` in the fetched artifact.
- `mmlu_subset.py` — frozen subset: TIGER-Lab/MMLU-Pro rev
  `b189ec765aa7ed75c8acfea42df31fdae71f97be`, parquet sha256
  pinned, eligibility (10 options, answer 0–9, nonempty,
  chars ≤1500, tokenized ≤512 replace-next), allocation n=100,
  hash sort `mmlu-pro-qwen4-v1|20270101|qid`, smooth weighted
  round-robin nested prefixes, exact prompt, apply-template
  thinking-off + `Answer:`, letter ids asserted detokenizing
  `" A".." J"`, suffix `[15666, 25]` asserted.
- `mmlu_metrics.py` — paired accuracy diff, discordant b/c,
  McNemar exact, Wilson CIs, agreement/kappa, letter KL,
  per-category counts only, non-comparability statement
  (subset + letter-logit + no CoT ≠ published MMLU-Pro).
- `test_mmlu.py` — synthetic unit tests (CI python job).

Squeeze order if time runs short: tg128 anchor, t1 speed
units, bench rounds 5→3, MMLU n 100→75→50 (paired set shrinks
for both). Never squeezed: Paris sanity, deletion
verification, evidence fetch reserve.
