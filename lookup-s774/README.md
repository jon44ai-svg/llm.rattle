# s774 prompt-lookup drafter spike (code/repetitive target)

Prompt-lookup decoding (PLD, cf. REST arXiv:2311.08252): take the last n
generated tokens, find their most recent earlier occurrence in
prompt+generated history, draft the k=3 tokens that followed it, verify
against the target (accept longest matching prefix + 1 bonus token).
Zero training, no draft model, deterministic.

Why retest after s775: s775 SAM drafter was KILLED for prose — best est.
1.006 < 1.02 keep-line, draft coverage collapsed to 3.1% at m=3 on
bench-perplexity prose (suffix-s775/README.md, jewel/night-s775-suffix).
SAM longest-match coverage upper-bounds PLD fixed-n coverage on the same
corpus, so PLD cannot win on prose; the open question s775 named is the
repetitive/prompt-copy workload. This spike targets exactly that:
(1) code continuation (repo Python sources, prompt = first 50%),
(2) structured repetitive text (.kanban/items.jsonl, prompt = first 50%),
(3) prompt-copy edit fixture (prompt = code chunk; target = same chunk
with the most frequent identifier renamed + numeric literals bumped —
models "rewrite this code with X renamed", the PLD paper's winning
workload; synthetic, labelled as such, edit fraction reported),
(4) prose control (bench-perplexity corpus, replication of s775 kill).
Teacher-forced oracle target as in s775: acceptance is an upper bound on
live acceptance (real model matches continuation only where it copies).
Token = regex word/punct (prose lowercased as s775; code case-sensitive).
Cost model c(3)=1.534 [VM t1] (s671; c(4)=3.537 FAIL, k=3 sweet spot).
Est. speedup = tokens / sum(pass costs), 1.0 no-draft / 1.534 draft pass.
Sweep n in 2..5. Draft lookup = incremental ngram->latest-position dict.

Exactness: emitted stream must equal target token-for-token (verify
accepts only matching prefix + target bonus token) — asserted per run.
KL = 0 by construction under exact verify (same semantics as s775).

## Hypotheses
- H1 prose control: est. speedup <= 1.01 at every n [VM EPYC-9D25 t1
  cost model] — replicates s775 kill; PLD coverage >= SAM but alpha lower.
- H2 code continuation: draft coverage >= 15% at n=3 (boilerplate,
  repeated identifiers/keywords) and est. speedup in [0.99, 1.12];
  keep-line 1.02 is genuinely in doubt — alpha is the risk.
- H3 structured JSONL: est. speedup >= 1.10 at best n (keys/schema repeat
  every line; agentic/tool-output-like).
- H4 prompt-copy edit: est. speedup >= 1.40, coverage >= 50%, alpha
  >= 0.6 at n=3 (long verbatim runs between edits).
- H5 exactness: emitted == target for every corpus/n (asserted).
- H6 draft cost: incremental dict lookup < 0.05 ms/pass in Python
  [VM host t1]; CPU cost is not the blocker, acceptance/coverage is.
- Keep/kill: keep (>=1.02) only if a REAL target corpus (code or
  structured) clears 1.02 at some n; prompt-copy fixture alone passing
  = conditional keep for prompt-copy workloads only, not general decode.
  Else kill, joining s775.

## Results [VM EPYC-9D25 t1, taskset -c 0]
`python3 lookup-s774/spike.py` — selftest OK (300 incremental-index ==
brute-force latest-match, exactness asserted every run; repetitive
synthetic alpha=1.000, est. 2.608). Copy fixture: 5 chunks x 2000
tokens, edit fraction 0.029.

| corpus | n=2 | n=3 | n=4 | n=5 | cover@best | alpha@best |
|---|---:|---:|---:|---:|---:|---:|
| prose-control (1110 tgt) | 0.985 | 1.003 | 1.006 | 1.006 | 1.0% | 0.394 |
| code-continuation (28501 tgt) | 1.148 | **1.160** | 1.138 | 1.105 | 27.6% | 0.400 |
| structured-jsonl (89047 tgt) | 1.904 | 1.951 | **1.981** | 1.977 | 63.7% | 0.866 |
| prompt-copy-edit (10000 tgt) | 1.622 | 1.913 | 1.979 | **1.997** | 67.8% | 0.846 |

Draft+loop cost 0.001-0.006 ms/pass in Python — negligible vs decode step.
Break-even margin (coverage held fixed): code n=3 stays >=1.02 until
live alpha falls 0.400 -> 0.206 (~half the oracle alpha); structured
n=4 until 0.866 -> 0.192; copy n=4 until 0.787 -> 0.190. Prose n=3
would need alpha 0.404 vs measured 0.212 — kill replicated.

Caveats: teacher-forced oracle = upper bound; live acceptance depends on
the model actually repeating/copying (code boilerplate, schema, prompt
copy — exactly the target workloads, but unmeasured live). Word/punct
tokens, not BPE: BPE n=3 spans more text, coverage/alpha will shift.
No engine wiring in this spike.

## Hypotheses checked
- H1 prose <=1.01: held — max 1.006, identical to s775 SAM best.
- H2 code cover>=15%@n3, est in [0.99,1.12]: cover held (27.6%);
  est FAILED high — 1.160 above range (alpha 0.400 stronger than prior).
- H3 structured >=1.10: held, far above — 1.981 at n=4.
- H4 copy >=1.40/cover>=50%/alpha>=0.6: held — 1.913-1.997.
- H5 exactness: held — asserted all corpora/n; KL=0 by construction.
- H6 draft cost <0.05ms/pass: held — <=0.006 ms/pass Python total loop.

## Verdict: KEEP (code/repetitive/prompt-copy only; prose stays killed)
Real target corpora clear the 1.02 gate with margin: code 1.160,
structured 1.981 — not fixture-only. Next step (separate row, not this
spike): wire PLD (n=3, k=3) behind a flag in shipped engine, measure
LIVE alpha + paired decode [VM host t1] on a code-edit prompt; gate
live >=1.02 before any default. Do not enable for general prose decode.
