# s775 suffix-automaton drafter spike

Draft-free speculation: build a suffix automaton (SAM) over prompt+output
token history, find the longest suffix of history with an earlier
occurrence, draft the k tokens that followed that occurrence, verify
against the target. Deterministic, no draft model, no training.

Method (offline, teacher-forced oracle): corpora = bench-perplexity/corpus/*.txt
(7 public-domain texts), token = regex word/punct. Prompt = first 50% of
each text; "target" continuation = the actual remaining text (greedy-oracle
upper bound: a real model only matches corpus continuation where it would
copy/repeat, so acceptance here bounds, not equals, live acceptance).
Each pass: SAM over history, longest suffix match >= m with an occurrence
ending early enough that its k following tokens lie inside history;
draft k=3 (s671 sweet spot, verify c(3)=1.534 [VM t1]); accepted = longest
common prefix of draft vs true next tokens; pass emits accepted+1 bonus
token (exact verify semantics), or 1 token if no draft. Sweep m in 2..5.
Estimated decode speedup = tokens / sum(pass costs), cost 1.0 no-draft,
c(3)=1.534 draft pass. Draft CPU time measured [VM host t1].

Exactness: emitted stream must equal target continuation token-for-token
(verify accepts only matching prefix + target bonus token) — asserted.

## Hypotheses
- H1 acceptance: mean accepted/draft-pass at best m in [0.3, 1.2] tokens
  (alpha 0.1-0.4); prose corpora repeat phrases but rarely verbatim 3-grams.
- H2 gate: estimated speedup vs shipped decode < 1.02 keep-line at every m
  (needs E[emit|draft] >= 1.565 just to break 1.02 at c(3)=1.534, i.e.
  alpha >= ~0.19 sustained incl. no-draft passes); prior s426 longest-match
  copy study was NO-GO, SAM should not beat it materially on prose.
- H3 exactness: emitted == target for all texts/m (by construction; assert).
- H4 draft cost: SAM rebuild+query < 1ms/pass at these lengths in Python;
  incremental SAM in-engine would be far cheaper, so CPU cost is not the
  blocker — acceptance is.
- Keep/kill: keep only if est. speedup >= 1.02 (row gate); else kill for
  prose, note repetitive/agentic workloads remain untested here.

## Results [VM EPYC-9D25 t1, taskset -c 0]
`python3 suffix-s775/spike.py` — selftest OK (300 random SAM==brute-force
drafts; repetitive synthetic alpha=1.000, est. speedup 2.608, so the
mechanism works where text actually repeats). Corpus: 1110 target tokens.

| m | draft passes | alpha | emit/draft | est. speedup |
|---|---:|---:|---:|---:|
| 2 | 120 (11.2%) | 0.106 | 1.32 | 0.977 |
| 3 | 34 (3.1%) | 0.196 | 1.59 | 1.002 |
| 4 | 11 (1.0%) | 0.394 | 2.18 | 1.006 |
| 5 | 6 (0.5%) | 0.556 | 2.67 | 1.006 |

Sensitivity: latest-occurrence instead of earliest gives 0.981/0.998/
1.001/1.001 for m=2..5 — occurrence choice is not the lever. Per-text at
m=3 only tale-of-two-cities exceeds 1.02 (1.054, its famous parallel
opening); hamlet/moby-dick never draft. Draft cost ~0.21-0.30 ms/pass
(Python, full SAM rebuild each pass) — negligible vs a decode step, and
incremental SAM would be cheaper still.

Caveat: teacher-forced corpus continuation bounds acceptance only for
copy-like generation; a live model repeating its prompt (code editing,
agentic/tool text, quoted context) could accept more. That workload is
not in the existing corpora, so it is untested, not disproved.

## Hypotheses checked
- H1 alpha: held-ish — alpha 0.11-0.56 rising with m, but draft coverage
  collapses (11% -> 0.5%); emit/draft 1.32-2.67.
- H2 gate: held — best est. speedup 1.006 < 1.02 keep-line at every m.
- H3 exactness: held — emitted == target asserted all texts/m; verify
  semantics unchanged target tokens.
- H4 draft cost: held — ~0.2-0.3 ms/pass Python rebuild [VM EPYC-9D25 t1].

## Verdict: KILL (prose/general decode)
SAM drafter is exact and CPU-cheap but acceptance on existing corpora
cannot clear 1.02 at c(3)=1.534 — coverage, not alpha-at-high-m, is the
wall. Do not wire into engine. Revisit only with a repetitive/agentic
workload fixture (prompt-copy) showing draft coverage >>3% at m>=3;
s774 prompt-lookup would face the same coverage question there.
