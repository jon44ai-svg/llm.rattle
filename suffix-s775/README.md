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
