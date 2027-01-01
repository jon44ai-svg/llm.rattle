# s770 Jacobi n-gram pool spike (lookahead-style, exact)

Lookahead decoding (arXiv:2402.02057): Jacobi iteration guesses a window
of future tokens, one batched pass predicts every window position in
parallel, guesses refine to a fixed point; candidate n-grams harvested
from the trajectories go into a pool, and a verification branch accepts
the pool n-gram matching the target — exact, nothing to train/download.

This spike is the offline proxy, same teacher-forced oracle setup as
s774 (prompt-lookup, KEEP code 1.160 / jsonl 1.981 / prose 1.006 kill)
and s775, so numbers are comparable. A live Jacobi pass uses the target
model's own predictions at guessed positions; offline we have no model,
so the Jacobi trajectory is simulated with an n-gram predictor over
prompt+emitted history only (never target future): seed guess = latest
continuation of the last-n context; each iteration re-predicts every
window position conditioned on the guessed prefix (latest occurrence of
the last-n tokens of history+guess-prefix, take following token);
harvest every iteration's guess into the pool. Arms, all k=3 draft
tokens, exact verify (longest pool prefix matching target + 1 bonus):

- `single`: s774 baseline, latest occurrence only (recomputed here).
- `poolP`: P distinct continuations from the most recent occurrences
  of the last-n context (P=4, 8) — pool without Jacobi refinement.
- `jacobiT`: pool = distinct guesses over T Jacobi iterations
  (T=3, 5), seeded as above — the lookahead arm.

Verify cost: batched pass over m = 1 + distinct draft-trie nodes.
Two cost models from s786 [VM t1], ctx~192: conservative
compute-adjusted c(1)=1, c(3)=1.36, c(5)=2.26 (linear between/beyond,
slope 0.45/row past m=5); optimistic VNNI-synthetic c(2)=c(3)=1.0,
c(5)=1.61, c(9)=2.55. Gate judged on conservative; optimistic shown.
Note s774's flat c=1.534 sits between them at m=4 (cons 1.81, opt 1.31),
so s774 speedups are mildly optimistic vs s786-conservative — arms here
are compared under one model, single included. Corpora identical to
s774: code continuation, structured .kanban JSONL, prose control
(bench-perplexity), prompt = first 50%, word/punct tokens. Sweep n=2,3.
Exactness asserted per run; KL=0 by construction (exact verify).
Oracle acceptance bounds live acceptance from above for pool arms;
the n-gram Jacobi proxy bounds the real model-Jacobi trajectory from
below (real predictions are stronger than n-gram lookup) — net bias
unknown, labelled as such.

## Hypotheses (pre-registered before the run)
- H1 pool acceptance: pool8 alpha (accepted/draft-token) and
  emit/draft-pass exceed single on code+jsonl at n=3 (more candidates,
  one must match longer); prose emit gain <10% (s774/s775 coverage wall).
- H2 gate, conservative cost: jacobi or pool arm est. speedup >=1.02
  on code AND jsonl at some n — but pool verify m grows (trie nodes
  ~6-12), so speedup vs single may FALL despite higher acceptance;
  prior: jsonl stays >=1.4, code in [1.00,1.20], prose <=1.01 (kill
  replicated). Keep only if a pool/jacobi arm beats single under the
  same cost model on a real corpus AND clears 1.02; else kill pool
  widening (s774 single stays the drafter), record which.
- H3 Jacobi vs pool: jacobiT emit/draft >= poolP at equal-or-smaller
  mean m (refined guesses concentrate on plausible continuations,
  smaller trie than raw occurrence pool). Falsifier: jacobi pool
  collapses to the seed (fixed point in 1 iteration) on >80% passes.
- H4 exactness: emitted == target every corpus/arm/n (asserted).
- H5 draft cost: pool+Jacobi Python loop <0.5 ms/pass [VM EPYC-9D25
  t1]; not the blocker vs a decode step.
