# s776 adaptive draft length k from rolling acceptance (simulation spike)

Question: does adapting speculative-decoding draft length k from a rolling
acceptance estimate beat the BEST fixed k by >=1.02x (row gate), or kill?
No SD prototype exists in-engine yet (s774/s775 drafters are offline spikes),
so this is an exact-semantics Monte Carlo simulation, not an engine bench.
Ref: PEARL arXiv:2408.11850 (adaptive draft length).

## Model (declared, anchored to measured costs)
- Verify pass cost c(k) in units of one plain decode step [VM t1, s671]:
  c(0)=1.0, c(3)=1.534 measured, c(4)=3.537 measured (cliff; gate was
  <=2.2 FAIL). c(1)=1.178, c(2)=1.356 linear interpolation 1.0->1.534
  (ASSUMPTION, unmeasured). k>=4 included only to confirm never chosen.
  Draft cost ~0 (s774/s775 lookup drafters, <0.3ms/pass Python); sensitivity
  adds 0.05/token draft cost and a no-cliff linear c(k)=1+0.178k, k<=8.
- Per round: draft k, each draft token accepted w.p. alpha (regime value),
  emit accepted-prefix + 1 bonus/correction token. E[emit|k,alpha] =
  sum_{i=0..k} alpha^i exactly; throughput = E[emit]/c(k).
- Exactness/KL: k only changes how many tokens are proposed; exact verify
  (greedy match / rejection sampling) emits target-distribution tokens for
  any k, so KL=0 by construction, same as s774/s775. This sim models
  acceptance/cost only, it cannot break exactness.
- Alpha regimes (the whole question is heterogeneity): primary = Markov
  regimes alpha in {0.1, 0.4, 0.8}, equal stationary share, mean dwell
  100 rounds. Controls: homogeneous alpha=0.45; fast dwell=5; slow
  dwell=1000. Regime clock is per-round (declared approx; per-token clock
  would need policy-dependent paths and lose paired comparison).
- Policies, all on identical regime paths + acceptance uniforms (paired,
  common random numbers), 400k rounds x 8 seeds per scenario:
  fixed k=0..4 (best fixed = oracle-chosen after seeing results, generous
  to fixed); adaptive EWMA alpha-hat (per attempted token, unbiased under
  prefix censoring) choosing argmax_k E[emit|k,alpha-hat]/c(k), tie->small
  k, primary beta=0.05 predeclared, beta sweep {0.02,0.1,0.2} sensitivity;
  oracle adaptive (knows true regime alpha) = upper bound for any estimator.

## Hypotheses (before run)
- H1 primary heterogeneous dwell=100: adaptive(beta=0.05) / best-fixed
  throughput ratio in [1.03, 1.09] — oracle arithmetic gives ~1.09
  (k=0/1/3 optimal at alpha=0.1/0.4/0.8 vs one compromise k), estimator
  lag at dwell=100 eats part, not all. Gate >=1.02 genuinely in doubt
  only if lag/noise is worse than modelled.
- H2 homogeneous alpha=0.45 control: adaptive/best-fixed in [0.99, 1.005]
  — no heterogeneity, no gain; estimation noise costs a little. If H2
  shows >=1.02 the sim is buggy (nothing to adapt to).
- H3 fast dwell=5: ratio <=1.01 (estimator cannot track; near-fixed
  behaviour). Slow dwell=1000: ratio >= primary, approaching oracle.
- H4 oracle >= adaptive in every scenario; oracle/best-fixed in primary
  <=1.12 (bounds what any rolling estimator could ever win here).
- H5 validation: homogeneous fixed-k simulated throughput matches analytic
  sum(alpha^i)/c(k) within Monte Carlo error (<0.5% at 3.2M rounds).
- Keep/kill: KEEP adaptive-k design (wire into first SD prototype) only if
  primary ratio >=1.02 with seed-level 95% CI excluding 1.02... (CI lower
  bound >=1.02 not required; point >=1.02 and CI excluding 1.0). Else KILL:
  ship fixed k at prototype time, revisit only if live alpha heterogeneity
  is measured larger than modelled here.
