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

## Results [simulation, paired CRN, 200k rounds x 8 seeds/scenario]
`python3 adaptk-s776/sim.py` (~70s VM host t1); full table results.txt/json.
Throughput = emitted tokens / verify cost, plain decode = 1.0.

| scenario | best fixed | oracle | adapt b=.05 | ratio vs best fixed |
|---|---:|---:|---:|---:|
| primary dwell100 a{.1,.4,.8} | k2 1.253 | 1.439 | 1.359 | **1.084 +-0.001** |
| homogeneous a=.45 | k1 1.230 | 1.230 | 1.224 | 0.995 |
| fast dwell5 | k2 1.255 | 1.441 | 1.244 | 0.991 |
| slow dwell1000 | k2 1.238 | 1.425 | 1.404 | 1.134 |
| sens draft .05/tok | k2 1.167 | 1.365 | 1.280 | 1.096 |
| sens linear c(k), k<=8 | k2 1.253 | 1.478 | 1.383 | 1.104 |
| sens milder a{.25,.45,.65} | k2 1.237 | 1.296 | 1.264 | 1.021 |

Beta sweep primary: .02->1.064, .05->1.084, .1->1.091, .2->1.085;
but homogeneous cost grows with beta (.05:-0.5%, .1:-1.8%, .2:-6.9%),
so beta=0.05 is the compromise, not the primary-scenario argmax.

### Estimator trap found (v1, kept in sim as adapt_attempt0.05)
Naive EWMA over every attempted token is BIASED DOWN under prefix
censoring — the rejecting attempt is always observed, accepts after it
are censored, E[accepts]/E[attempts] < alpha — alpha-hat collapses,
k->0, and k=0 is absorbing (no attempts, no new data): ratio 0.80
primary, i.e. speculation silently switches itself off. Fix used for
all numbers above: EWMA over the FIRST draft token only (always
attempted when k>=1, Bernoulli(alpha), unbiased) + forced k=1 probe
every 16 rounds when k=0 is chosen. Any in-engine implementation must
use an unbiased-under-censoring estimator (first-token, or per-position
conditional rates) plus a probe/exploration floor.

## Hypotheses checked
- H1 primary ratio [1.03,1.09]: HELD, 1.084 +-0.001 (beta=.05 predeclared).
- H2 homogeneous [0.99,1.005]: HELD, 0.995 — no gain without
  heterogeneity, small noise cost; sim not obviously buggy.
- H3 fast dwell5 <=1.01: HELD 0.991 (adaptive slightly WORSE than fixed
  when regimes switch faster than the estimator tracks). Slow dwell1000
  >= primary: HELD 1.134, near oracle 1.151.
- H4 oracle>=adaptive: HELD everywhere. Oracle/best-fixed <=1.12: FAILED,
  1.148 primary — pre-run arithmetic averaged per-regime ratios instead
  of aggregate tokens/cost; the headroom is larger than predicted.
- H5 analytic validation: HELD, sim vs sum(alpha^i)/c(k) within 0.05%.

## Verdict: KEEP (design, for first SD prototype) — gate cleared in sim
Adaptive k beats best fixed by 1.084x primary (>=1.02), 1.021x even under
milder heterogeneity, at -0.5% homogeneous / -0.9% fast-switch cost.
Conditions before trusting in engine: (1) alpha heterogeneity + dwell in
LIVE decode are assumed, not measured — instrument first-token acceptance
in the SD prototype and re-check dwell >> estimator time constant
(~1/beta=20 rounds); if live alpha is homogeneous, fixed k wins and this
should be switched off. (2) c(1)/c(2) are interpolated, only c(3)/c(4)
measured [VM t1 s671]; re-measure c(k) quiet before wiring thresholds.
(3) Use first-token estimator + probe floor, never attempt-EWMA (trap
above). Exactness unchanged: KL=0 for any k under exact verify.
