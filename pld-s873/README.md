# s873 adaptive-k PLD, first-token EWMA (s776 design, live)

Copy of pld-s865 only (shipped engine-v20-residue + `--pld
on|off` default off, n=3 lookup); no shipped-engine edit, no
promotion/default change (Jo's call). Add `--pld-k
1|2|3|adapt` (default 3 = s862/s865 behaviour).

Why: s865 fixed k2 code 0.9739/off, k3 0.9412 (alpha .480/
.324, cover 24.3%, emit/round 1.233, m3/m1~1.82, m4/m1~1.97
[VM EPYC-9D25 t1]); jsonl k3 1.6909 (alpha .906). Neither
fixed k fixes code; s865 verdict named adaptive-k (s776) /
cheaper verify as the lever. s776 sim: first-token EWMA
beta=.05 + probe beats best fixed 1.084x heterogeneous,
0.995 homogeneous; attempt-EWMA is biased under prefix
censoring and collapses to k=0 (never use).

## Controller (predeclared, s776-faithful)
- alpha-hat init 0.45, beta=0.05, updated ONLY on draft
  rounds with k>=1 from FIRST draft token outcome
  (j>=1): a += .05*((j>=1)-a). Unbiased under censoring.
- Each draft opportunity (n=3 match with 3 following tokens
  in hist, as k3 search; chosen k truncates the draft):
  k in {0,1,2,3} argmax E[emit]/c(k), E=sum_{i=0..k} a^i,
  tie -> smaller k. Costs c = verify m=1+k relative to m1:
  [1.00, 1.45, 1.82, 1.97]. c(2)/c(3) are s865-measured
  m3/m1, m4/m1; c(1)=1.45 (m2) is an ASSUMPTION
  (interpolation, unmeasured; fixed-k1 arm measures it).
  Note s776 costs [1,1.178,1.356,1.534] (s671) are NOT used:
  live PLD verify is far costlier, thresholds must match it.
  Implied choice: a<~0.45 -> k0, ~0.5 -> k1, ~0.6 -> k1/k3,
  >=0.7 -> k3 (k2 almost never argmax at these costs).
- Probe: chosen k=0 forces k=1 every 16th draft opportunity
  (s776 probe, opportunity clock declared; else k=0 absorbing).
- Stats: k histogram, alpha-hat final, first-token rate,
  per-m ms. Exact verify unchanged: only target argmax
  tokens emitted, any k, KL=0 iff ids equal.

## Hypotheses (pre-registered before build/bench)
Paired interleaved rotating order off/k1/k2/k3/adapt,
ROUNDS=6, code=lookup-s774/spike.py[:1200],
jsonl=.kanban/items.jsonl[:1200] (s862/s865 prompts),
gen128 greedy raw continuation, [VM t1 taskset -c 3],
flock-serialized, ids asserted equal all arms every round.
Gate: PASS iff code adapt/off paired median >=1.02 OR code
adapt/best-fixed(k1,k2,k3) paired median >=1.02; exactness
hard gate regardless. Else CHECKPOINT (flag stays default
off, no promotion).

- H1 exactness: ids adapt==k1==k2==k3==off code+jsonl every
  round; pp128/gen128 gen_sha 6f9867799d6f all arms; Paris
  all arms. Default `--pld on` replicates s865 k3 stats
  (code rounds=103 accepted=24; jsonl 40/87).
- H2 code adapt/off median in [0.97,1.08], gate 1.02 in
  doubt: only ~25 draft rounds/gen128, beta=.05 moves
  alpha-hat little from 0.45, so adapt mostly probes/k1
  early; k1 verify m2 cheaper than m3 is the only new win.
  adapt/best-fixed in [0.99,1.06].
- H3 code fixed k1/off in [0.98,1.10] iff m2/m1<=1.5 and
  first-token alpha1>=0.65 (alpha1 in [0.48,0.96] derived
  from s865: E[accepted]=0.96/draft-round, 3rd token never
  accepted; iid E[emit] model overstates k2/k3 if
  conditional alpha2/alpha3 << alpha1).
- H4 jsonl adapt/off in [1.35,1.65] but adapt/k3 in
  [0.82,0.97]: alpha1~0.95 yet alpha-hat needs ~30 draft
  rounds to reach ~0.89 from 0.45, so early k1/k2 rounds
  forfeit k3 emit (3.175/round). Beta=.05 tuned for s776
  dwell=100 rounds is slow at gen128 horizon.
- H5 m2/m1 ms in [1.25,1.65] [VM t1]; if >=1.8, k1 has no
  cost edge and adapt cannot win code either.
- H6 alpha-hat final: code in [0.50,0.75], jsonl in
  [0.80,0.95]; k histogram code k1-dominant, jsonl shifts
  k1->k3 across the run. If code alpha-hat >=0.7 early,
  adapt degenerates to k3 and code ratio ~k3 (0.94-1.0).
