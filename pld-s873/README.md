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

## Results [VM EPYC-9D25 t1 taskset -c 3, ROUNDS=6 rotating]
check.py ALL PASS: pp128/gen128 sha 6f9867799d6f
off/k1/k2/k3/adapt/default, Paris all, ids equal. Bench
ids equal all arms every round (results.txt; first attempt
aborted under host drift 29.5->8.4 tok/s, rerun kept).
Code rounds 0-1 heavily contended (loadavg 3.6, dec ~11
vs ~33 quiet); medians below, ranges in results.txt.
- code: k1/off 0.9846, k2/off 0.8929, k3/off 0.9360,
  **adapt/off 1.0457 GATE >=1.02 PASS** (range
  0.4954-1.1529; quiet rounds 2-5 median also 1.0457),
  adapt/k3 1.0834, adapt/best-fixed 0.9826.
  adapt rounds=114 drafted=21 accepted=13 first_alpha=
  0.6190 a_hat=0.5730 khist=15,21,0,0 emit/round 1.114.
  Fixed k1: rounds=109 draft=31 accepted=18 alpha1=0.5806
  (cover 28.4%, needs only 1 following token vs adapt/k3
  search 3); k2/k3 replicate s865 (103 rounds, 24 acc).
- jsonl: k1/off 1.3880, k2/off 1.5347, k3/off 1.7026,
  adapt/off 1.7385, adapt/k3 0.9662.
  adapt rounds=44 drafted=85 accepted=83 first_alpha=
  0.9444 a_hat=0.8938 khist=0,11,0,25 emit/round 2.886
  (k3 3.175); k3 replicates s865 (40 rounds, 87 acc).
- Verify costs quiet: m2/m1=1.32, m3/m1=1.81-1.82,
  m4/m1=1.99-2.06. Assumed c(1)=1.45 was conservative:
  controller undervalues k1; recalibrating c=[1,1.32,
  1.82,2.0] should choose k1 earlier on code.

## Hypotheses checked
- H1 exactness/default replication: HELD.
- H2 code adapt/off [0.97,1.08]: HELD 1.0457, gate pass.
  adapt/best-fixed [0.99,1.06]: FAILED slightly, 0.9826
  (fixed k1 is strong on code alone).
- H3 k1/off [0.98,1.10]: HELD barely 0.9846 (median hurt
  by contended rounds; quiet rounds 0.91-1.17);
  m2/m1=1.32<=1.5 but alpha1=0.58<0.65 predicted.
- H4 jsonl adapt/off [1.35,1.65]: FAILED high, 1.7385;
  adapt/k3 [0.82,0.97]: HELD 0.9662 (11 early k1 rounds
  cost ~3.4% vs k3, as predicted from slow beta=.05).
- H5 m2/m1 [1.25,1.65]: HELD 1.32.
- H6 a_hat code [0.50,0.75]=0.573, jsonl [0.80,0.95]=
  0.894: HELD. khist code k1-dominant, jsonl k1->k3:
  HELD. k2 chosen 0 times either corpus (argmax at
  measured costs, as predicted).

## Verdict: PASS gate (code), keep flag default-off
One adaptive policy covers both regimes no fixed k does:
code adapt 1.0457 (k3 0.9360) AND jsonl 1.7385 (k1
1.3880); adapt beats best fixed on neither corpus alone
(code 0.9826 vs k1, jsonl 0.9662 vs k3) — its value is
regime insurance, exactly s776's heterogeneity claim,
now live. Exact KL=0. No promotion/default change (Jo's
call); quiet-host rerun advised before any promotion
(contention ranges wide). Next levers: c(1)=1.32
recalibration, faster beta/init for short horizons,
per-position conditional alphas (iid E[emit] overstates
k2/k3 on code: 3rd token still never accepted).
