# s865 PLD k=2 (m=3) vs k=3 (m=4), code/jsonl exact paired

Copy of pld-s862 (shipped engine-v20-residue + `--pld on|off`,
default off, n=3 lookup). Add `--pld-k 2|3` (default 3, so
s862 behaviour is the default): draft length k, verify chunk
m=1+k at exact t_count=m, accept longest matching prefix + 1
target token. Draft search needs only k tokens after the most
recent earlier n=3 match. No other arithmetic changes; TU
UNPROVED as shipped. No promotion/default change (Jo's call).

Why: s862 code k3 paired 0.9999 vs off (alpha 0.324, cover
24.3%, emit/round 1.233) but jsonl 1.7234 (alpha 0.906,
emit 3.175); verify m4/m1 ~1.9-2.15 was the wall on code.
Its checkpoint: k=2/m=3 (s786 sweet spot) may pull code
over gate. This row tests exactly that, same prompts
(code=lookup-s774/spike.py[:1200], jsonl=.kanban/items.jsonl
[:1200] as in s862 bench), gen128 greedy, raw continuation.

## Hypotheses (pre-registered before build/bench)
Paired interleaved rotating order off/k2/k3, ROUNDS=6,
[VM EPYC-9D25 t1 taskset -c 3], flock-serialized, ids
asserted equal (k2==k3==off) every round. Gate: code
k2/off paired median >= 1.02 else checkpoint (keep flag
default-off, k choice not promoted); exactness is a hard
gate regardless. Cost model from s862: code k3 emit 1.233
at avg cost 0.757+0.243*~1.9=1.22 m1-units/round -> ~1.01;
k2 truncates the hardest 3rd draft token (alpha up) and
m3 should cost less than m4, but emit/round caps at 3.

- H1 exactness: ids k2 == k3 == off, code+jsonl every
  round + pp128/gen128 gen_sha 6f9867799d6f all arms,
  Paris all arms. KL=0 iff ids equal.
- H2 code: k2/off paired median in [0.98, 1.10] — gate
  1.02 genuinely in doubt; k2/k3 median in [0.98, 1.08].
- H3 jsonl: k2/off median in [1.45, 1.90] (still >> gate);
  k2/k3 in [0.90, 1.10] — emit cap 3 vs cheaper m3 roughly
  offset at alpha ~0.9.
- H4 verify cost: m3/m1 ms in [1.35, 1.80] [VM t1], below
  s862 m4/m1 ~1.9-2.15; if m3/m1 >= 1.9 there is no saving
  and k2 cannot win on code.
- H5 acceptance: code alpha_k2 in [0.35, 0.60] (> k3
  0.324), cover_k2 >= 24.3%; jsonl alpha_k2 in [0.90, 0.98],
  emit/round in [2.4, 3.0] (< k3 3.175 by cap).
- H6 default identity: `--pld on` (k defaults 3) stats
  replicate s862 deterministically (code rounds=103
  accepted=24; jsonl rounds=40 accepted=87); flag off =
  shipped gen_sha.

## Results [VM EPYC-9D25 t1 taskset -c 3, contended loadavg 2.2-6.2]

check.py ALL PASS: pp128/gen128 sha 6f9867799d6f off/k2/k3/
default-k3, Paris all, ids equal. Bench ROUNDS=6 rotating,
ids k2==k3==off every round (results.txt):
- code: k2/off median 0.9739 (0.9219-0.9930) GATE 1.02 FAIL;
  k3/off 0.9412; k2/k3 1.0232. k2 rounds=103 accepted=24
  alpha=0.480 cover=0.2427 emit=1.233 — identical rounds/
  accepted/emit to k3 (3rd draft token never adds an accept
  on code); m3_ms~118 vs m4_ms~128, m1_ms~66 (m3/m1~1.8).
- jsonl: k2/off 1.4867, k3/off 1.6909, k2/k3 0.8832.
  k2 rounds=49 accepted=78 alpha=0.951 emit=2.592;
  k3 rounds=40 accepted=87 alpha=0.906 emit=3.175.
Hypotheses: H1 yes; H2 code k2/off below [0.98,1.10] (0.974,
contention; k3 also fell 0.9999->0.941 vs s862, so absolute
levels depressed, paired k2/k3=1.023 is the cleaner read);
H3 jsonl k2/off in range, k2/k3 0.883 below [0.90,1.10];
H4 m3/m1~1.8 at top of range — m3 barely cheaper than m4;
H5 yes (alpha/cover/emit as predicted); H6 yes (k3 stats
replicate s862 exactly: code 103/24, jsonl 40/87).
Verdict: CHECKPOINT. k2 dominates k3 on code (same emit,
cheaper verify) but still <1 vs off here; k3 wins big where
alpha high. Neither k fixes code — verify m>=3 cost ~1.8x m1
is the wall at cover 24%. Keep --pld default off, k default
3; adaptive-k (s776) / cheaper verify is the lever, not k.
No promotion (Jo's call).
