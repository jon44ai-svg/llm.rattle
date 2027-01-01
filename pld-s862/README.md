# s862 PLD n=3 k=3 wired behind flag (default off), live alpha

Wire prompt-lookup decoding (s774 KEEP code/jsonl, prose killed
s775) into shipped engine-v20-residue copy: `--pld on|off`
(default off, greedy only). Draft: last 3 history tokens
(prompt+generated), most recent earlier occurrence, next 3
tokens. Verify: one batched chunk m=1+3=4 (last emitted +
drafts) via shipped prefill chunk forward at exact t_count=m
(s856 smallt; requires vnni_pre_ok every layer weight + head,
else fail loudly, no silent fallback), batched head argmax per
row, accept longest matching draft prefix + 1 target token
(correction/bonus). Rejected draft KV overwritten next round
(pos rewound; chunk writes KV before attention reads it).
No-draft round = m=1 chunk (same path, honest cost).
Stats line: rounds/draft_rounds/accepted/alpha/emit_per_round.
No Quill/KV/qwen4/proved/promotion surfaces; TU UNPROVED as shipped.

Exactness: PLD-on greedy ids must equal PLD-off ids token-for-
token on every bench prompt (verify accepts only target argmax
prefix + target token; residual risk = batched-prefill vs
decode argmax flips near ties, measured not assumed). KL=0
iff ids equal.

## Hypotheses (pre-registered before build/bench)
Priors: s774 oracle est code 1.160 (alpha .400, cover 27.6%@n3),
jsonl 1.951 (alpha .866), prose 1.003; live alpha <= oracle
(model must actually copy). s786: VNNI verify c(3)=~1.0,
c(5)=1.61 synthetic; real m=4 chunk+head c in [1.3,2.0] vs
decode step (s671 c(3)=1.534). s775 prose coverage collapse.
Prompts: raw-text continuation, prompt = first ~256 tokens of
corpus, gen 128 greedy: code = repo Python source, jsonl =
.kanban/items.jsonl slice, prose = bench-perplexity text.
Paired interleaved AB/BA [VM t1 taskset], decode tok/s ratio
pld/off, ids asserted equal every run. Gate >=1.02 on a real
target corpus (code or jsonl) else kill/checkpoint.

- H1 exactness: ids PLD-on == PLD-off all prompts/rounds.
- H2 code: live alpha in [0.15,0.45], cover >=10%, paired
  decode ratio in [0.95,1.20]; >=1.02 genuinely in doubt
  (oracle margin halves if live alpha ~0.20, s774).
- H3 jsonl: alpha >=0.4, cover >=30%, ratio >=1.10.
- H4 prose: ratio <=1.02 (replicate s774/s775 kill live);
  alpha/cover low. PLD must not ship default-on for prose.
- H5 verify cost: m=4 round ms / m=1 round ms in [1.2,2.2]
  [VM t1]; >2.2 = verify form too dear, kill even if alpha ok.
- H6 flag off = shipped: gen_sha 6f9867799d6f pp128/gen128.

## Results [VM EPYC-9D25 t1 taskset -c 3, contended loadavg 0.5-2.5]
check.py ALL PASS: off gen_sha 6f9867799d6f, on ids == off ids
pp128/gen128, Paris both. bench_paired.py ROUNDS=4 AB/BA,
gen128, ids asserted equal every pair (results.txt; prose rerun
after VM restart killed first bench mid-prose, binary rebuilt).

| corpus | plen | alpha | cover | emit/round | paired median |
|---|---:|---:|---:|---:|---:|
| code | 346 | 0.324 | 24.3% | 1.233 | 0.9999 (0.81-1.42) |
| jsonl | 541 | 0.906 | 80.0% | 3.175 | **1.7234 (1.71-1.79)** |
| prose | 269 | 0.444 | 5.0% | 1.067 | 1.1274 (0.96-1.38, noisy) |

Verify cost m4/m1 ms ~1.9-2.15 (m1 44-60, m4 91-115): dearer
than s786 synthetic c(5)=1.61 / s671 c(3)=1.534 — real chunk
pays attention over ctx + batched head + transpose. Cost-model
implied ratios (rounds cost in m1 units vs 127 tokens): code
~1.01, jsonl ~1.75, prose ~1.01 — prose paired median 1.13 is
off-arm noise (off dec 16.4-24.0 vs on 22.6-23.2 stable), not
claimed. Code alpha live 0.324 close to oracle 0.400, cover
24.3% ~ oracle 27.6%, yet ratio ~1.00: verify cost, not
acceptance, is the wall at k=3/m=4.

## Hypotheses checked
- H1 exactness held: ids equal all corpora/rounds + pp128.
- H2 code alpha/cover held ([0.15,0.45], >=10%); ratio 1.000
  in [0.95,1.20] but below 1.02 gate — code alone would kill.
- H3 jsonl held far above: alpha 0.906, cover 80%, 1.723.
- H4 prose: cover collapse held (5.0%); ratio median noisy
  above 1.02 but cost-implied ~1.01 — kill stands, not claimed.
- H5 m4/m1 in [1.2,2.2] held at top edge (~2.0-2.15).
- H6 flag-off shipped identity held (gen_sha exact).

## Verdict: KEEP flag default-off (structured/jsonl), gate PASS
jsonl 1.723 >= 1.02 with tight range; exact verify, KL=0.
Do NOT default-on (code ~1.00, prose ~1.01 implied). Checkpoint
next: cheaper verify (k=2/m=3 s786 sweet spot, fused per-row
head argmax skipping logits transpose) to pull code over gate;
re-bench quiet/Actions before any default/promotion (Jo's call).
