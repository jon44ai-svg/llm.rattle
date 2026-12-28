# perf-fusion-w2 — s587 s605 s606 s607 fusion batch retry

Base origin/main `a06513e`, shipped `engine-v20-vnni`
(rollback decode2). Candidate only, NO promotion (Jon),
no downloads, proofs untouched, notebooks untouched.
Candidate: `../engine-v20-fusionw2/` (copy of shipped +
exact fusions below; shipped dir untouched). Per-row dirs
here are disjoint; each README carries its own
`## Hypotheses` (written before any build/bench) and
`## Hypotheses checked` after.

Attribution design: s606 code untouched (priced-null
s423/s572, see its README); s607 fuses the prefill
denom pass (live) + non-pair paths, decode already
fused. So decode f32 ratio attributes to s587 alone;
pp f32 ratio is s587+s607 combined (s607 bounded
+0.1-0.5% by pass size, see its README).

s673 profile priors [VM t1, shares only]: prefill
quantize_repack 6.75%, norm 0.85%, qk_norm_rope_kv
3.27%, attention 7.80%; decode norm_quant 0.62%,
quant wo/down 0.88%, qk 1.17%, attention 7.64%.
Kill/park rule: share <3% standalone = bundle/kill as
speed row (s673 gate); exactness guards still close
as correctness.

Load rule: serial benches only, `taskset -c 3` [VM t1];
loadavg1m >= 2 => paired interleaved ratios only,
absolutes unquotable, files+tail evidence.
