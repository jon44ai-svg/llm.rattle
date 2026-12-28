# engine-v20-fusionw2 (CANDIDATE s587+s607, NOT shipped)

Candidate only — NO promotion (Jon's call). Copy of
shipped `engine-v20-vnni`; shipped dir untouched.
Foreign-C VNNI TUs UNPROVED as shipped. Hypotheses:
`../perf-fusion-w2/{s587,s605,s606,s607}/README.md`
(written before any build/bench; s606 priced-null,
code untouched). Transform: `transform.py`
(anchor-asserted, run on fresh shipped copy).

Exact fusions:
- s587a vectorized finite guard in `quantize_block`
  (same `x*0==0` predicate, f32x8 bitmask; s487
  priced scalar guard +183 ns/block C-form and named
  this the actionable fix).
- s587b prefill norm-quant fuse
  `rmsnorm_quant_repack` at attn/ffn norm sites
  (hn_c still filled identically, pad zero-acts).
- s607 denom divide fused into weighted-V loop at
  6 sites (prefill pair + head + decode-simd, f32
  and f16 twins; same f32 division, guard_denom
  kept). Decode pair already had this form.

Build: `python3 build.py` (OUT=/tmp/fusion-w2).
Check: `BIN=/tmp/fusion-w2/engine_fusionw2 python3
check.py`. Paired: `bench_paired.py` (CAND/SHIP env).
Notebook rule 11: no notebook edit here (task fence:
no notebooks; sync owed only if Jon promotes).
