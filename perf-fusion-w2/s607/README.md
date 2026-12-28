# s607 — attn softmax denom

Absorbs s604/s623/s629 (lane09). Code-read first:
decode pair attention (group==2) already fuses
`probs[s]/denom` into the weighted-V loop with
`guard_denom` (s208), but PREFILL pair
(`attn_prefill_pair` + f16 twin, the live group==2
prefill path) and non-pair paths still do a separate
`probs/=denom` pass. (Amendment before any run:
first draft misread prefill pair as already fused.) Candidate fuses the divide into the V loop
there too — same f32 division per element, splat —
and keeps `guard_denom` at every site.

Share prior (s673): attention 7.80% pp / 7.64% dec,
but fusing removes only the store+reload pass, not
the divides (~3.7M at pp128); decode delta is zero
by construction (already fused). Reciprocal-multiply (`p * (1/denom)`)
is rejected up front on exactness (not bit-equal
to division in general; harness counts diffs).

## Hypotheses

Before any build/bench:

- H1 identity [VM t1]: gen_sha pins unchanged
  (group==2 path untouched; non-pair change is
  same-division scheduling). check.py PASS.
- H2 speed: decode **1.000x by construction**;
  prefill contribution **+0.1 to +0.5%** inside the
  combined s587+s607 pp ratio (not separately
  attributable without an ablation build; bound by
  pass size). Verdict: bundle-only per s673 <3%
  rule; keep fused form, no standalone claim.
- H3 denom guard: guard_denom rejects denom<=0 /
  inf / NaN and accepts positive finite incl.
  subnormal-tiny and huge; reciprocal form differs
  from division on >0% of random (p,denom) pairs
  (exactness rejection evidence) — harness in
  `denom_test.py`.

## Hypotheses checked

- H1 HELD: check.py ALL PASS, gen_sha pins
  unchanged; 6 denom sites fused, same division.
- H2 INCONCLUSIVE on pp contribution (inside
  combined ratio, contention ranges in s587);
  decode zero-by-construction stands (already
  fused). Bundle-only verdict stands per <3% rule.
- H3 HELD: guard_denom accept 6 / reject 6 cases;
  reciprocal vs divide bit-diffs 54,152/200,000
  (27.08%) — rejection evidence, denom_test.py.
- Verdict: DONE bundle hygiene, no standalone
  speed claim.
