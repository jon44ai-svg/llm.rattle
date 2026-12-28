# s648 fair suite [GH Actions t1] — v20 vs residue vs ggml

Jon approved 2026-12-28 20:06 IST ("Actions fair suite
approved"). Design: `profile-residue/FAIR-SUITE-s648.md`
(stratified, >=7 rounds, A/A controls, shapes
pp128/256/512/1024 + decode ctx512 depth-matched +
longgen gen512, absorbs s640/s641/s642/s647). Deviation
from design, recorded: session runs [GH Actions t1]
instead of quiet [VM t1] (design allows this stratum),
and `engine-v20-residue` (s678) is added as candidate
arm — it is the promotion gate this suite decides.
Dispatchshape arm not included: design does not call
for it and s676 already priced it stable ~1.0009 decode
[VM t1]; residue is the gate.

Arms: `v20` = shipped engine-v20-vnni `--vnni auto`,
`residue` = engine-v20-residue `--vnni auto`, `ggml` =
llama-bench b13368 pinned sha256, `-t 1 -ngl 0`.
A/A controls `v20aa`/`ggmlaa` on pp128 shape only.
Engine chunk/prefill defaults (chunk 128 recorded, no
sweep per design). Ids prefix-extended family
(ids_pp128/256/512/1024 verified prefix chain).
Interleaved round-robin, order rotated per round,
taskset t1, paired per-round ratios headline.
Absolutes [GH Actions t1] only, never compared to
[VM]/[Colab]/3450U. Runner CPU model + SIMD flags
(avx512_vnni/avx_vnni presence) recorded; if VNNI
absent, v20/residue fall back per-tensor and that
stratum is named as fallback, not vnni.

## Hypotheses

Written before dispatch (rule 12). Paired medians,
>=7 rounds, [GH Actions t1] unless noted.

- H1 identity: Paris true both engines; pp128/gen128
  gen_sha `6f9867799d6f` both; every other shape
  residue gen_sha == v20 gen_sha per round. Why:
  residue is exact transform stack on v20 (s678
  check.py ALL PASS, gen_sha identical [VM t1]).
- H2 residue/v20 pp128: pp paired 1.02-1.12, decode
  paired 0.99-1.06. Why: prefilldiet pp 1.0767x
  7/7>1.02 [VM t1 contended]; pooled contended
  1.1662/1.1563 discounted for steal; decode glue
  priced 2.21% of step (s673) so decode ceiling
  ~1.02, range allows noise above it.
- H3 v20/ggml pp128: pp paired 0.60-0.95, decode
  (ctx128) paired 0.85-1.10. Why: design F1/F3 —
  prior [GH Actions t1] strata pp Xeon 0.6686 /
  EPYC 0.8584; runner class unknown until dispatch.
- H4 shape scaling: v20/ggml pp512 and pp1024 each
  within +-0.10 of pp128 ratio, pp1024 <= pp128
  (design F2). Residue/v20 pp at pp512/pp1024 >=
  pp128 residue/v20 pp minus 0.03 (diet removes
  per-token quantize+transpose, should not fade
  with length).
- H5 depth/longgen: v20/ggml decode ctx512
  (depth-matched ggml -d 512) <= ctx128 decode
  ratio, gap 0-0.08 (design F3); longgen gen512
  v20/ggml decode ratio within +-0.03 of gen128
  ratio (design F4, no drift).
- H6 A/A validity: v20aa/v20 and ggmlaa/ggml pp128
  paired medians 0.98-1.02, range width <8%. If
  H6 fails, session is noise and ratios unquotable
  (design F4).

Promotion gate (residue, Jon decides after): PASS
iff H1+H6 hold and residue/v20 pp128 pp paired
>=1.03 and decode paired >=1.00. North-star claim
threshold vs ggml stays >=1.05 both axes in a named
stratum (design); this suite alone does not promote.

## Hypotheses checked

Pending dispatch.
