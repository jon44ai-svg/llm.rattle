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

Run 52355110766, main `52518fc`, 2026-12-28 evening
IST. Runner Intel Xeon 6975P-C, avx512_vnni+avx_vnni
present, dispatch decode=vnni prefill=vnni both
engines, nproc 4 pinned cpu0, loadavg 0.71->1.04.
Raw artifact `s648-bench-52355110766-1`; committed
`results.json` + `summary.txt`. Harness exited 4 on
a parser bug only (`tg128 @ d512` label missed);
ctx512 ggml tg reparsed from raw logs, parser fixed
+ self-test, no rerun — same-session data.

Medians [GH Actions t1] pp128: v20 167.63 pp / 21.65
decode, residue 175.66 / 22.17, ggml 246.56 / 20.35
tok/s. pp512: v20 131.2/20.02, residue 137.3/20.64,
ggml 217.76/20.64. pp1024: v20 95.92/16.16, residue
97.24/16.59, ggml 171.82/19.15. ctx512 decode: v20
19.09, residue 19.45, ggml 14.29. Longgen decode:
v20 21.27, residue 21.89, ggml 18.08.

| # | Predicted | Measured [GH Actions t1] | Verdict | What changes |
|---|---|---|---|---|
| H1 | Paris, pin sha, residue==v20 sha all shapes | Paris true/true, pp128 gen_sha `6f9867799d6f`, all shapes/rounds sha equal | held | identity gate clean |
| H2 | residue/v20 pp128 pp 1.02-1.12, dec 0.99-1.06 | pp **1.0446**, dec **1.0182** paired | held | contended VM 1.166/1.156 was steal-inflated; real gain ~4.5% pp / 1.8% dec |
| H3 | v20/ggml pp 0.60-0.95, dec 0.85-1.10 | pp **0.6793**, dec **1.0555** | held | Xeon stratum; decode already >ggml, prefill is the gap |
| H4 | pp512/1024 v20/ggml within +-0.10 of pp128, pp1024<=pp128; residue pp512/1024 >= pp128-0.03 | pp512 0.6074 (-0.072 ok), pp1024 0.5573 (-0.122 out); residue pp512 1.0300 ok, pp1024 1.0127 (line 1.0146, miss 0.0019) | failed | prefill ratio decays with length faster than design; diet gain fades at pp1024 — chunk/attention rows outrank |
| H5 | ctx512 dec ratio <= ctx128, gap 0-0.08; longgen within +-0.03 | ctx512 v20/ggml dec **1.3338** (ggml depth penalty huge, 14.29 tok/s); longgen 1.1903 vs gen128 1.0555 (+0.135) | failed | opposite direction: ggml decode decays with depth/gen, engine does not; decode north-star already passed in this stratum |
| H6 | A/A medians 0.98-1.02, range width <8% | v20aa/v20 0.9993 pp / 1.0033 dec, ggmlaa/ggml 0.9969 / 1.0053, widths <=6.6% | held | session quotable |

Promotion gate: **PASS** — H1+H6 held, residue/v20
pp128 pp 1.0446 >= 1.03, decode 1.0182 >= 1.00.
Residue/ggml pp128 0.7130 pp / 1.0785 decode:
north-star >=1.05 both axes NOT met (prefill).
Promotion is Jon's call; KL parity still owed.
