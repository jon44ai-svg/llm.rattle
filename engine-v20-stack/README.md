# engine-v20-stack — s697 B-tile + s709 diet2 combined (s701)

Reprio#2 (PR #392): slot-2 candidate = stack, fallback
s697-alone. Composition, nothing else:

- `engine.rt` = `transform_stack.py` output: the s709
  diet2 anchor-asserted exact transform of shipped
  `engine-v20-residue/engine.rt` (quant guard fusion +
  direct-write quantize, flat SiLU, SIMD rmsnorm-out,
  SIMD decode residual adds; `diet2-s709/README.md`).
- `vnni_prefill.c` = `engine-v20-btile` version: TU
  dispatch tile cap B8 Q4 / B4 Q6 (s697; lane16 spills).
- `vnni_decode.c/.h`, `vnni_prefill.h` byte-identical
  to shipped residue. Foreign-C TUs remain UNPROVED.

Components individually exact: s697 identity ALL PASS,
KL 0.0 both dirs, paired [GH Actions t1] pp128 1.1852 /
pp512 1.1248 / tg128 0.9905 / tg512 1.0066 (PR #391);
diet2 identity ALL PASS, paired [GH Actions t1] pp
1.0150 / decode 0.9987, parked standalone sub-gate.
**Stack gains are measured on the combined engine,
never multiplied from parts.** Exactness likewise
re-verified on the stack, never assumed.

## Hypotheses

Written before any build/bench of the combined engine
(CLAUDE rule 12), 2026-12-29 ~02:05 IST.

- H1 identity [VM t1]: BIT-identical to shipped
  residue — check.py ALL PASS, pp128/gen128 gen_sha
  `6f9867799d6f` all `--vnni` modes
  (off/auto/prefill/decode/all), f16 auto
  `4a9dee8c4031`, Paris every mode. Why: both halves
  exact and touch disjoint code (diet2 = engine.rt
  glue/quant; B-tile = prefill TU dispatch only).
  Any mismatch = kill stack, slot 2 falls back to
  s697-alone; no KL rescue of a non-bitwise stack.
- H2 KL [VM t1]: KL stack||residue and reverse = 0.0
  mean/max, flips 0, f32+f16, 32 positions (s685
  harness shape, `kl_parity.py`). Follows from H1;
  measured anyway per Reprio#2.
- H3 prefill [GH Actions t1]: paired interleaved
  stack/residue pp128 median 1.17-1.22, pp512
  1.11-1.16 (s697 measured 1.1852/1.1248; diet2 adds
  ~1.0-1.5% on the non-TU share, sub-additive because
  B-tile shrinks TU time and raises glue share).
  Gates (plan §5): pp >= 1.05 both shapes, A/A
  0.98-1.02. Below 1.05 = stack fails, fallback
  s697-alone for slot 2.
- H4 decode [GH Actions t1]: paired tg128/tg512
  median 0.99-1.02 (s697 0.9905/1.0066, diet2 decode
  0.9987; decode TU untouched by both). Gate
  >= 0.99; below = park stack, fallback s697-alone.
- H5 RunPod slot 2 [RunPod cpu5c t1]: residue A/A
  preflight IQR <= 3% (else abort, inconclusive,
  counts against exactly-3, no retry); then paired
  stack/residue pp128 >= 1.05 and decode >= 0.99,
  residue/ggml baseline recovered same-pod. cpu5c
  never probed: absolutes unquotable, paired ratios
  only. If cpu5c unavailable (create fails, no pod):
  hold slot, GH Actions gate stands meanwhile, no
  cpu3c substitution.
- H6 s704 ride-along [RunPod cpu5c t2/t4]: ggml-only
  scaling sections run ONLY if t1 A/A clean; rattle
  arm is single-threaded, so no rattle t2/t4 claim —
  evidence is ggml scaling + host noise for s704.

Promotion: Jon pre-approved without him IF §5 gates
pass (identity, KL, paired pp>=1.05/dec>=0.99, CI
green, rollback = `engine-v20-residue`). Slot 2 alone
does not flip the pointer; s702/s703 decide.

## Amendment 2026-12-29 ~04:25 IST (before vendor-cap build)

GH Actions stratum split measured: EPYC 9V74 pp128
stack/residue 1.2032 pass (run 52424517141, A/A
0.9930); Xeon 6975P-C pp128 0.9817 (52420522099);
Xeon 8573C pp128 0.9679 / pp512 0.9541, tg128
1.0026 / tg512 1.0030 pass decode (52426336761,
A/A 0.9959-1.0028, identity ok all). B-tile cap is
an AMD-stratum win, Intel-stratum pp loss; stack
decode >= 0.99 held on Xeon stratum (s709 diet tg
caution not realized in stack tg).

- H7 vendor dispatch: cap B8/B4 only on AuthenticAMD,
  lane16 (shipped form) elsewhere, cpuid leaf-0
  vendor, cached. Exact by same re-tiling argument.
  Predict [VM t1 EPYC]: identity ALL PASS + KL 0.0
  unchanged (AMD path identical to current stack).
  Predict Intel stratum: pp stack/residue ~diet2-only
  1.00-1.03 (below 1.05 promotion gate, no
  regression), tg ~1.00. Slot 2 cpu5c then measures
  whichever stratum the pod is; pp>=1.05 gate is
  stratum-conditional and reported as such.

## Hypotheses checked

2026-12-29 ~04:15 IST. Detail:
`bench-runpod/runs/2026-12-29-52429290924/README.md`.

| # | predicted | measured | verdict | what it changes |
|---|---|---|---|---|
| H1 identity | bitwise ALL PASS | check.py ALL PASS [VM t1] gen_sha 6f9867799d6f all modes, f16 4a9dee8c4031, Paris; vendor-cap rerun ALL PASS | held | exact candidate |
| H2 KL | 0.0 both dirs | KL 0.0 mean/max flips 0 f32+f16, rerun after vendor-cap | held | §5 identity+KL PASS |
| H3 prefill GH | pp128 1.17-1.22 pp512 1.11-1.16 | EPYC 9V74 pp128 1.2032 [GH Actions t1]; Xeon 6975P-C 0.9817, Xeon 8573C pp128 0.9679 pp512 0.9541 (pre-vendor-cap) | stratum-split | pp gate is AMD-conditional; vendor-cap removes Intel regression, Intel pp then diet2-only ~1.01 <1.05 gate |
| H4 decode GH | tg 0.99-1.02 gate >=0.99 | Xeon 8573C tg128 1.0026 tg512 1.0030 [GH Actions t1] | held | s709 diet tg caution not realized in stack |
| H5 slot2 cpu5c | A/A IQR<=3, pp>=1.05 dec>=0.99 | run 52429290924 host noisy A/A IQR>3 exit 3, numbers not quotable, counts slot 2/3, pod deleted, ~$0.069 | inconclusive | no promotion flip; slot 3 carries baseline+confirm |
| H6 ride-along | t2/t4 only if t1 A/A clean | t1 A/A not clean => ride-along gated off in pod_bench | held (by construction) | s704 evidence still owed |
| H7 vendor cap | AMD cap, else lane16, identity/KL unchanged | ALL PASS + KL 0.0 [VM t1 EPYC]; Intel GH rerun not done | held VM, Intel unmeasured | slot 3 pod stratum decides |

Slot 3 (s702, run 52432006176 cpu5c t1): INCONCLUSIVE
section A/A IQR>3% after clean preflight, numbers not
quotable, pod deleted+cleanup verified, ~$0.106; exactly-3
budget spent (total ~$0.185), no 4th. Promotion s703
PARKED for Jon, pointer stays engine-v20-residue;
`docs/PROMOTION-STACK-S703-PACKET.md`.
