# Promotion packet: engine-v20-stack (s703) — PARKED for Jon

Decision 2026-12-29 ~04:45 IST: **NO FLIP overnight.**
Shipped pointer stays `engine-v20-residue` (rollback =
itself; a future flip PR reverts to it). Jon's conditional
pre-approval (00:44 IST, plan §5) required identity + KL +
paired pp>=1.05/dec>=0.99 + CI green + notebook sync,
ambiguous/noise = park. The paired RunPod confirmation
never landed clean, so the condition is unmet — gates not
redefined (reprio#4 PR #407).

## Candidate

`engine-v20-stack` = shipped residue + s697 B-tile cap
(vendor-dispatched: AMD B8/B4, else shipped lane16,
PR #408) + s709 diet2 exact transform. FMA garnish s715
OUT (KL drift gate failed, reprio#4).

## §5 gates

1. Identity — PASS exact [VM t1]: check.py ALL PASS,
   gen_sha `6f9867799d6f` all --vnni modes, f16
   `4a9dee8c4031`, Paris; rerun after vendor-cap PASS.
2. KL vs residue — PASS bitwise: KL 0.0 mean/max, flips 0,
   f32+f16, rerun after vendor-cap.
3. Paired speed — STRATUM-SPLIT, RunPod unconfirmed:
   - [GH Actions t1] AMD EPYC 9V74 pp128 **1.2032** pass
     (52424517141); Xeon pp128 0.9817 / 0.9679, pp512
     0.9541 pre-vendor-cap, tg 1.0026/1.0030 pass decode.
     Vendor-cap predicted Intel pp ~1.00-1.03 diet2-only
     (no regression), Intel rerun not measured.
   - RunPod exactly-3, all inconclusive A/A>3%, numbers
     not quotable: slot1 cpu3c ~$0.010, slot2 cpu5c
     52429290924 ~$0.069, slot3 cpu5c 52432006176
     ~$0.106 (preflight clean, section noisy, pod deleted
     + cleanup verified). Total ~$0.185. No 4th.
   - pp>=1.05 gate is AMD-conditional: no clean AMD
     RunPod pod ever measured (slot3 vendor unrecovered,
     notice-grep bug fixed with regression test).
4. CI green — candidate/claim PRs green (#408, #410);
   no flip PR opened, notebook unchanged (rule 11: shipped
   engine unchanged, ENGINE_DIR stays engine-v20-residue).
5. Rollback — n/a, nothing flipped; future flip reverts
   to `engine-v20-residue`, recorded here + STATUS.

## Jon's morning decision

Ship vendor-dispatched stack on [GH Actions t1] AMD
evidence (pp128 1.2032, identity/KL exact, decode pass,
Intel no-regression by construction lane16+diet2) with
notebook sync + STATUS in the flip PR — or hold for a
clean AMD-stratum paired run (new RunPod budget / quiet
AMD host / Actions stratum replication). North star
(>=1.05 both axes vs ggml) NOT reached: stack/ggml pp
~0.7-0.85 class, decode below ggml on GH strata.

## Hypotheses checked

HP1 pp128 1.10-1.25: held AMD GH 1.2032, refuted
vendor-blind Xeon 0.968-0.982, RunPod inconclusive x3.
HP2 decode 0.99-1.01: held GH Xeon 1.0026/1.0030.
HP3 identity exact: held every measured run.

## Addendum 2026-12-30: clean AMD paired run (s720)

Jon chose B (hold for clean AMD evidence), go-ahead
2026-12-30 12:20 IST. Run 52730361234
[GH Actions AMD AMD EPYC 9V45 96-Core Processor t1],
rounds 9 interleaved stack/residue/A/A/ggml, dispatch
1/6. Identity exact both arms (gen_sha
`6f9867799d6f` pp128, `d58d6e2e9553` pp512, Paris).
Speed gate NOT PASS: tg128 0.9832 < 0.99 (A/A IQR
0.0153 clean), tg512 1.0059 pass (IQR 0.0281);
pp128 1.1902 / pp512 1.1472 recorded but
INCONCLUSIVE, A/A IQR 0.0301 / 0.0348 > 0.03
pre-registered bound. No flip; shipped stays
`engine-v20-residue`. Detail + hypotheses checked:
`bench-stack-amd/README.md`. Next call Jon's: park,
or authorize fresh pre-registered replication.

## Addendum 2026-12-30: replication (s721)
Run 52823347692 [GH Actions AMD EPYC 7763 t1] rounds15:
pp128 1.0158, pp512 1.0194 (FAIL >=1.05, A/A clean),
tg128 1.0027, tg512 1.0017 (pass), identity exact.
Combined rule (replication gates + pooled tg128/pp128)
NOT PASS. Stack not promote-ready; host-generation
dispatch would need pricing before any new case.

## Addendum 2026-12-31: host-generation dispatch (s731/s732)

Jon opened host-generation dispatch work 00:26 IST.
Candidate `engine-v20-stack-gen`: B-tile cap ON only
AMD Zen4/Zen5 (CPUID family/model, kernel Zen table),
OFF Zen3/Zen2/Zen/Intel/unknown. Identity/KL exact
forced on/off/auto; detection 24/24 + on-runner
probes (9V45 fam1ah/0x02 on, 7763 fam19h/0x01 off).
Per-host gates pre-registered `bench-host-gen/README.md`.

- Zen5 [GH Actions AMD EPYC 9V45 Zen5 t1] run
  52855754336 rounds15: pp128 1.1784 PASS clean,
  tg512 0.9925 PASS clean, pp512 1.1248 + tg128
  1.0038 A/A-inconclusive. Verdict INCONCLUSIVE.
- Zen3 [GH Actions AMD EPYC 7763 Zen3 t1] run
  52856067850 rounds15: pp 1.0022/1.0038, tg128
  0.9960 no-regression PASS clean, tg512
  A/A-inconclusive.
- Zen4 not drawn. Pooled numbers not used.

Promotion case NOT met as pre-registered: needs Zen5
clean-A/A replication + Zen4 draw, or Jon waiver.
Park; shipped stays `engine-v20-residue`, no flip.
