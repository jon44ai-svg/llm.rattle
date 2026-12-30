# Host-generation B-tile dispatch: price Zen3 vs Zen4/5 (s731/s732)

Row renumber 2026-12-31: originally claimed s722/s723;
parallel streams took s722 (fair6 band) and s723-s730
(Qwen4 wave1) before PR #425 merged, shadowing these
rows. Renumbered s731 (impl) / s732 (bench); substance
and pre-registered gates unchanged.

Jon chose 2026-12-31 00:26 IST: "Open host-generation
dispatch work (price Zen3 vs Zen4/5 B-tile)". **No
promotion flip in these rows** — shipped stays
`engine-v20-residue`; verdict returns to Jon.

Evidence forcing this: `engine-v20-stack` (s697 B-tile
cap AMD-vendor-dispatched PR #408 + s709 diet2, identity/
KL exact) pp gain is host-generation dependent:
~1.19x EPYC 9V45 [GH Actions t1] (s720 run 52730361234,
A/A IQR>3% pp inconclusive, tg128 0.9832 fail) vs
~1.02x EPYC 7763 Zen3 A/A-clean (s721 replication run
52823347692, tg pass, pp128 1.0158 / pp512 1.0194 fail
>=1.05); combined pre-registered verdict NOT PASS.
Vendor (AMD-vs-Intel) dispatch is too coarse: it enables
the cap on Zen3-class AMD where it earns ~nothing.
Packet: `docs/PROMOTION-STACK-S703-PACKET.md`;
s720/s721 record: `bench-stack-amd/README.md`.

## Design (s731)

Candidate dir `engine-v20-stack-gen` = stack, with the
vendor check in `vnni_prefill.c` replaced by CPUID
vendor/family/model generation dispatch
(`cpu_gen.h`, pure mapping, unit-tested):

- B-tile cap (B8 Q4 / B4 Q6) ON only for AMD Zen4
  (fam19h models 0x10-0x1f, 0x60-0xaf) and Zen5
  (fam1ah models 0x00-0x0f, 0x10-0x2f, 0x40-0x4f,
  0x70-0x7f) — the classes with AVX-512 VNNI where the
  cap was measured positive (9V45/9V74 Zen5-class).
  Mapping = Linux kernel Zen-generation table
  (arch/x86/kernel/cpu/amd.c) + FreeBSD amdtemp 1ah
  ranges; fam1ah unlisted models = unknown, cap OFF.
- Cap OFF (shipped lane16 TU form + diet2 glue, exact)
  for Zen3 (fam19h 0x00-0x0f, 0x20-0x5f), Zen/Zen+/Zen2
  (fam17h), Intel, and any unknown vendor/family/model.
  Note Zen3/Zen2/Jon's 3450U lack AVX512-VNNI, so the
  prefill TU is unsupported there anyway and the engine
  takes the portable path; cap-off is belt-and-braces
  for hypervisors masking CPUID family/model.
- `RATTLE_BTILE=on|off` env override forces the cap
  for identity testing both paths on one host; unset =
  generation dispatch. Override never changes numerics
  (re-tiling only, per-token order unchanged).
- Shipped pointer untouched; `engine.rt` byte-identical
  to stack (diet2), decode TU byte-identical to residue.

## Hypotheses

Written 2026-12-31 before implementation/bench (rule 12).

- H1 detection: unit tests pass for 3450U (fam17h
  0x18 Zen+, off), EPYC 7763 (fam19h 0x01 Zen3, off),
  EPYC 7D13-class Milan (fam19h 0x01, off), EPYC
  9D64-class Genoa (fam19h 0x11 Zen4, on), EPYC
  9V45/9V74-class Turin (fam1ah 0x02 Zen5, on), Xeon
  8321HC (Intel fam6 0x55, off), unknown vendor/family/
  model (off). Why: kernel table above.
- H2 identity [VM Intel Xeon-8321HC t1]: candidate
  gen_sha `6f9867799d6f` pp128/gen128 all --vnni modes,
  f16 `4a9dee8c4031`, Paris, with cap forced ON and
  forced OFF and auto (off on Intel). KL vs residue
  0.0 mean/max, flips 0, f32+f16, both forced paths.
  Why: re-tiling is bitwise (s697/s701 exact); dispatch
  only selects tile width.
- H3 Zen4/5 class [GH Actions AMD <model> Zen4|Zen5 t1]:
  candidate/residue pp128 1.15-1.25, pp512 1.08-1.18,
  tg128/tg512 0.98-1.02, identity exact, A/A clean.
  Why: 9V45 pp128 1.1902/pp512 1.1472 (inconclusive
  A/A), 9V74 pp128 1.2032; candidate == stack on this
  class by construction. tg128 s720 0.9832 may recur.
- H4 Zen3 class [GH Actions AMD <model> Zen3 t1]:
  candidate/residue pp128/pp512 1.00-1.03 (diet2-only;
  no AVX512-VNNI TU on Zen3, cap off), tg 0.99-1.02,
  identity exact, A/A clean. Why: 7763 stack measured
  1.0158/1.0194 pp, 1.0027/1.0017 tg; candidate differs
  from stack on Zen3 only in a cap that never engages.
- H5 stratum draw: Zen3 and Zen4/5 AMD runners each
  obtained within 6 dispatches per class (fail-fast
  class gate before download/build). Why: prior draws
  hit 7763 and 9V45/9V74 repeatedly. A class unobtained
  in cap = reported plainly, no claim for that class,
  no cap extension, no RunPod fallback.

## Per-host-generation gates (fixed before dispatch)

Pooled numbers NEVER substitute for per-host verdicts.
Each class is judged on its own run(s) only:

- B-tile-enabled class (Zen4, Zen5 separately if both
  drawn): PASS iff identity exact + A/A IQR<=0.03 and
  |A/A median-1|<=0.02 every shape + pp128>=1.05 and
  pp512>=1.05 + tg128>=0.99 and tg512>=0.99.
  A/A IQR>0.03 on a shape = that shape inconclusive,
  no ratio claimed for it, gate not redefined.
- Dispatch-off classes (Zen3; Intel/unknown by
  construction + H2 identity): no-regression PASS iff
  identity exact + A/A clean + pp>=0.99 and tg>=0.99
  every shape (diet2-only expectation ~1.01-1.02 pp).
  The pp>=1.05 promotion gate does NOT apply to a
  class where the cap is deliberately off; claiming it
  there was the s720/s721 pooled error.
- Promotion case (for Jon, no flip here) requires:
  every B-tile-enabled class drawn PASSes its gate,
  Zen3 no-regression PASSes, identity/KL exact both
  forced paths. Any enabled-class FAIL/inconclusive or
  unobtained class = park recommendation with the
  missing evidence named.

Method: GH Actions `bench-host-gen.yml`
workflow_dispatch (input want_class zen3|zen45), class
gate from /proc/cpuinfo vendor/family/model before any
download/build, interleaved candidate vs residue +
residue A/A + ggml b13368 info arm, same model
(Qwen3-0.6B Q4_K_M sha256-pinned), t1 taskset cpu0,
shapes pp128/pp512 gen128 (tg128/tg512), rounds 15.
Label [GH Actions AMD <model> <gen> t1]. Compiler pin
f7dca19 (ci.yml current). No VM HF downloads, no
RunPod spend.
