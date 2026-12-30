# engine-v20-stack-gen — stack + host-generation dispatch (s722)

Candidate only; shipped stays `engine-v20-residue`, no
flip in s722/s723. Hypotheses + per-host gates:
`bench-host-gen/README.md` (pre-registered 2026-12-31).

Composition: `engine-v20-stack` (s697 B-tile cap + s709
diet2, identity/KL exact) with the AMD-vendor cap check
in `vnni_prefill.c` replaced by CPUID generation
dispatch (`cpu_gen.h`):

- Cap B8 Q4 / B4 Q6 ON: AMD Zen4 (fam19h 0x10-0x1f,
  0x60-0xaf incl Zen4c) + Zen5 (fam1ah 0x00-0x2f,
  0x40-0x4f, 0x70-0x7f). Mapping = Linux kernel
  Zen-generation table + FreeBSD 1ah ranges.
- Cap OFF (shipped lane16 + diet2): Zen3 (fam19h
  0x00-0x0f, 0x20-0x5f), Zen/Zen+/Zen2 (fam17h),
  Intel, unknown vendor/family/model (incl unlisted
  fam1ah = future Zen6 until priced).
- `RATTLE_BTILE=on|off` forces the cap (identity tests
  both paths on one host); unset = dispatch.
- `engine.rt` byte-identical to stack; decode TU
  byte-identical to shipped residue; only
  `vnni_prefill.c/.h` + new `cpu_gen.h` differ.

Why: cap pp gain ~1.19-1.20x on Zen5-class EPYC
9V45/9V74 [GH Actions t1] vs ~1.02x diet2-only on Zen3
EPYC 7763 (no AVX512-VNNI; TU never engages) and
0.968-0.982 on Xeon pre-vendor-cap. Vendor dispatch
enabled the cap where it earns nothing.

Tests: `test_cpu_gen.c` 24/24 (3450U fam17h/0x18 off,
7763/7D13 fam19h/0x01 off, 9D64-class Genoa
fam19h/0x11 on, 9V45/9V74-class Turin fam1ah/0x02 on,
Xeon off, unknown off). `cpu_probe.c` prints host
class + resolved decision. Identity/KL: `check.py` +
`kl_parity.py` under RATTLE_BTILE=on/off/auto.

## Hypotheses checked

Filled after s723 bench; see bench-host-gen/README.md.
