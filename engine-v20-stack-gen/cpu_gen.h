/* s731 host-generation dispatch: pure CPUID vendor/family/
 * model -> generation + B-tile cap decision. No cpuid here
 * (caller reads leaf 0 vendor + leaf 1 family/model), so
 * the mapping is unit-testable on any host
 * (test_cpu_gen.c). UNPROVED foreign C, same TU family.
 *
 * Mapping = Linux kernel Zen-generation table
 * (arch/x86/kernel/cpu/amd.c, X86_FEATURE_ZEN*):
 *   fam17h: Zen/Zen+ 0x00-0x2f,0x50-0x5f;
 *           Zen2     0x30-0x4f,0x60-0x7f,0x90-0x91,0xa0-0xaf
 *   fam19h: Zen3     0x00-0x0f,0x20-0x5f;
 *           Zen4     0x10-0x1f,0x60-0xaf (incl Zen4c Bergamo
 *           0xa0-0xaf, Phoenix/HawkPoint 0x70-0x7f)
 *   fam1ah: Zen5     0x00-0x0f,0x20-0x2f,0x40-0x4f,0x70-0x7f
 *           (kernel) + 0x10-0x1f Turin-class (FreeBSD
 *           amdtemp 1ah ranges; EPYC 9005 models 0x00-0x2f)
 * Unlisted family/model = UNKNOWN -> cap OFF (conservative
 * shipped lane16 form). Future Zen6 (fam1ah unlisted
 * models) stays off until priced.
 *
 * Cap ON only Zen4/Zen5: the AVX512-VNNI classes where
 * s697/s701/s720 measured the B8/B4 tile cap positive
 * (EPYC 9V45/9V74 Zen5-class pp128 ~1.19-1.20). Zen3
 * (EPYC 7763) measured ~1.02 diet2-only and lacks
 * AVX512-VNNI, so the TU never engages there; cap-off
 * also covers hypervisors masking family/model. Intel
 * measured cap-negative (Xeon pp128 0.968-0.982
 * pre-vendor-cap) -> off. */
#ifndef CPU_GEN_H
#define CPU_GEN_H

enum cpu_gen {
  CPU_GEN_UNKNOWN = 0,
  CPU_GEN_INTEL,
  CPU_GEN_ZEN,   /* Zen / Zen+ (fam17h) */
  CPU_GEN_ZEN2,
  CPU_GEN_ZEN3,
  CPU_GEN_ZEN4,  /* incl Zen4c */
  CPU_GEN_ZEN5   /* incl Zen5c */
};

/* vendor: 12-char CPUID leaf-0 string, not NUL-terminated
 * requirement (reads exactly 12 bytes). family/model:
 * effective values (base+extended) from leaf 1 EAX. */
static inline enum cpu_gen cpu_gen_classify(const char vendor[12],
                                            unsigned family,
                                            unsigned model) {
  static const char amd[12] = {'A','u','t','h','e','n','t','i','c','A','M','D'};
  static const char intel[12] = {'G','e','n','u','i','n','e','I','n','t','e','l'};
  int is_amd = 1, is_intel = 1;
  for (int i = 0; i < 12; i++) {
    if (vendor[i] != amd[i]) is_amd = 0;
    if (vendor[i] != intel[i]) is_intel = 0;
  }
  if (is_intel) return CPU_GEN_INTEL;
  if (!is_amd) return CPU_GEN_UNKNOWN;
  switch (family) {
  case 0x17:
    if (model <= 0x2f || (model >= 0x50 && model <= 0x5f))
      return CPU_GEN_ZEN;
    if ((model >= 0x30 && model <= 0x4f) ||
        (model >= 0x60 && model <= 0x7f) ||
        model == 0x90 || model == 0x91 ||
        (model >= 0xa0 && model <= 0xaf))
      return CPU_GEN_ZEN2;
    return CPU_GEN_UNKNOWN;
  case 0x19:
    if (model <= 0x0f || (model >= 0x20 && model <= 0x5f))
      return CPU_GEN_ZEN3;
    if ((model >= 0x10 && model <= 0x1f) ||
        (model >= 0x60 && model <= 0xaf))
      return CPU_GEN_ZEN4;
    return CPU_GEN_UNKNOWN;
  case 0x1a:
    if (model <= 0x2f || (model >= 0x40 && model <= 0x4f) ||
        (model >= 0x70 && model <= 0x7f))
      return CPU_GEN_ZEN5;
    return CPU_GEN_UNKNOWN;
  default:
    return CPU_GEN_UNKNOWN;
  }
}

/* 1 = B-tile cap B8 Q4 / B4 Q6; 0 = shipped lane16. */
static inline int cpu_gen_btile_on(enum cpu_gen g) {
  return g == CPU_GEN_ZEN4 || g == CPU_GEN_ZEN5;
}

static inline const char *cpu_gen_name(enum cpu_gen g) {
  switch (g) {
  case CPU_GEN_INTEL: return "Intel";
  case CPU_GEN_ZEN: return "Zen/Zen+";
  case CPU_GEN_ZEN2: return "Zen2";
  case CPU_GEN_ZEN3: return "Zen3";
  case CPU_GEN_ZEN4: return "Zen4";
  case CPU_GEN_ZEN5: return "Zen5";
  default: return "unknown";
  }
}
#endif
