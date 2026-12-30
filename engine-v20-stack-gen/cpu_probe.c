/* s731: print this host's CPUID vendor/family/model,
 * generation class and resolved B-tile decision.
 * cc -O2 -o /tmp/cpu_probe cpu_probe.c vnni_prefill.c
 * (vnni_prefill.c needs -march=x86-64-v2; probe only
 * calls vnni_prefill_btile_on, no AVX512 executed). */
#include "cpu_gen.h"
#include "vnni_prefill.h"
#include <cpuid.h>
#include <stdio.h>
#include <string.h>
int main(void) {
  unsigned eax, ebx, ecx, edx;
  char vendor[13] = {0};
  unsigned family = 0, model = 0;
  if (__get_cpuid(0, &eax, &ebx, &ecx, &edx)) {
    memcpy(vendor, &ebx, 4);
    memcpy(vendor + 4, &edx, 4);
    memcpy(vendor + 8, &ecx, 4);
    unsigned a1, b1, c1, d1;
    if (__get_cpuid(1, &a1, &b1, &c1, &d1)) {
      family = ((a1 >> 8) & 0xf) + ((a1 >> 20) & 0xff);
      model = ((a1 >> 4) & 0xf) + (((a1 >> 16) & 0xf) << 4);
    }
  }
  enum cpu_gen g = cpu_gen_classify(vendor, family, model);
  printf("vendor=%s family=0x%02x model=0x%02x gen=%s "
         "btile_auto=%s btile_resolved=%s\n",
         vendor, family, model, cpu_gen_name(g),
         cpu_gen_btile_on(g) ? "on" : "off",
         vnni_prefill_btile_on() ? "on" : "off");
  return 0;
}
