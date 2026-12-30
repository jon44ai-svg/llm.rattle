/* s731 unit tests: cpu_gen.h mapping incl Jon's 3450U,
 * EPYC 7763/7D13 (Zen3), 9D64-class Genoa (Zen4),
 * 9V45/9V74-class Turin (Zen5), Xeon sample, unknown.
 * Build+run: cc -O2 -Wall -Wextra -o /tmp/test_cpu_gen
 * test_cpu_gen.c && /tmp/test_cpu_gen */
#include "cpu_gen.h"
#include <stdio.h>
#include <string.h>

static int fails, total;
static void check(const char *label, const char *vendor,
                  unsigned fam, unsigned model,
                  enum cpu_gen want_gen, int want_on) {
  char v[12];
  memset(v, 0, sizeof v);
  memcpy(v, vendor, strlen(vendor) < 12 ? strlen(vendor) : 12);
  enum cpu_gen g = cpu_gen_classify(v, fam, model);
  int on = cpu_gen_btile_on(g);
  total++;
  int ok = g == want_gen && on == want_on;
  if (!ok) fails++;
  printf("%s %-28s fam%02xh model %02xh -> %s cap=%s\n",
         ok ? "PASS" : "FAIL", label, fam, model,
         cpu_gen_name(g), on ? "on" : "off");
}

int main(void) {
  const char *amd = "AuthenticAMD", *intel = "GenuineIntel";
  /* Jon's PC: Ryzen 5 3450U, Zen+ Picasso fam17h 0x18. */
  check("Ryzen5-3450U", amd, 0x17, 0x18, CPU_GEN_ZEN, 0);
  check("EPYC-7763-Milan", amd, 0x19, 0x01, CPU_GEN_ZEN3, 0);
  check("EPYC-7D13-Milan", amd, 0x19, 0x01, CPU_GEN_ZEN3, 0);
  check("Ryzen9-5950X-Vermeer", amd, 0x19, 0x21, CPU_GEN_ZEN3, 0);
  check("Ryzen7-6800H-Rembrandt", amd, 0x19, 0x44, CPU_GEN_ZEN3, 0);
  check("EPYC-9D64-Genoa-class", amd, 0x19, 0x11, CPU_GEN_ZEN4, 1);
  check("EPYC-9654-Genoa", amd, 0x19, 0x11, CPU_GEN_ZEN4, 1);
  check("Ryzen9-7950X-Raphael", amd, 0x19, 0x61, CPU_GEN_ZEN4, 1);
  check("Ryzen7-7840U-Phoenix", amd, 0x19, 0x74, CPU_GEN_ZEN4, 1);
  check("EPYC-9754-Bergamo-Zen4c", amd, 0x19, 0xa0, CPU_GEN_ZEN4, 1);
  check("EPYC-9V45-Turin-class", amd, 0x1a, 0x02, CPU_GEN_ZEN5, 1);
  check("EPYC-9V74-Turin-class", amd, 0x1a, 0x02, CPU_GEN_ZEN5, 1);
  check("EPYC-9755-Turin", amd, 0x1a, 0x02, CPU_GEN_ZEN5, 1);
  check("Ryzen9-9950X-GraniteRidge", amd, 0x1a, 0x44, CPU_GEN_ZEN5, 1);
  check("RyzenAI9-StrixPoint", amd, 0x1a, 0x24, CPU_GEN_ZEN5, 1);
  check("EPYC-7742-Rome-Zen2", amd, 0x17, 0x31, CPU_GEN_ZEN2, 0);
  check("Xeon-8321HC", intel, 0x06, 0x55, CPU_GEN_INTEL, 0);
  check("Xeon-8573C", intel, 0x06, 0xcf, CPU_GEN_INTEL, 0);
  check("unknown-vendor", "CentaurHauls", 0x19, 0x11, CPU_GEN_UNKNOWN, 0);
  check("amd-fam19h-unlisted", amd, 0x19, 0xb0, CPU_GEN_UNKNOWN, 0);
  check("amd-fam1ah-unlisted-zen6?", amd, 0x1a, 0x50, CPU_GEN_UNKNOWN, 0);
  check("amd-fam17h-unlisted", amd, 0x17, 0x92, CPU_GEN_UNKNOWN, 0);
  check("amd-future-family", amd, 0x1b, 0x01, CPU_GEN_UNKNOWN, 0);
  check("empty-vendor", "", 0x19, 0x11, CPU_GEN_UNKNOWN, 0);
  printf("%d/%d %s\n", total - fails, total,
         fails ? "FAIL" : "ALL PASS");
  return fails ? 1 : 0;
}
