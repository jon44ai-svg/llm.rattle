/* s675 exactness: bsums ABI vs recompute, bitwise; adversarial
 * bsums must change output (proves ABI is consumed).
 * Build: cc -O2 -march=x86-64-v2 -ffp-contract=off \
 *   test_bsums.c vnni_prefill.c -lm -o /tmp/test_bsums */
#include "vnni_prefill.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned rng = 12345;
static unsigned rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }

int main(void) {
  if (!vnni_prefill_supported()) { printf("SKIP no VNNI\n"); return 0; }
  int fails = 0;
  for (int type = 4; type <= 6; type += 2) {
    int rows = 32, cols = 512, blocks = cols / 256;
    uint8_t *u = malloc((size_t)rows * cols);
    uint8_t *sc = malloc((size_t)rows * blocks * 16);
    uint8_t *mn = malloc((size_t)rows * blocks * 8);
    float *d = malloc((size_t)rows * blocks * 4);
    float *dmin = malloc((size_t)rows * blocks * 4);
    for (size_t i = 0; i < (size_t)rows * cols; i++)
      u[i] = rnd() % (type == 4 ? 16 : 64);
    for (size_t i = 0; i < (size_t)rows * blocks * 16; i++)
      sc[i] = type == 4 ? rnd() % 64 : (uint8_t)(1 + rnd() % 8);
    for (size_t i = 0; i < (size_t)rows * blocks * 8; i++)
      mn[i] = 1 + rnd() % 63;
    for (size_t i = 0; i < (size_t)rows * blocks; i++) {
      d[i] = 0.001f * (1 + rnd() % 10);
      dmin[i] = 0.0005f * (1 + rnd() % 10);
    }
    VnniPfMat *m = vnni_prefill_create(type, rows, cols, u, sc, mn, d, dmin);
    if (!m) { printf("FAIL create type%d\n", type); return 1; }
    int Ts[] = {1, 2, 3, 4, 5, 6, 7, 8, 16, 31, 32, 35, 37, 128};
    for (size_t ti = 0; ti < sizeof Ts / sizeof Ts[0]; ti++) {
      int T = Ts[ti];
      int8_t *qs = malloc((size_t)T * cols);
      float *ad = malloc((size_t)T * blocks * 4);
      int16_t *bs = malloc((size_t)T * blocks * 16 * 2);
      float *o1 = malloc((size_t)rows * T * 4);
      float *o2 = malloc((size_t)rows * T * 4);
      for (size_t i = 0; i < (size_t)T * cols; i++)
        qs[i] = (int8_t)((int)(rnd() % 255) - 127);
      for (int t = 0; t < T; t++)
        for (int b = 0; b < blocks; b++) {
          ad[t * blocks + b] = 0.01f * (1 + rnd() % 5);
          for (int j = 0; j < 16; j++) {
            int s = 0;
            for (int k = 0; k < 16; k++)
              s += qs[(size_t)t * cols + b * 256 + j * 16 + k];
            bs[(t * blocks + b) * 16 + j] = (int16_t)s;
          }
        }
      int rc1 = vnni_prefill_matmat(m, qs, ad, T, o1);
      int rc2 = vnni_prefill_matmat_bs(m, qs, ad, bs, T, o2);
      int same = rc1 == 0 && rc2 == 0 &&
                 memcmp(o1, o2, (size_t)rows * T * 4) == 0;
      printf("type%d T=%d bsums-vs-recompute %s\n", type, T,
             same ? "BITWISE" : "FAIL");
      if (!same) fails++;
      /* adversarial: corrupt one bsum, output must move */
      bs[0] += 100;
      vnni_prefill_matmat_bs(m, qs, ad, bs, T, o2);
      int moved = memcmp(o1, o2, (size_t)rows * T * 4) != 0;
      printf("type%d T=%d adversarial-bsum %s\n", type, T,
             moved ? "MOVES" : "FAIL-IGNORED");
      if (!moved) fails++;
      free(qs); free(ad); free(bs); free(o1); free(o2);
    }
    vnni_prefill_free(m);
    free(u); free(sc); free(mn); free(d); free(dmin);
  }
  printf(fails ? "FAILURES %d\n" : "ALL PASS\n", fails);
  return fails != 0;
}
