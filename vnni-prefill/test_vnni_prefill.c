/* Oracle tests: bitwise vs per-token T=1, f64 oracle, canary,
 * bad-arg rejection. Types 4+6, tails incl padded remainders. */
#include "vnni_prefill.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t st = 4242;
static uint32_t rnd(void) {
  st = st * 1664525u + 1013904223u;
  return st >> 24;
}
static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; \
  printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); \
  putchar('\n'); } } while (0)

static void run_case(int type, int rows, int cols) {
  int blocks = cols / 256, Tmax = 129;
  uint8_t *u = malloc((size_t)rows * cols);
  uint8_t *sc = malloc((size_t)rows * blocks * 16);
  uint8_t *mn = malloc((size_t)rows * blocks * 8);
  float *d = malloc((size_t)rows * blocks * 4);
  float *dmin = malloc((size_t)rows * blocks * 4);
  int8_t *qs = malloc((size_t)Tmax * cols);
  float *ad = malloc((size_t)Tmax * blocks * 4);
  for (size_t i = 0; i < (size_t)rows * cols; i++)
    u[i] = rnd() & (type == 4 ? 15 : 63);
  for (size_t i = 0; i < (size_t)rows * blocks * 16; i++)
    sc[i] = type == 4 ? (rnd() & 63) : (uint8_t)(rnd() & 255);
  for (size_t i = 0; i < (size_t)rows * blocks * 8; i++)
    mn[i] = rnd() & 63;
  for (size_t i = 0; i < (size_t)rows * blocks; i++) {
    d[i] = 0.001f * (1 + (rnd() & 15));
    dmin[i] = 0.001f * (1 + (rnd() & 15));
  }
  for (size_t i = 0; i < (size_t)Tmax * cols; i++)
    qs[i] = (int8_t)((int)(rnd() % 255) - 127);
  for (size_t i = 0; i < (size_t)Tmax * blocks; i++)
    ad[i] = 0.01f * (1 + (rnd() & 7));
  VnniPfMat *m = vnni_prefill_create(type, rows, cols, u, sc,
                                     type == 4 ? mn : NULL, d,
                                     type == 4 ? dmin : NULL);
  CHECK(m != NULL, "create type=%d %dx%d", type, rows, cols);
  if (!m) return;
  const int Ts[] = {1,2,3,4,5,6,7,8,9,12,15,16,17,24,31,32,33,
                    63,64,65,127,128,129};
  for (size_t ti = 0; ti < sizeof(Ts) / sizeof(Ts[0]); ti++) {
    int T = Ts[ti];
    float *out = malloc(((size_t)rows * T + 16) * 4);
    float *ref = malloc((size_t)rows * T * 4);
    for (int i = 0; i < 16; i++) out[rows * T + i] = 12345.0f;
    CHECK(vnni_prefill_matmat(m, qs, ad, T, out) == 0,
          "matmat T=%d", T);
    for (int t = 0; t < T; t++) { /* per-token reference */
      float col[512];
      CHECK(vnni_prefill_matmat(m, qs + (size_t)t * cols,
                                ad + (size_t)t * blocks, 1, col) == 0,
            "matmat T=1");
      for (int r = 0; r < rows; r++) ref[(size_t)r * T + t] = col[r];
    }
    CHECK(memcmp(out, ref, (size_t)rows * T * 4) == 0,
          "bitwise type=%d %dx%d T=%d", type, rows, cols, T);
    for (int i = 0; i < 16; i++)
      CHECK(out[rows * T + i] == 12345.0f, "canary T=%d", T);
    if (T == 37 || T == 129) { /* f64 oracle, all rows/tokens */
      double md = 0;
      for (int r = 0; r < rows; r++)
        for (int t = 0; t < T; t++) {
          double want = 0;
          for (int blk = 0; blk < blocks; blk++) {
            int64_t S = 0, M = 0;
            int J = type == 4 ? 8 : 16, subw = type == 4 ? 32 : 16;
            for (int j = 0; j < J; j++) {
              int64_t dot = 0, bs = 0;
              for (int c = 0; c < subw; c++) {
                int col = blk * 256 + j * subw + c;
                dot += (int64_t)u[(size_t)r * cols + col] *
                       qs[(size_t)t * cols + col];
                bs += qs[(size_t)t * cols + col];
              }
              int64_t s = type == 4
                  ? sc[((size_t)r * blocks + blk) * 16 + j]
                  : (int8_t)sc[((size_t)r * blocks + blk) * 16 + j];
              S += type == 4 ? s * dot : s * (dot - 32 * bs);
              if (type == 4)
                M += (int64_t)mn[((size_t)r * blocks + blk) * 8 + j] * bs;
            }
            want += (double)ad[(size_t)t * blocks + blk] *
                    ((double)d[(size_t)r * blocks + blk] * (double)S -
                     (type == 4 ? (double)dmin[(size_t)r * blocks + blk] *
                                      (double)M : 0));
          }
          double diff = fabs(want - out[(size_t)r * T + t]);
          if (diff > md) md = diff;
        }
      printf("oracle type=%d %dx%d T=%d max_abs_diff=%.3g\n",
             type, rows, cols, T, md);
      CHECK(md <= 1e-3, "oracle diff %g", md);
    }
    free(out); free(ref);
  }
  /* bad args */
  float dummy[16];
  CHECK(vnni_prefill_matmat(m, qs, ad, 0, dummy) == -1, "T=0");
  CHECK(vnni_prefill_matmat(NULL, qs, ad, 1, dummy) == -1, "NULL m");
  float bad_ad[64];
  for (int i = 0; i < 64; i++) bad_ad[i] = NAN;
  CHECK(vnni_prefill_matmat(m, qs, bad_ad, 1, dummy) == -1, "NaN ad");
  vnni_prefill_free(m);
  free(u); free(sc); free(mn); free(d); free(dmin); free(qs); free(ad);
}

int main(void) {
  if (!vnni_prefill_supported()) {
    printf("SKIP no AVX512-VNNI\n");
    return 0;
  }
  CHECK(vnni_prefill_min_t() == 4, "min_t");
  run_case(4, 16, 256);
  run_case(4, 32, 512);
  run_case(4, 64, 1024);
  run_case(6, 16, 256);
  run_case(6, 48, 768);
  /* create rejections */
  uint8_t u[16 * 256] = {0}, sc[16 * 16] = {0}, mn[16 * 8] = {0};
  float d[16] = {0}, dmin[16] = {0};
  for (int i = 0; i < 16; i++) d[i] = dmin[i] = 0.01f;
  CHECK(vnni_prefill_create(5, 16, 256, u, sc, mn, d, dmin) == NULL,
        "type 5");
  CHECK(vnni_prefill_create(4, 15, 256, u, sc, mn, d, dmin) == NULL,
        "rows%%16");
  CHECK(vnni_prefill_create(4, 16, 128, u, sc, mn, d, dmin) == NULL,
        "cols%%256");
  u[0] = 16;
  CHECK(vnni_prefill_create(4, 16, 256, u, sc, mn, d, dmin) == NULL,
        "u range");
  u[0] = 0; sc[0] = 64;
  CHECK(vnni_prefill_create(4, 16, 256, u, sc, mn, d, dmin) == NULL,
        "sc range");
  sc[0] = 0; d[0] = INFINITY;
  CHECK(vnni_prefill_create(4, 16, 256, u, sc, mn, d, dmin) == NULL,
        "d finite");
  printf(fails ? "FAILURES %d\n" : "ALL PASS\n", fails);
  return fails != 0;
}
