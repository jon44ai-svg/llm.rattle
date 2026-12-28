/* Paired stream bench [VM t1]: matmat vs per-token T=1 loop,
 * 28 distinct 2048x1024 Q4 tensors, interleaved AB/BA rounds. */
#define _GNU_SOURCE
#include "vnni_prefill.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROWS 2048
#define COLS 1024
#define NTENS 28
#define TMAX 129
static uint32_t st = 1337;
static uint32_t rnd(void) {
  st = st * 1664525u + 1013904223u;
  return st >> 24;
}
static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double med(double *v, int n) {
  qsort(v, n, sizeof(double), cmp_d);
  return v[n / 2];
}

int main(void) {
  if (!vnni_prefill_supported()) { printf("SKIP\n"); return 0; }
  int blocks = COLS / 256;
  VnniPfMat *mats[NTENS];
  for (int tn = 0; tn < NTENS; tn++) {
    uint8_t *u = malloc((size_t)ROWS * COLS);
    uint8_t *sc = malloc((size_t)ROWS * blocks * 16);
    uint8_t *mn = malloc((size_t)ROWS * blocks * 8);
    float *d = malloc((size_t)ROWS * blocks * 4);
    float *dmin = malloc((size_t)ROWS * blocks * 4);
    for (size_t i = 0; i < (size_t)ROWS * COLS; i++) u[i] = rnd() & 15;
    for (size_t i = 0; i < (size_t)ROWS * blocks * 16; i++)
      sc[i] = rnd() & 63;
    for (size_t i = 0; i < (size_t)ROWS * blocks * 8; i++)
      mn[i] = rnd() & 63;
    for (size_t i = 0; i < (size_t)ROWS * blocks; i++) {
      d[i] = 0.001f * (1 + (rnd() & 15));
      dmin[i] = 0.001f * (1 + (rnd() & 15));
    }
    mats[tn] = vnni_prefill_create(4, ROWS, COLS, u, sc, mn, d, dmin);
    if (!mats[tn]) { printf("create fail\n"); return 2; }
    free(u); free(sc); free(mn); free(d); free(dmin);
  }
  int8_t *qs = malloc((size_t)TMAX * COLS);
  float *ad = malloc((size_t)TMAX * blocks * 4);
  float *out = malloc((size_t)ROWS * TMAX * 4);
  float *ref = malloc((size_t)ROWS * TMAX * 4);
  for (size_t i = 0; i < (size_t)TMAX * COLS; i++)
    qs[i] = (int8_t)((int)(rnd() % 255) - 127);
  for (size_t i = 0; i < (size_t)TMAX * blocks; i++)
    ad[i] = 0.01f * (1 + (rnd() & 7));
  const int Ts[] = {128, 127, 129, 7, 4};
  const int rounds = getenv("ROUNDS") ? atoi(getenv("ROUNDS")) : 7;
  for (size_t ti = 0; ti < sizeof(Ts) / sizeof(Ts[0]); ti++) {
    int T = Ts[ti];
    /* exactness spot gate before timing */
    vnni_prefill_matmat(mats[0], qs, ad, T, out);
    for (int t = 0; t < T; t++) {
      float col[ROWS];
      vnni_prefill_matmat(mats[0], qs + (size_t)t * COLS,
                          ad + (size_t)t * blocks, 1, col);
      for (int r = 0; r < ROWS; r++) ref[(size_t)r * T + t] = col[r];
    }
    if (memcmp(out, ref, (size_t)ROWS * T * 4)) {
      printf("EXACTNESS FAIL T=%d\n", T);
      return 1;
    }
    double ta[16], tb[16], ratio[16];
    for (int round = 0; round < rounds; round++) {
      for (int ab = 0; ab < 2; ab++) {
        int blocked_first = (round % 2 == 0) == (ab == 0);
        double t0 = now_ms();
        if (blocked_first) {
          for (int tn = 0; tn < NTENS; tn++)
            vnni_prefill_matmat(mats[tn], qs, ad, T, out);
          ta[round] = now_ms() - t0;
        } else {
          for (int tn = 0; tn < NTENS; tn++)
            for (int t = 0; t < T; t++) {
              float col[ROWS];
              vnni_prefill_matmat(mats[tn], qs + (size_t)t * COLS,
                                  ad + (size_t)t * blocks, 1, col);
              for (int r = 0; r < ROWS; r++)
                out[(size_t)r * T + t] = col[r];
            }
          tb[round] = now_ms() - t0;
        }
      }
      ratio[round] = tb[round] / ta[round];
    }
    double elems = (double)NTENS * ROWS * COLS * T;
    double ma = med(ta, rounds), mb = med(tb, rounds);
    double mr = med(ratio, rounds);
    printf("bench T=%d rounds=%d blocked_ms=%.3f gelem_s=%.3f "
           "pertoken_ms=%.3f paired_vs_pertoken=%.3f [%.3f..%.3f]\n",
           T, rounds, ma, elems / ma / 1e6, mb, mr, ratio[0],
           ratio[rounds - 1]);
  }
  printf("sink=%f\n", out[0]);
  return 0;
}
