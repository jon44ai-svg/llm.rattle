// s786 spike 2: dot-form (AVX-512 VNNI vpdpbusd) batched verify, exact.
// W u8 [ROWS x COLS] streamed once; m s8 activation rows; y_m[r] exact
// int32 dot. c(m)=T(m)/T(1) [VM t1, taskset]. This is the DEAD-ENDS #10
// reopen form ("dot-form (VNNI/tlane) verify clearing c(k=4)<=2.2"):
// here k=4 => m=5 rows. Scalar int8 form (spike.c) is the control.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define COLS 4096
#define ROWS 65536 /* 256 MiB u8 weights */
static uint8_t *W;
static int8_t X[9][COLS];
static int32_t Y[9][ROWS];

static double now_s(void) {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
#define PASS(M)                                                        \
  static void pass_##M(void) {                                         \
    for (int r = 0; r < ROWS; r++) {                                   \
      const uint8_t *w = W + (size_t)r * COLS;                         \
      __m512i acc[M];                                                  \
      for (int m = 0; m < M; m++) acc[m] = _mm512_setzero_si512();     \
      for (int j = 0; j < COLS; j += 64) {                             \
        __m512i wv = _mm512_loadu_si512(w + j);                        \
        for (int m = 0; m < M; m++)                                    \
          acc[m] = _mm512_dpbusd_epi32(                                \
              acc[m], wv, _mm512_loadu_si512(X[m] + j));               \
      }                                                                \
      for (int m = 0; m < M; m++) Y[m][r] = _mm512_reduce_add_epi32(acc[m]); \
    }                                                                  \
  }
PASS(1) PASS(2) PASS(3) PASS(5) PASS(9)
static void (*passes[10])(void) = {0, pass_1, pass_2, pass_3, 0,
                                   pass_5, 0, 0, 0, pass_9};

int main(void) {
  W = malloc((size_t)ROWS * COLS);
  if (!W) return 1;
  uint64_t s = 0x9e3779b97f4a7c15ULL;
  for (size_t i = 0; i < (size_t)ROWS * COLS; i++) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    W[i] = (uint8_t)(s >> 56);
  }
  for (int m = 0; m < 9; m++)
    for (int j = 0; j < COLS; j++) {
      s = s * 6364136223846793005ULL + 1442695040888963407ULL;
      X[m][j] = (int8_t)(s >> 56);
    }
  // exactness vs scalar u8*s8 reference, all rows, m=9 batched
  pass_9();
  for (int m = 0; m < 9; m++)
    for (int r = 0; r < ROWS; r++) {
      int64_t ref = 0;
      const uint8_t *w = W + (size_t)r * COLS;
      for (int j = 0; j < COLS; j++) ref += (int)w[j] * X[m][j];
      if (ref != Y[m][r]) { printf("MISMATCH m=%d r=%d\n", m, r); return 2; }
    }
  printf("exact: VNNI batched m=9 == scalar reference, %d rows x 9\n", ROWS);
  const int ms[] = {1, 2, 3, 5, 9};
  double best[10] = {0};
  for (int rep = 0; rep < 7; rep++)
    for (int i = 0; i < 5; i++) {
      int m = ms[i];
      double t0 = now_s(); passes[m](); double dt = now_s() - t0;
      if (!best[m] || dt < best[m]) best[m] = dt;
      volatile int32_t sink = Y[0][rep]; (void)sink;
    }
  for (int i = 0; i < 5; i++) {
    int m = ms[i];
    printf("m=%d best=%.3f ms  c(m)=%.3f  weight-stream=%.2f GB/s  "
           "MACs=%.1f G/s\n", m, best[m] * 1e3, best[m] / best[1],
           (double)ROWS * COLS / best[m] / 1e9,
           (double)m * ROWS * COLS / best[m] / 1e9);
  }
  return 0;
}
