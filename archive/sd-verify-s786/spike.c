// s786 spike: batched verify dot-form, exact integer, [VM t1].
// W int8 [ROWS x COLS] streamed once; m activation rows x_m[COLS]
// (cache-resident, like cols=1024 activations in 0.6B); y_m[r]=dot.
// c(m)=T(m)/T(1). Checksums: batched y must equal single-pass y per row.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define COLS 4096
#define ROWS 65536 /* 256 MiB of int8 weights */
static int8_t *W;
static int8_t X[9][COLS];
static int32_t Y[9][ROWS];

static double now_s(void) {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
#define PASS(M)                                                        \
  static void pass_##M(void) {                                         \
    for (int r = 0; r < ROWS; r++) {                                   \
      const int8_t *w = W + (size_t)r * COLS;                          \
      int32_t acc[M] = {0};                                            \
      for (int j = 0; j < COLS; j++)                                   \
        for (int m = 0; m < M; m++) acc[m] += (int)w[j] * X[m][j];    \
      for (int m = 0; m < M; m++) Y[m][r] = acc[m];                    \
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
    W[i] = (int8_t)(s >> 56);
  }
  for (int m = 0; m < 9; m++)
    for (int j = 0; j < COLS; j++) {
      s = s * 6364136223846793005ULL + 1442695040888963407ULL;
      X[m][j] = (int8_t)(s >> 56);
    }
  const int ms[] = {1, 2, 3, 5, 9};
  // exactness: batched m=9 rows vs single passes with each X[m] as X[0]
  pass_9();
  static int32_t ref[9][ROWS];
  memcpy(ref, Y, sizeof ref);
  int8_t x0[COLS]; memcpy(x0, X[0], COLS);
  for (int m = 0; m < 9; m++) {
    memcpy(X[0], X[m], COLS); pass_1();
    if (memcmp(Y[0], ref[m], ROWS * 4)) { printf("MISMATCH m=%d\n", m); return 2; }
  }
  memcpy(X[0], x0, COLS);
  printf("exact: batched m=9 == 9 single passes, all %d rows x 9\n", ROWS);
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
           "MACs=%.2f G/s\n", m, best[m] * 1e3, best[m] / best[1],
           (double)ROWS * COLS / best[m] / 1e9,
           (double)m * ROWS * COLS / best[m] / 1e9);
  }
  return 0;
}
