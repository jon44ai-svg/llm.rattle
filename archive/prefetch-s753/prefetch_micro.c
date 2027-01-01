/* s753 prefetch distance sweep on shipped decode shape:
 * verbatim logic engine-v20-residue/vnni_decode.c matvec512
 * (lane=row zmm vpdpbusd, ab broadcast rebuilt per call,
 * same epilogue association) + _mm_prefetch(w+off+DIST,hint)
 * once per gc step. DIST=0 is shipped. UNPROVED spike. */
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
  int type, rows, cols, blocks;
  uint8_t *w, *sc, *mn, *ab;
  float *d, *dmin;
} Mat;
static void *xalloc(size_t n) { return aligned_alloc(64, (n + 63) & ~(size_t)63); }
static uint64_t rng_state = 0x753753753ULL;
static uint32_t rnd(void) {
  rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17; return (uint32_t)(rng_state >> 32);
}
static Mat *build(int type, int rows, int cols) {
  Mat *m = calloc(1, sizeof *m);
  m->type = type; m->rows = rows; m->cols = cols;
  int blocks = cols / 256, J = type == 4 ? 8 : 16;
  m->blocks = blocks;
  size_t gb = (size_t)(rows / 16) * blocks;
  m->w = xalloc((size_t)rows * cols + 65536); /* prefetch pad */
  m->sc = xalloc(gb * J * 16);
  m->mn = type == 4 ? xalloc(gb * 8 * 16) : NULL;
  m->d = xalloc(gb * 64);
  m->dmin = type == 4 ? xalloc(gb * 64) : NULL;
  m->ab = xalloc((size_t)blocks * 64 * 64);
  uint8_t umax = type == 4 ? 15 : 63;
  for (size_t i = 0; i < (size_t)rows * cols; i++) m->w[i] = rnd() % (umax + 1);
  for (size_t i = 0; i < gb * J * 16; i++)
    m->sc[i] = type == 4 ? rnd() % 64 : (uint8_t)((int)(rnd() % 17) - 8);
  if (type == 4) for (size_t i = 0; i < gb * 8 * 16; i++) m->mn[i] = rnd() % 64;
  for (size_t i = 0; i < gb * 16; i++) {
    m->d[i] = 0.001f * (1 + rnd() % 100);
    if (type == 4) m->dmin[i] = 0.001f * (rnd() % 50);
  }
  return m;
}

#define TGT __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
#define GEN(NAME, DIST, HINT)                                                  \
  TGT static void NAME(Mat *m, const int8_t *qs, const float *ad,              \
                       float *out) {                                           \
    const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;             \
    int bsum4[64][8], bsum6[64][16];                                          \
    for (int b = 0; b < m->blocks; b++) {                                      \
      for (int j = 0; j < 16; j++) {                                           \
        int s = 0;                                                             \
        for (int k = 0; k < 16; k++) s += qs[b * 256 + j * 16 + k];            \
        bsum6[b][j] = s;                                                       \
      }                                                                        \
      for (int j = 0; j < 8; j++)                                              \
        bsum4[b][j] = bsum6[b][2 * j] + bsum6[b][2 * j + 1];                   \
      for (int gc = 0; gc < 64; gc++)                                          \
        for (int lane = 0; lane < 16; lane++)                                  \
          memcpy(m->ab + ((size_t)b * 64 + gc) * 64 + lane * 4,                \
                 qs + b * 256 + gc * 4, 4);                                    \
    }                                                                          \
    for (int g16 = 0; g16 < m->rows / 16; g16++) {                             \
      __m512 outv = _mm512_setzero_ps();                                       \
      for (int b = 0; b < m->blocks; b++) {                                    \
        size_t gb = (size_t)g16 * m->blocks + b;                               \
        __m512i S = _mm512_setzero_si512(), M = _mm512_setzero_si512();        \
        for (int j = 0; j < J; j++) {                                          \
          __m512i acc = _mm512_setzero_si512();                                \
          for (int chunk = 0; chunk < C; chunk++) {                            \
            int gc = j * C + chunk;                                            \
            const uint8_t *wp = m->w + (gb * 64 + gc) * 64;                    \
            if (DIST) _mm_prefetch((const char *)(wp + DIST), HINT);           \
            acc = _mm512_dpbusd_epi32(                                         \
                acc, _mm512_loadu_si512(wp),                                   \
                _mm512_loadu_si512(m->ab + ((size_t)b * 64 + gc) * 64));       \
          }                                                                    \
          __m512i scale =                                                      \
              m->type == 4                                                     \
                  ? _mm512_cvtepu8_epi32(_mm_loadu_si128(                      \
                        (const __m128i *)(m->sc + (gb * J + j) * 16)))         \
                  : _mm512_cvtepi8_epi32(_mm_loadu_si128(                      \
                        (const __m128i *)(m->sc + (gb * J + j) * 16)));        \
          if (m->type == 4) {                                                  \
            __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(               \
                (const __m128i *)(m->mn + (gb * 8 + j) * 16)));                \
            S = _mm512_add_epi32(S, _mm512_mullo_epi32(scale, acc));           \
            M = _mm512_add_epi32(                                              \
                M, _mm512_mullo_epi32(minv, _mm512_set1_epi32(bsum4[b][j])));  \
          } else {                                                             \
            S = _mm512_add_epi32(                                              \
                S, _mm512_mullo_epi32(                                         \
                       scale, _mm512_sub_epi32(                                \
                                  acc, _mm512_set1_epi32(32 * bsum6[b][j])))); \
          }                                                                    \
        }                                                                      \
        __m512 dvec = _mm512_loadu_ps(m->d + gb * 16);                         \
        __m512 term =                                                          \
            m->type == 4                                                       \
                ? _mm512_mul_ps(                                               \
                      _mm512_set1_ps(ad[b]),                                   \
                      _mm512_sub_ps(                                           \
                          _mm512_mul_ps(dvec, _mm512_cvtepi32_ps(S)),          \
                          _mm512_mul_ps(                                       \
                              _mm512_loadu_ps(m->dmin + gb * 16),              \
                              _mm512_cvtepi32_ps(M))))                         \
                : _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(ad[b]), dvec),    \
                                _mm512_cvtepi32_ps(S));                        \
        outv = _mm512_add_ps(outv, term);                                      \
      }                                                                        \
      _mm512_storeu_ps(out + g16 * 16, outv);                                  \
    }                                                                          \
  }

GEN(k_d0, 0, _MM_HINT_T1)
GEN(k_512t1, 512, _MM_HINT_T1)
GEN(k_1kt1, 1024, _MM_HINT_T1)
GEN(k_2kt1, 2048, _MM_HINT_T1)
GEN(k_4kt1, 4096, _MM_HINT_T1)
GEN(k_8kt1, 8192, _MM_HINT_T1)
GEN(k_16kt1, 16384, _MM_HINT_T1)
GEN(k_32kt1, 32768, _MM_HINT_T1)
GEN(k_4kt0, 4096, _MM_HINT_T0)
GEN(k_8kt0, 8192, _MM_HINT_T0)
GEN(k_4kt2, 4096, _MM_HINT_T2)
GEN(k_8kt2, 8192, _MM_HINT_T2)
GEN(k_8knta, 8192, _MM_HINT_NTA)
GEN(k_2kt0, 2048, _MM_HINT_T0)
GEN(k_6kt0, 6144, _MM_HINT_T0)
GEN(k_12kt0, 12288, _MM_HINT_T0)

typedef void (*Kernel)(Mat *, const int8_t *, const float *, float *);
static const struct { const char *name; Kernel fn; } ARMS[] = {
    {"d0", k_d0},       {"512t1", k_512t1}, {"1kt1", k_1kt1},
    {"2kt1", k_2kt1},   {"4kt1", k_4kt1},   {"8kt1", k_8kt1},
    {"16kt1", k_16kt1}, {"32kt1", k_32kt1}, {"4kt0", k_4kt0},
    {"8kt0", k_8kt0},   {"4kt2", k_4kt2},   {"8kt2", k_8kt2},
    {"8knta", k_8knta}, {"d0b", k_d0}, {"2kt0", k_2kt0}, {"6kt0", k_6kt0}, {"12kt0", k_12kt0},
};
#define NARMS (int)(sizeof ARMS / sizeof *ARMS)
static double now_s(void) {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}

static int SEL[17], NSEL;
int main(int argc, char **argv) {
  NSEL = NARMS; for (int i = 0; i < NARMS; i++) SEL[i] = i;
  if (argc > 1) { NSEL = 0; char *p = argv[1];
    while (*p) { SEL[NSEL++] = strtol(p, &p, 10); if (*p == ',') p++; } }
  const struct { int type, rows, cols, reps; } SHAPES[] = {
      {4, 3072, 1024, 25}, {4, 1024, 3072, 25},
      {4, 2048, 1024, 40}, {6, 151936, 1024, 1},
  };
  const int ROUNDS = 31;
  for (int si = 0; si < 4; si++) {
    Mat *m = build(SHAPES[si].type, SHAPES[si].rows, SHAPES[si].cols);
    int blocks = m->blocks;
    int8_t *qs = xalloc((size_t)m->cols);
    float *ad = xalloc(blocks * 4), *ref = xalloc(m->rows * 4),
          *out = xalloc(m->rows * 4);
    for (int i = 0; i < m->cols; i++) qs[i] = (int)(rnd() % 255) - 127;
    for (int b = 0; b < blocks; b++) ad[b] = 0.01f * (1 + rnd() % 50);
    ARMS[0].fn(m, qs, ad, ref);
    int ident = 1;
    for (int si2 = 1; si2 < NSEL; si2++) { int a = SEL[si2];
      ARMS[a].fn(m, qs, ad, out);
      if (memcmp(ref, out, m->rows * 4)) ident = 0;
    }
    printf("shape Q%d %dx%d identity=%s\n", m->type, m->rows, m->cols,
           ident ? "BIT-IDENTICAL all arms" : "MISMATCH");
    if (!ident) return 1;
    static double ratio[17][64], base_t[64];
    for (int r = 0; r < ROUNDS; r++) {
      double t[NARMS];
      for (int i = 0; i < NSEL; i++) {
        int a = SEL[(i + r) % NSEL]; /* rotated order */
        double t0 = now_s();
        for (int rep = 0; rep < SHAPES[si].reps; rep++)
          ARMS[a].fn(m, qs, ad, out);
        t[a] = now_s() - t0;
      }
      base_t[r] = t[0];
      for (int a = 0; a < NARMS; a++) ratio[a][r] = t[0] / t[a];
    }
    double bt[64]; memcpy(bt, base_t, sizeof bt);
    qsort(bt, ROUNDS, sizeof(double), cmp_d);
    printf("  d0 median %.3f ms/call (%.2f GB/s w-stream)\n",
           bt[ROUNDS / 2] / SHAPES[si].reps * 1e3,
           (double)m->rows * m->cols / (bt[ROUNDS / 2] / SHAPES[si].reps) / 1e9);
    for (int si2 = 1; si2 < NSEL; si2++) { int a = SEL[si2];
      double v[64]; memcpy(v, ratio[a], sizeof v);
      qsort(v, ROUNDS, sizeof(double), cmp_d);
      printf("  %-6s paired median %.4f  p25 %.4f p75 %.4f\n", ARMS[a].name,
             v[ROUNDS / 2], v[ROUNDS / 4], v[3 * ROUNDS / 4]);
    }
    fflush(stdout);
  }
  return 0;
}
