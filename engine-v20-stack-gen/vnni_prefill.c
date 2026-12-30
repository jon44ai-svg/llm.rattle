/* s416 foreign TU: AVX512-VNNI token-blocked prefill matmat,
 * lane=row epilogue. Extracted from perf-prefill4 lane16
 * (s392-s397); dispatch/tails per s395-s397. UNPROVED.
 * s697: dispatch tile cap B8 Q4 / B4 Q6 (lane16 spills:
 * 4B=64 live zmm vs 32 arch, s677 micro 1.53-1.71x paired
 * exact). BTILE_Q4/Q6 compile-time, 16/16 = shipped form.
 * Per-token arithmetic/order unchanged => bitwise.
 * s701: cap is AMD-only (GH Actions: EPYC pp128 1.2032,
 * Xeon pp128 0.968-0.982); non-AMD keeps lane16.
 * s722: vendor dispatch too coarse (Zen3 EPYC 7763 pp
 * ~1.02 vs Zen5-class 9V45/9V74 ~1.19-1.20): cap now
 * host-generation dispatched, Zen4/Zen5 only, via
 * cpu_gen.h; Zen3/Zen2/Zen/Intel/unknown keep lane16.
 * RATTLE_BTILE=on|off forces cap for identity testing. */
#define _GNU_SOURCE
#include "vnni_prefill.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <cpuid.h>
#include "cpu_gen.h"

#ifndef BTILE_Q4
#define BTILE_Q4 8
#endif
#ifndef BTILE_Q6
#define BTILE_Q6 4
#endif

struct VnniPfMat {
  int type, rows, cols, blocks;
  uint8_t *w, *sc, *mn; /* w[g16][block][gc64][lane16][4k] */
  float *d, *dmin;
  uint8_t *ab; /* decode scratch; struct shared with
                * vnni_decode.c (one handle/layout), keep in sync */
  int8_t *pad_qs; /* scratch: 8 padded act rows */
  float *pad_ad, *pad_out;
  size_t bytes;
};

int vnni_prefill_supported(void) {
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f") != 0 &&
         __builtin_cpu_supports("avx512bw") != 0 &&
         __builtin_cpu_supports("avx512vl") != 0 &&
         __builtin_cpu_supports("avx512vnni") != 0;
}
int vnni_prefill_min_t(void) { return 4; } /* s396 */

static void *xalloc(size_t n) {
  return aligned_alloc(64, (n + 63) & ~(size_t)63);
}

VnniPfMat *vnni_prefill_create(int type, int rows, int cols,
                               const uint8_t *u, const uint8_t *sc,
                               const uint8_t *mn, const float *d,
                               const float *dmin) {
  if (!vnni_prefill_supported()) return NULL;
  if ((type != 4 && type != 6) || rows <= 0 || cols <= 0 ||
      rows % 16 || cols % 256 || !u || !sc || !d ||
      (type == 4 && (!mn || !dmin)))
    return NULL;
  int blocks = cols / 256, J = type == 4 ? 8 : 16;
  uint8_t umax = type == 4 ? 15 : 63;
  for (size_t i = 0; i < (size_t)rows * cols; i++)
    if (u[i] > umax) return NULL;
  if (type == 4) {
    for (int r = 0; r < rows; r++)
      for (int b = 0; b < blocks; b++)
        for (int j = 0; j < 8; j++)
          if (sc[((size_t)r * blocks + b) * 16 + j] > 63)
            return NULL;
    for (size_t i = 0; i < (size_t)rows * blocks * 8; i++)
      if (mn[i] > 63) return NULL;
  }
  for (size_t i = 0; i < (size_t)rows * blocks; i++)
    if (!isfinite(d[i]) || (type == 4 && !isfinite(dmin[i])))
      return NULL;
  VnniPfMat *m = calloc(1, sizeof *m);
  if (!m) return NULL;
  m->type = type; m->rows = rows; m->cols = cols;
  m->blocks = blocks;
  size_t gb = (size_t)(rows / 16) * blocks;
  m->w = xalloc((size_t)rows * cols);
  m->sc = xalloc(gb * J * 16);
  m->mn = type == 4 ? xalloc(gb * 8 * 16) : NULL;
  m->d = xalloc(gb * 16 * 4);
  m->dmin = type == 4 ? xalloc(gb * 16 * 4) : NULL;
  m->ab = xalloc((size_t)blocks * 64 * 64);
  m->pad_qs = xalloc((size_t)8 * cols);
  m->pad_ad = xalloc((size_t)8 * blocks * 4);
  m->pad_out = xalloc((size_t)rows * 8 * 4);
  if (!m->w || !m->sc || !m->d || !m->ab || !m->pad_qs ||
      !m->pad_ad ||
      !m->pad_out || (type == 4 && (!m->mn || !m->dmin))) {
    vnni_prefill_free(m);
    return NULL;
  }
  m->bytes = (size_t)rows * cols +
             gb * (J * 16 + (type == 4 ? 8 * 16 : 0) + 64 +
                   (type == 4 ? 64 : 0));
  for (int g16 = 0; g16 < rows / 16; g16++)
    for (int b = 0; b < blocks; b++) {
      size_t gbb = (size_t)g16 * blocks + b;
      for (int gc = 0; gc < 64; gc++)
        for (int lane = 0; lane < 16; lane++)
          memcpy(m->w + (gbb * 64 + gc) * 64 + lane * 4,
                 u + (size_t)(g16 * 16 + lane) * cols + b * 256 +
                     gc * 4,
                 4);
      for (int j = 0; j < J; j++)
        for (int lane = 0; lane < 16; lane++) {
          int row = g16 * 16 + lane;
          m->sc[(gbb * J + j) * 16 + lane] =
              sc[((size_t)row * blocks + b) * 16 + j];
          if (type == 4)
            m->mn[(gbb * 8 + j) * 16 + lane] =
                mn[((size_t)row * blocks + b) * 8 + j];
        }
      for (int lane = 0; lane < 16; lane++) {
        int row = g16 * 16 + lane;
        m->d[gbb * 16 + lane] = d[(size_t)row * blocks + b];
        if (type == 4)
          m->dmin[gbb * 16 + lane] =
              dmin[(size_t)row * blocks + b];
      }
    }
  return m;
}

#define TGT __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))

/* s675: bsums via ABI when given (exact Q8K sums), else the
 * recomputed stack array. Indexing bsums directly also drops
 * the 64KB bsum stack traffic at B=16. */
#define BS(BB, BLK, JJ)                                                \
  (bsums ? bsums[((size_t)(tb + (BB)) * m->blocks + (BLK)) * 16 +      \
                 (JJ)]                                                 \
         : bsum[BB][BLK][JJ])

/* One token block of B at column tb; out stride = T. */
#define LANE(B)                                                        \
  TGT static void lane##B(VnniPfMat *m, const int8_t *qs,              \
                          const float *ad, const int16_t *bsums,       \
                          int T, int tb, float *out) {                 \
    const int J = m->type == 4 ? 8 : 16;                               \
    const int C = m->type == 4 ? 8 : 4;                                \
    int bsum[B][64][16]; /* blocks<=64 checked by caller */            \
    if (!bsums)                                                        \
    for (int b = 0; b < B; b++)                                        \
      for (int blk = 0; blk < m->blocks; blk++)                        \
        for (int j = 0; j < 16; j++) {                                 \
          int s = 0;                                                   \
          const int8_t *qp = qs + (size_t)(tb + b) * m->cols +         \
                             blk * 256 + j * 16;                       \
          for (int k = 0; k < 16; k++) s += qp[k];                     \
          bsum[b][blk][j] = s;                                         \
        }                                                              \
    for (int g = 0; g < m->rows / 16; g++) {                           \
      __m512 accf[B];                                                  \
      for (int b = 0; b < B; b++) accf[b] = _mm512_setzero_ps();       \
      for (int blk = 0; blk < m->blocks; blk++) {                      \
        size_t gb = (size_t)g * m->blocks + blk;                       \
        __m512i S[B], M[B];                                            \
        for (int b = 0; b < B; b++) {                                  \
          S[b] = _mm512_setzero_si512();                               \
          M[b] = _mm512_setzero_si512();                               \
        }                                                              \
        for (int j = 0; j < J; j++) {                                  \
          __m512i acc[B];                                              \
          for (int b = 0; b < B; b++) acc[b] = _mm512_setzero_si512(); \
          for (int chunk = 0; chunk < C; chunk++) {                    \
            int gc = j * C + chunk;                                    \
            __m512i w = _mm512_loadu_si512(m->w + (gb * 64 + gc) * 64);\
            for (int b = 0; b < B; b++) {                              \
              int32_t qc;                                              \
              memcpy(&qc, qs + (size_t)(tb + b) * m->cols +            \
                              blk * 256 + gc * 4,                      \
                     4);                                               \
              acc[b] = _mm512_dpbusd_epi32(acc[b], w,                  \
                                           _mm512_set1_epi32(qc));     \
            }                                                          \
          }                                                            \
          if (m->type == 4) {                                          \
            __m512i scale = _mm512_cvtepu8_epi32(_mm_loadu_si128(      \
                (const __m128i *)(m->sc + (gb * J + j) * 16)));        \
            __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(       \
                (const __m128i *)(m->mn + (gb * 8 + j) * 16)));        \
            for (int b = 0; b < B; b++) {                              \
              int bs = BS(b, blk, 2 * j) + BS(b, blk, 2 * j + 1);  \
              S[b] = _mm512_add_epi32(                                 \
                  S[b], _mm512_mullo_epi32(scale, acc[b]));            \
              M[b] = _mm512_add_epi32(                                 \
                  M[b], _mm512_mullo_epi32(minv,                       \
                                           _mm512_set1_epi32(bs)));    \
            }                                                          \
          } else {                                                     \
            __m512i scale = _mm512_cvtepi8_epi32(_mm_loadu_si128(      \
                (const __m128i *)(m->sc + (gb * J + j) * 16)));        \
            for (int b = 0; b < B; b++)                                \
              S[b] = _mm512_add_epi32(                                 \
                  S[b],                                                \
                  _mm512_mullo_epi32(                                  \
                      scale,                                           \
                      _mm512_sub_epi32(                                \
                          acc[b],                                      \
                          _mm512_set1_epi32(32 * BS(b, blk, j)))));  \
          }                                                            \
        }                                                              \
        __m512 dvec = _mm512_loadu_ps(m->d + gb * 16);                 \
        for (int b = 0; b < B; b++) {                                  \
          /* s416: engine epilogue association exactly: Q4            \
           * ad*(d*S-dmin*M); Q6 (ad*d)*S (repack kernel). */         \
          __m512 adv = _mm512_set1_ps(                                 \
              ad[(size_t)(tb + b) * m->blocks + blk]);                 \
          __m512 term = m->type == 4                                   \
              ? _mm512_mul_ps(adv, _mm512_sub_ps(                      \
                    _mm512_mul_ps(dvec, _mm512_cvtepi32_ps(S[b])),     \
                    _mm512_mul_ps(_mm512_loadu_ps(m->dmin + gb * 16),  \
                                  _mm512_cvtepi32_ps(M[b]))))          \
              : _mm512_mul_ps(_mm512_mul_ps(adv, dvec),                \
                              _mm512_cvtepi32_ps(S[b]));               \
          accf[b] = _mm512_add_ps(accf[b], term);                      \
        }                                                              \
      }                                                                \
      for (int b = 0; b < B; b++) {                                    \
        float tmp[16];                                                 \
        _mm512_storeu_ps(tmp, accf[b]);                                \
        for (int lane = 0; lane < 16; lane++)                          \
          out[(size_t)(g * 16 + lane) * T + tb + b] = tmp[lane];       \
      }                                                                \
    }                                                                  \
  }
LANE(1)
LANE(2)
LANE(4)
LANE(8)
LANE(16)

static int pad_rung(int r) { /* s395: pad only {3,5,6,7} */
  if (r == 3) return 4;
  if (r == 5 || r == 6 || r == 7) return 8;
  return 0;
}

/* s722: resolved B-tile cap decision, cached. Env
 * RATTLE_BTILE=on|off forces (identity tests); anything
 * else = CPUID generation dispatch (cpu_gen.h). */
int vnni_prefill_btile_on(void) {
  static int on = -1;
  if (on >= 0) return on;
  const char *env = getenv("RATTLE_BTILE");
  if (env && !strcmp(env, "on")) return on = 1;
  if (env && !strcmp(env, "off")) return on = 0;
  unsigned eax, ebx, ecx, edx;
  on = 0;
  if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) && eax >= 1) {
    char vendor[12];
    memcpy(vendor, &ebx, 4);
    memcpy(vendor + 4, &edx, 4);
    memcpy(vendor + 8, &ecx, 4);
    unsigned a1, b1, c1, d1;
    if (__get_cpuid(1, &a1, &b1, &c1, &d1)) {
      unsigned family = ((a1 >> 8) & 0xf) + ((a1 >> 20) & 0xff);
      unsigned model = ((a1 >> 4) & 0xf) + (((a1 >> 16) & 0xf) << 4);
      on = cpu_gen_btile_on(cpu_gen_classify(vendor, family, model));
    }
  }
  return on;
}

int vnni_prefill_matmat_bs(VnniPfMat *m, const int8_t *qs,
                           const float *ad,
                           const int16_t *bsums, int T,
                           float *out) {
  if (!m || !qs || !ad || !out || T < 1 || m->blocks > 64)
    return -1;
  for (size_t i = 0; i < (size_t)T * m->blocks; i++)
    if (!isfinite(ad[i])) return -1;
  int tb = 0;
  const int cap = !vnni_prefill_btile_on()
                      ? 16
                      : (m->type == 4 ? BTILE_Q4 : BTILE_Q6);
  if (cap >= 16) {
    while (T - tb >= 16) { lane16(m, qs, ad, bsums, T, tb, out); tb += 16; }
  } else if (cap >= 8) {
    while (T - tb >= 8) { lane8(m, qs, ad, bsums, T, tb, out); tb += 8; }
  } else {
    while (T - tb >= 4) { lane4(m, qs, ad, bsums, T, tb, out); tb += 4; }
  }
  int rem = T - tb, rung = pad_rung(rem);
  if (rung) { /* dummy zero rows in scratch, copy real cols */
    memset(m->pad_qs, 0, (size_t)rung * m->cols);
    memset(m->pad_ad, 0, (size_t)rung * m->blocks * 4);
    memcpy(m->pad_qs, qs + (size_t)tb * m->cols,
           (size_t)rem * m->cols);
    memcpy(m->pad_ad, ad + (size_t)tb * m->blocks,
           (size_t)rem * m->blocks * 4);
    int16_t pad_bs[8 * 64 * 16];
    const int16_t *pbs = NULL;
    if (bsums) {
      memset(pad_bs, 0, sizeof pad_bs);
      memcpy(pad_bs, bsums + (size_t)tb * m->blocks * 16,
             (size_t)rem * m->blocks * 16 * 2);
      pbs = pad_bs;
    }
    if (rung == 4)
      lane4(m, m->pad_qs, m->pad_ad, pbs, rung, 0, m->pad_out);
    else
      lane8(m, m->pad_qs, m->pad_ad, pbs, rung, 0, m->pad_out);
    for (int r = 0; r < m->rows; r++)
      memcpy(out + (size_t)r * T + tb, m->pad_out + (size_t)r * rung,
             (size_t)rem * 4);
    return 0;
  }
  if (rem >= 8) { lane8(m, qs, ad, bsums, T, tb, out); tb += 8; rem -= 8; }
  if (rem >= 4) { lane4(m, qs, ad, bsums, T, tb, out); tb += 4; rem -= 4; }
  if (rem >= 2) { lane2(m, qs, ad, bsums, T, tb, out); tb += 2; rem -= 2; }
  if (rem >= 1) lane1(m, qs, ad, bsums, T, tb, out);
  return 0;
}

int vnni_prefill_matmat(VnniPfMat *m, const int8_t *qs,
                        const float *ad, int T, float *out) {
  return vnni_prefill_matmat_bs(m, qs, ad, NULL, T, out);
}

size_t vnni_prefill_bytes(const VnniPfMat *m) {
  return m ? m->bytes : 0;
}
void vnni_prefill_free(VnniPfMat *m) {
  if (!m) return;
  free(m->w); free(m->sc); free(m->mn); free(m->d);
  free(m->dmin); free(m->ab); free(m->pad_qs);
  free(m->pad_ad);
  free(m->pad_out); free(m);
}
