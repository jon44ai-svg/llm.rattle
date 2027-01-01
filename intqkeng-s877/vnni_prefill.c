/* s416 foreign TU: AVX512-VNNI token-blocked prefill matmat,
 * lane=row epilogue. Extracted from perf-prefill4 lane16
 * (s392-s397); dispatch/tails per s395-s397. UNPROVED. */
#define _GNU_SOURCE
#include "vnni_prefill.h"
#include <immintrin.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

struct VnniPfMat {
  int type, rows, cols, blocks;
  uint8_t *w, *sc, *mn; /* w[g16][block][gc64][lane16][4k] */
  float *d, *dmin;
  uint8_t *ab; /* decode scratch; struct shared with
                * vnni_decode.c (one handle/layout), keep in sync */
  int8_t *pad_qs; /* scratch: 8 padded act rows */
  float *pad_ad, *pad_out;
  size_t bytes;
  /* s848 R4x16 decode buffers (vnni_decode.c owns/frees;
   * s870 lazy may leave w/sc/mn/d/dmin NULL with R4 resident
   * -- matmat rebuilds shipped via vnni_r4_to_shipped). */
  uint8_t *w4, *sc4, *mn4;
  float *d4, *dmin4;
};


/* s752 dispatch tier: 2=AVX512-VNNI zmm, 1=AVX-VNNI ymm (VEX
 * vpdpbusd; Alder/Raptor Lake class, no AVX-512), 0=portable.
 * Auto picks widest; RATTLE_VNNI_TIER=ymm|zmm forces a tier for
 * pricing/gates, =regime (s857, opt-in) picks zmm for prefill
 * (ymm fallback) while decode TU picks ymm; forcing an
 * unsupported tier yields 0 (portable
 * fallback, never an illegal instruction). UNPROVED foreign C;
 * upstream Rattle has no ymm vpdpbusd yet. */
static int vnni_tier(void) {
  static int t = -1;
  if (t >= 0) return t;
  __builtin_cpu_init();
  int zmm = __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512bw") &&
            __builtin_cpu_supports("avx512vl") &&
            __builtin_cpu_supports("avx512vnni");
  int ymm = __builtin_cpu_supports("avx2") &&
            __builtin_cpu_supports("avxvnni");
  const char *e = getenv("RATTLE_VNNI_TIER");
  if (e && !strcmp(e, "ymm")) t = ymm ? 1 : 0;
  else if (e && !strcmp(e, "regime")) t = zmm ? 2 : (ymm ? 1 : 0);
  else if (e && !strcmp(e, "zmm")) t = zmm ? 2 : 0;
  else t = zmm ? 2 : (ymm ? 1 : 0);
  return t;
}

int vnni_prefill_supported(void) { return vnni_tier() != 0; }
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


/* s752 ymm tier: LANE per 8-lane half sequentially (ymm has 16
 * architectural regs vs 32 zmm; B=16 halves-interleaved spills,
 * so ymm rungs cap at B=8 in dispatch). Same integers/epilogue
 * association. UNPROVED foreign C. */
#define TGT256 __attribute__((target("avx2,avxvnni,fma")))
#define LANE256(B)                                                     \
  TGT256 static void lane256_##B(VnniPfMat *m, const int8_t *qs,       \
                                 const float *ad,                      \
                                 const int16_t *bsums, int T, int tb,  \
                                 float *out) {                         \
    const int J = m->type == 4 ? 8 : 16;                               \
    const int C = m->type == 4 ? 8 : 4;                                \
    int bsum[B][64][16];                                               \
    if (!bsums)                                                        \
    for (int b = 0; b < B; b++)                                        \
      for (int blk = 0; blk < m->blocks; blk++)                        \
        for (int j = 0; j < 16; j++) {                                 \
          int sm = 0;                                                  \
          const int8_t *qp = qs + (size_t)(tb + b) * m->cols +         \
                             blk * 256 + j * 16;                       \
          for (int k = 0; k < 16; k++) sm += qp[k];                    \
          bsum[b][blk][j] = sm;                                        \
        }                                                              \
    for (int g = 0; g < m->rows / 16; g++) {                           \
      float tmp[B][16];                                                \
      for (int h = 0; h < 2; h++) {                                    \
        __m256 accf[B];                                                \
        for (int b = 0; b < B; b++) accf[b] = _mm256_setzero_ps();     \
        for (int blk = 0; blk < m->blocks; blk++) {                    \
          size_t gb = (size_t)g * m->blocks + blk;                     \
          __m256i S[B], M[B];                                          \
          for (int b = 0; b < B; b++) {                                \
            S[b] = _mm256_setzero_si256();                             \
            M[b] = _mm256_setzero_si256();                             \
          }                                                            \
          for (int j = 0; j < J; j++) {                                \
            __m256i acc[B];                                            \
            for (int b = 0; b < B; b++)                                \
              acc[b] = _mm256_setzero_si256();                         \
            for (int chunk = 0; chunk < C; chunk++) {                  \
              int gc = j * C + chunk;                                  \
              __m256i w = _mm256_loadu_si256(                          \
                  (const __m256i *)(m->w + (gb * 64 + gc) * 64 +       \
                                    h * 32));                          \
              for (int b = 0; b < B; b++) {                            \
                int32_t qc;                                            \
                memcpy(&qc, qs + (size_t)(tb + b) * m->cols +          \
                                blk * 256 + gc * 4, 4);                \
                acc[b] = _mm256_dpbusd_epi32(acc[b], w,                \
                                             _mm256_set1_epi32(qc));   \
              }                                                        \
            }                                                          \
            const __m128i *scp = (const __m128i *)(m->sc +             \
                (gb * J + j) * 16 + h * 8);                            \
            __m256i scale = m->type == 4                               \
                ? _mm256_cvtepu8_epi32(_mm_loadl_epi64(scp))           \
                : _mm256_cvtepi8_epi32(_mm_loadl_epi64(scp));          \
            if (m->type == 4) {                                        \
              __m256i minv = _mm256_cvtepu8_epi32(_mm_loadl_epi64(     \
                  (const __m128i *)(m->mn + (gb * 8 + j) * 16 +        \
                                    h * 8)));                          \
              for (int b = 0; b < B; b++) {                            \
                int bs = BS(b, blk, 2 * j) + BS(b, blk, 2 * j + 1);    \
                S[b] = _mm256_add_epi32(S[b],                          \
                    _mm256_mullo_epi32(scale, acc[b]));                \
                M[b] = _mm256_add_epi32(M[b],                          \
                    _mm256_mullo_epi32(minv,                           \
                        _mm256_set1_epi32(bs)));                       \
              }                                                        \
            } else {                                                   \
              for (int b = 0; b < B; b++)                              \
                S[b] = _mm256_add_epi32(S[b],                          \
                    _mm256_mullo_epi32(scale,                          \
                        _mm256_sub_epi32(acc[b],                       \
                            _mm256_set1_epi32(                         \
                                32 * BS(b, blk, j)))));                \
            }                                                        \
          }                                                          \
          __m256 dvec = _mm256_loadu_ps(m->d + gb * 16 + h * 8);       \
          for (int b = 0; b < B; b++) {                                \
            __m256 adv = _mm256_set1_ps(                               \
                ad[(size_t)(tb + b) * m->blocks + blk]);               \
            __m256 term = m->type == 4                                 \
                ? _mm256_mul_ps(adv, _mm256_sub_ps(                    \
                      _mm256_mul_ps(dvec, _mm256_cvtepi32_ps(S[b])),   \
                      _mm256_mul_ps(                                   \
                          _mm256_loadu_ps(m->dmin + gb * 16 + h * 8),  \
                          _mm256_cvtepi32_ps(M[b]))))                  \
                : _mm256_mul_ps(_mm256_mul_ps(adv, dvec),              \
                                _mm256_cvtepi32_ps(S[b]));             \
            accf[b] = _mm256_add_ps(accf[b], term);                    \
          }                                                          \
        }                                                              \
        for (int b = 0; b < B; b++)                                    \
          _mm256_storeu_ps(tmp[b] + h * 8, accf[b]);                   \
      }                                                                \
      for (int b = 0; b < B; b++)                                      \
        for (int lane = 0; lane < 16; lane++)                          \
          out[(size_t)(g * 16 + lane) * T + tb + b] = tmp[b][lane];    \
    }                                                                  \
  }
LANE256(1)
LANE256(2)
LANE256(4)
LANE256(8)

static int pad_rung(int r) { /* s395: pad only {3,5,6,7} */
  if (r == 3) return 4;
  if (r == 5 || r == 6 || r == 7) return 8;
  return 0;
}

/* s870: defined in vnni_decode.c (shared struct layout). */
int vnni_r4_to_shipped(VnniPfMat *m);

int vnni_prefill_matmat_bs(VnniPfMat *m, const int8_t *qs,
                           const float *ad,
                           const int16_t *bsums, int T,
                           float *out) {
  if (!m || !qs || !ad || !out || T < 1 || m->blocks > 64)
    return -1;
  if (!m->w && vnni_r4_to_shipped(m)) return -1; /* s870 */
  for (size_t i = 0; i < (size_t)T * m->blocks; i++)
    if (!isfinite(ad[i])) return -1;
  int tb = 0;
  while (T - tb >= 16 && vnni_tier() != 1) { lane16(m, qs, ad, bsums, T, tb, out); tb += 16; }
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
      (vnni_tier() == 1 ? lane256_4 : lane4)(m, m->pad_qs, m->pad_ad, pbs, rung, 0, m->pad_out);
    else
      (vnni_tier() == 1 ? lane256_8 : lane8)(m, m->pad_qs, m->pad_ad, pbs, rung, 0, m->pad_out);
    for (int r = 0; r < m->rows; r++)
      memcpy(out + (size_t)r * T + tb, m->pad_out + (size_t)r * rung,
             (size_t)rem * 4);
    return 0;
  }
  while (rem >= 8) { (vnni_tier() == 1 ? lane256_8 : lane8) /* ymm cap B=8: loops */(m, qs, ad, bsums, T, tb, out); tb += 8; rem -= 8; }
  if (rem >= 4) { (vnni_tier() == 1 ? lane256_4 : lane4)(m, qs, ad, bsums, T, tb, out); tb += 4; rem -= 4; }
  if (rem >= 2) { (vnni_tier() == 1 ? lane256_2 : lane2)(m, qs, ad, bsums, T, tb, out); tb += 2; rem -= 2; }
  if (rem >= 1) (vnni_tier() == 1 ? lane256_1 : lane1)(m, qs, ad, bsums, T, tb, out);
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
  free(m->pad_out);
  free(m->w4); free(m->sc4); free(m->mn4); /* s870 */
  free(m->d4); free(m->dmin4); free(m);
}

/* ---- s864 tiled arm (from tiled-s855/bench.c, T generalised) ---- */
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

void *tiled_mmap_file(const char *path, size_t *len_out) {
  if (!path || !len_out) return NULL;
  int fd = open(path, O_RDONLY);
  if (fd < 0) return NULL;
  struct stat st;
  if (fstat(fd, &st) || st.st_size <= 0) { close(fd); return NULL; }
  void *p = mmap(NULL, (size_t)st.st_size, PROT_READ,
                 MAP_PRIVATE, fd, 0);
  close(fd);
  if (p == MAP_FAILED) return NULL;
  /* s864 iter2: prefault at load (symmetric with repack
   * materialising at load; cold-mmap faults inside prefill
   * cost pp ratio 0.66-0.84, results-cold.txt). Cost lands
   * in load_s, reported by bench. */
  madvise(p, (size_t)st.st_size, MADV_WILLNEED);
  volatile const uint8_t *vp = p;
  uint8_t sink = 0;
  for (size_t i = 0; i < (size_t)st.st_size; i += 4096)
    sink ^= vp[i];
  (void)sink;
  *len_out = (size_t)st.st_size;
  return p;
}

int tiled_prefill_supported(void) { return vnni_tier() == 2; }

static float tiled_f16f(uint16_t h) { /* exact, incl subnormal */
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  int exp = (h >> 10) & 31, frac = h & 1023;
  uint32_t bits;
  if (exp == 31) bits = sign | 0x7f800000u | (frac << 13);
  else if (exp == 0) {
    if (!frac) bits = sign;
    else {
      int e = -14;
      while (!(frac & 0x400)) { frac <<= 1; e--; }
      bits = sign | ((uint32_t)(e + 127) << 23) |
             ((uint32_t)(frac & 0x3ff) << 13);
    }
  } else bits = sign | ((uint32_t)(exp + 112) << 23) |
                ((uint32_t)frac << 13);
  float f; memcpy(&f, &bits, 4); return f;
}
static void tiled_scale_min(const uint8_t *p, int j, int *sc,
                            int *mn) {
  if (j < 4) { *sc = p[j] & 63; *mn = p[j + 4] & 63; }
  else {
    *sc = (p[j + 4] & 0x0f) | ((p[j - 4] >> 6) << 4);
    *mn = (p[j + 4] >> 4) | ((p[j] >> 6) << 4);
  }
}
typedef struct { /* 4,864 B bounded workspace (s855) */
  uint8_t w[64 * 64]; /* [gc64][lane16][4k] */
  uint8_t sc[16 * 16], mn[8 * 16];
  float d[16], dmin[16];
  uint8_t rowbuf[256];
} TiledTile;

__attribute__((target("avx2"))) static void tiled_unpack(
    TiledTile *tile, int type, int blocks, const uint8_t *packed,
    int g, int blk_i) {
  int bpb = type == 4 ? 144 : 210;
  for (int lane = 0; lane < 16; lane++) {
    const uint8_t *blk =
        packed + ((size_t)(g * 16 + lane) * blocks + blk_i) * bpb;
    uint8_t *rb = tile->rowbuf;
    if (type == 4) {
      uint16_t h; memcpy(&h, blk, 2); tile->d[lane] = tiled_f16f(h);
      memcpy(&h, blk + 2, 2); tile->dmin[lane] = tiled_f16f(h);
      for (int j = 0; j < 8; j++) {
        int a, m; tiled_scale_min(blk + 4, j, &a, &m);
        tile->sc[j * 16 + lane] = a; tile->mn[j * 16 + lane] = m;
      }
      const __m256i mask = _mm256_set1_epi8(15);
      for (int p = 0; p < 4; p++) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(blk + 16 + 32 * p));
        _mm256_storeu_si256((__m256i *)(rb + 64 * p),
                            _mm256_and_si256(v, mask));
        _mm256_storeu_si256((__m256i *)(rb + 64 * p + 32),
                            _mm256_and_si256(_mm256_srli_epi16(v, 4), mask));
      }
    } else {
      uint16_t h; memcpy(&h, blk + 208, 2);
      tile->d[lane] = tiled_f16f(h);
      for (int j = 0; j < 16; j++)
        tile->sc[j * 16 + lane] = blk[192 + j];
      const __m256i m15 = _mm256_set1_epi8(15), m3 = _mm256_set1_epi8(3);
      for (int half = 0; half < 2; half++) {
        __m256i ql0 = _mm256_loadu_si256((const __m256i *)(blk + 64 * half));
        __m256i ql1 = _mm256_loadu_si256((const __m256i *)(blk + 64 * half + 32));
        __m256i qh = _mm256_loadu_si256((const __m256i *)(blk + 128 + 32 * half));
        __m256i q[4] = {ql0, ql1, ql0, ql1};
        for (int quad = 0; quad < 4; quad++) {
          __m256i low = quad < 2 ? _mm256_and_si256(q[quad], m15)
                        : _mm256_and_si256(_mm256_srli_epi16(q[quad], 4), m15);
          __m256i hi = _mm256_and_si256(
              _mm256_srli_epi16(qh, 2 * quad), m3);
          _mm256_storeu_si256(
              (__m256i *)(rb + 128 * half + 32 * quad),
              _mm256_or_si256(low, _mm256_slli_epi16(hi, 4)));
        }
      }
    }
    for (int gc = 0; gc < 64; gc++)
      memcpy(tile->w + gc * 64 + lane * 4, rb + gc * 4, 4);
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static void tiled_kernel(int type, int rows, int cols,
                         const uint8_t *packed, const int8_t *qs,
                         const float *ad, const int16_t *bsums,
                         int T, float *out) {
  const int blocks = cols / 256;
  const int J = type == 4 ? 8 : 16, C = type == 4 ? 8 : 4;
  TiledTile tile;
  for (int g = 0; g < rows / 16; g++) {
    float accmem[128][16];
    memset(accmem, 0, (size_t)T * 16 * 4);
    for (int blk = 0; blk < blocks; blk++) {
      tiled_unpack(&tile, type, blocks, packed, g, blk);
      for (int tb = 0; tb < T; tb += 16) {
        int blim = T - tb < 16 ? T - tb : 16;
        __m512i S[16], M[16];
        for (int b = 0; b < 16; b++) {
          S[b] = _mm512_setzero_si512(); M[b] = _mm512_setzero_si512();
        }
        for (int j = 0; j < J; j++) {
          __m512i acc[16];
          for (int b = 0; b < 16; b++) acc[b] = _mm512_setzero_si512();
          for (int chunk = 0; chunk < C; chunk++) {
            int gc = j * C + chunk;
            __m512i w = _mm512_loadu_si512(tile.w + gc * 64);
            for (int b = 0; b < blim; b++) {
              int32_t qc;
              memcpy(&qc, qs + (size_t)(tb + b) * cols +
                              blk * 256 + gc * 4, 4);
              acc[b] = _mm512_dpbusd_epi32(acc[b], w,
                                           _mm512_set1_epi32(qc));
            }
          }
          if (type == 4) {
            __m512i scale = _mm512_cvtepu8_epi32(
                _mm_loadu_si128((const __m128i *)(tile.sc + j * 16)));
            __m512i minv = _mm512_cvtepu8_epi32(
                _mm_loadu_si128((const __m128i *)(tile.mn + j * 16)));
            for (int b = 0; b < blim; b++) {
              int bs = bsums[((size_t)(tb + b) * blocks + blk) * 16 + 2 * j]
                     + bsums[((size_t)(tb + b) * blocks + blk) * 16 + 2 * j + 1];
              S[b] = _mm512_add_epi32(S[b], _mm512_mullo_epi32(scale, acc[b]));
              M[b] = _mm512_add_epi32(
                  M[b], _mm512_mullo_epi32(minv, _mm512_set1_epi32(bs)));
            }
          } else {
            __m512i scale = _mm512_cvtepi8_epi32(
                _mm_loadu_si128((const __m128i *)(tile.sc + j * 16)));
            for (int b = 0; b < blim; b++) {
              int bs = bsums[((size_t)(tb + b) * blocks + blk) * 16 + j];
              S[b] = _mm512_add_epi32(
                  S[b], _mm512_mullo_epi32(
                            scale, _mm512_sub_epi32(
                                       acc[b], _mm512_set1_epi32(32 * bs))));
            }
          }
        }
        __m512 dvec = _mm512_loadu_ps(tile.d);
        __m512 dmvec = _mm512_loadu_ps(tile.dmin);
        for (int b = 0; b < blim; b++) {
          __m512 adv = _mm512_set1_ps(ad[(size_t)(tb + b) * blocks + blk]);
          __m512 term = type == 4
              ? _mm512_mul_ps(adv, _mm512_sub_ps(
                    _mm512_mul_ps(dvec, _mm512_cvtepi32_ps(S[b])),
                    _mm512_mul_ps(dmvec, _mm512_cvtepi32_ps(M[b]))))
              : _mm512_mul_ps(_mm512_mul_ps(adv, dvec),
                              _mm512_cvtepi32_ps(S[b]));
          _mm512_storeu_ps(accmem[tb + b],
              _mm512_add_ps(_mm512_loadu_ps(accmem[tb + b]), term));
        }
      }
    }
    for (int t = 0; t < T; t++)
      for (int lane = 0; lane < 16; lane++)
        out[(size_t)(g * 16 + lane) * T + t] = accmem[t][lane];
  }
}

int tiled_prefill_matmat_bs(int type, int rows, int cols,
                            const uint8_t *packed,
                            const int8_t *qs, const float *ad,
                            const int16_t *bsums, int T,
                            float *out) {
  if (!packed || !qs || !ad || !bsums || !out) return -1;
  if ((type != 4 && type != 6) || rows <= 0 || rows % 16 ||
      cols <= 0 || cols % 256 || cols / 256 > 64 ||
      T < 1 || T > 128 || !tiled_prefill_supported())
    return -1;
  for (size_t i = 0; i < (size_t)T * (cols / 256); i++)
    if (!isfinite(ad[i])) return -1;
  tiled_kernel(type, rows, cols, packed, qs, ad, bsums, T, out);
  return 0;
}
