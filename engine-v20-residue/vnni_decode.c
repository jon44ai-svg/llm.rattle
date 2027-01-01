/* s317 foreign TU: AVX512-VNNI decode matvec, lane=row.
 * Kernel form from s232/s302 perf-verify-vnni vnni512 N=1,
 * specialised to one token behind a foreign ABI. UNPROVED. */
#define _GNU_SOURCE
#include "vnni_decode.h"
#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

struct VnniMat {
  int type, rows, cols, blocks;
  uint8_t *w, *sc, *mn; /* w[g16][block][gc64][lane16][4k] */
  float *d, *dmin;
  uint8_t *ab; /* scratch: [blocks][64][64] broadcast activations */
  int8_t *pad_qs; /* s416 prefill scratch: 8 padded act rows;
                   * struct shared with vnni_prefill.c, keep in sync */
  float *pad_ad, *pad_out;
  size_t bytes;
  /* s848 R4x16 (RATTLE_R4=1 eager duplicate, default off):
   * layout w4[g64][block][gc64][s4][lane16][4k], sc4/mn4
   * [g64][block][j][s4][lane], d4/dmin4 [g64][block][s4][lane].
   * s870 RATTLE_R4=lazy: shipped-only through load/prefill;
   * first q8k decode transposes shipped->R4 and frees the
   * shipped copy (w/sc/mn/d/dmin NULL, 1x steady state,
   * embed served from R4); prefill/non-q8k rebuild shipped
   * from R4 and free R4. Struct shared with vnni_prefill.c. */
  uint8_t *w4, *sc4, *mn4;
  float *d4, *dmin4;
};


/* s752 dispatch tier: 2=AVX512-VNNI zmm, 1=AVX-VNNI ymm (VEX
 * vpdpbusd; Alder/Raptor Lake class, no AVX-512), 0=portable.
 * Auto picks widest; RATTLE_VNNI_TIER=ymm|zmm forces a tier for
 * pricing/gates, =regime (s857, opt-in) picks ymm for decode
 * (zmm fallback if no AVX-VNNI) while prefill TU picks zmm;
 * forcing an unsupported tier yields 0 (portable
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
  else if (e && !strcmp(e, "regime")) t = ymm ? 1 : (zmm ? 2 : 0);
  else if (e && !strcmp(e, "zmm")) t = zmm ? 2 : 0;
  else t = zmm ? 2 : (ymm ? 1 : 0);
  return t;
}

int vnni_decode_supported(void) { return vnni_tier() != 0; }

/* s848/s870: R4x16 opt-in, default off; promotion Jo's.
 * =1 eager duplicate at create; =lazy shipped-only until
 * first q8k decode, then transpose + free shipped copy. */
static int r4_mode(void) { /* 0 off, 1 eager, 2 lazy */
  static int mode = -1;
  if (mode < 0) {
    const char *e = getenv("RATTLE_R4");
    mode = e && !strcmp(e, "1") ? 1
         : e && !strcmp(e, "lazy") ? 2 : 0;
  }
  return mode;
}

static void *xalloc(size_t n) {
  return aligned_alloc(64, (n + 63) & ~(size_t)63);
}

VnniMat *vnni_mat_create(int type, int rows, int cols,
                         const uint8_t *u, const uint8_t *sc,
                         const uint8_t *mn, const float *d,
                         const float *dmin) {
  if (!vnni_decode_supported()) return NULL;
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
          if (sc[((size_t)r * blocks + b) * 16 + j] > 63) return NULL;
    for (size_t i = 0; i < (size_t)rows * blocks * 8; i++)
      if (mn[i] > 63) return NULL;
  }
  for (size_t i = 0; i < (size_t)rows * blocks; i++)
    if (!isfinite(d[i]) || (type == 4 && !isfinite(dmin[i])))
      return NULL;
  VnniMat *m = calloc(1, sizeof *m);
  if (!m) return NULL;
  m->type = type; m->rows = rows; m->cols = cols; m->blocks = blocks;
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
      !m->pad_ad || !m->pad_out ||
      (type == 4 && (!m->mn || !m->dmin))) {
    vnni_mat_free(m);
    return NULL;
  }
  m->bytes = (size_t)rows * cols + gb * (J * 16 + (type == 4 ? 8 * 16 : 0) +
                                         64 + (type == 4 ? 64 : 0));
  for (int g16 = 0; g16 < rows / 16; g16++)
    for (int b = 0; b < blocks; b++) {
      size_t gbb = (size_t)g16 * blocks + b;
      for (int gc = 0; gc < 64; gc++)
        for (int lane = 0; lane < 16; lane++) {
          int row = g16 * 16 + lane;
          memcpy(m->w + (gbb * 64 + gc) * 64 + lane * 4,
                 u + (size_t)row * cols + b * 256 + gc * 4, 4);
        }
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
          m->dmin[gbb * 16 + lane] = dmin[(size_t)row * blocks + b];
      }
    }
  if (r4_mode() == 1 && vnni_tier() == 2 && rows % 64 == 0) {
    size_t g64b = (size_t)(rows / 64) * blocks;
    m->w4 = xalloc((size_t)rows * cols);
    m->sc4 = xalloc(g64b * J * 64);
    m->mn4 = type == 4 ? xalloc(g64b * 8 * 64) : NULL;
    m->d4 = xalloc(g64b * 64 * 4);
    m->dmin4 = type == 4 ? xalloc(g64b * 64 * 4) : NULL;
    if (!m->w4 || !m->sc4 || !m->d4 ||
        (type == 4 && (!m->mn4 || !m->dmin4))) {
      /* Alloc failure: drop R4, shipped path still valid. */
      free(m->w4); free(m->sc4); free(m->mn4);
      free(m->d4); free(m->dmin4);
      m->w4 = m->sc4 = m->mn4 = NULL;
      m->d4 = m->dmin4 = NULL;
    } else {
      m->bytes += (size_t)rows * cols +
          g64b * (J * 64 + (type == 4 ? 8 * 64 : 0) + 256 +
                  (type == 4 ? 256 : 0));
      for (int g16 = 0; g16 < rows / 16; g16++)
        for (int b = 0; b < blocks; b++) {
          size_t gb = (size_t)(g16 / 4) * blocks + b;
          int s4 = g16 % 4;
          for (int gc = 0; gc < 64; gc++)
            for (int lane = 0; lane < 16; lane++) {
              int row = g16 * 16 + lane;
              memcpy(m->w4 + ((gb * 64 + gc) * 4 + s4) * 64 +
                         lane * 4,
                     u + (size_t)row * cols + b * 256 + gc * 4, 4);
            }
          for (int j = 0; j < J; j++)
            for (int lane = 0; lane < 16; lane++) {
              int row = g16 * 16 + lane;
              m->sc4[((gb * J + j) * 4 + s4) * 16 + lane] =
                  sc[((size_t)row * blocks + b) * 16 + j];
              if (type == 4)
                m->mn4[((gb * 8 + j) * 4 + s4) * 16 + lane] =
                    mn[((size_t)row * blocks + b) * 8 + j];
            }
          for (int lane = 0; lane < 16; lane++) {
            int row = g16 * 16 + lane;
            m->d4[(gb * 4 + s4) * 16 + lane] =
                d[(size_t)row * blocks + b];
            if (type == 4)
              m->dmin4[(gb * 4 + s4) * 16 + lane] =
                  dmin[(size_t)row * blocks + b];
          }
        }
    }
  }
  return m;
}

/* s870 lazy conversion: pure layout transpose shipped<->
 * R4 (identical values and identical buffer sizes), done
 * IN PLACE per 64-row segment with one segment of scratch:
 * no allocation, no page faults, peak footprint stays 1x
 * (allocating fresh R4 buffers priced ~1s of faults into
 * decode; measured, see r4lazy-s870/). Pointers alias:
 * after convert, w4/sc4/... own the old shipped buffers
 * and w/sc/... are NULL; reverse swaps back. m->bytes is
 * the same formula for both layouts, never changes.
 * Scratch alloc failure keeps the current layout. */
static void transpose_seg(uint8_t *buf, uint8_t *scratch,
                          int blocks, int inner, size_t chunk,
                          int g64, int to_r4) {
  size_t seg = (size_t)4 * blocks * inner * chunk;
  uint8_t *base = buf + (size_t)g64 * seg;
  memcpy(scratch, base, seg);
  for (int b = 0; b < blocks; b++)
    for (int i = 0; i < inner; i++)
      for (int s4 = 0; s4 < 4; s4++) {
        size_t shipped = ((size_t)(s4 * blocks + b) * inner + i) * chunk;
        size_t r4 = ((size_t)(b * inner + i) * 4 + s4) * chunk;
        memcpy(base + (to_r4 ? r4 : shipped),
               scratch + (to_r4 ? shipped : r4), chunk);
      }
}

static int transpose_all(VnniMat *m, int to_r4) {
  int J = m->type == 4 ? 8 : 16;
  /* largest segment: w, 64 rows x cols bytes */
  uint8_t *scratch = malloc((size_t)64 * m->cols);
  if (!scratch) return -1;
  uint8_t *w = to_r4 ? m->w : m->w4;
  uint8_t *sc = to_r4 ? m->sc : m->sc4;
  uint8_t *mn = to_r4 ? m->mn : m->mn4;
  uint8_t *d = to_r4 ? (uint8_t *)m->d : (uint8_t *)m->d4;
  uint8_t *dmin = to_r4 ? (uint8_t *)m->dmin : (uint8_t *)m->dmin4;
  for (int g64 = 0; g64 < m->rows / 64; g64++) {
    transpose_seg(w, scratch, m->blocks, 64, 64, g64, to_r4);
    transpose_seg(sc, scratch, m->blocks, J, 16, g64, to_r4);
    if (mn) transpose_seg(mn, scratch, m->blocks, 8, 16, g64, to_r4);
    transpose_seg(d, scratch, m->blocks, 1, 64, g64, to_r4);
    if (dmin) transpose_seg(dmin, scratch, m->blocks, 1, 64, g64, to_r4);
  }
  free(scratch);
  if (to_r4) {
    m->w4 = m->w; m->sc4 = m->sc; m->mn4 = m->mn;
    m->d4 = m->d; m->dmin4 = m->dmin;
    m->w = m->sc = m->mn = NULL; m->d = m->dmin = NULL;
  } else {
    m->w = m->w4; m->sc = m->sc4; m->mn = m->mn4;
    m->d = m->d4; m->dmin = m->dmin4;
    m->w4 = m->sc4 = m->mn4 = NULL; m->d4 = m->dmin4 = NULL;
  }
  return 0;
}

static void r4_lazy_convert(VnniMat *m) {
  if (m->w4 || !m->w || vnni_tier() != 2 || m->rows % 64)
    return;
  transpose_all(m, 1); /* failure keeps shipped */
}

/* Reverse: rebuild shipped from R4 in place. Exported for
 * vnni_prefill.c (shared struct; one implementation).
 * Returns 0 ok (incl. shipped already present), -1 alloc. */
int vnni_r4_to_shipped(VnniMat *m) {
  if (!m) return -1;
  if (m->w) return 0;
  if (!m->w4) return -1;
  return transpose_all(m, 0);
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
/* s859 split-cols: one <=64-block slice [b0,b1); accumulator
 * carried through out[] between slices (load, not zero, when
 * b0>0) so f32 addition order is the exact sequential order
 * for any blocks; blocks<=64 is one slice, bitwise unchanged. */
static void matvec512(VnniMat *m, const int8_t *qs, const float *ad,
                      float *out, int b0, int b1) {
  const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;
  int bsum4[64][8], bsum6[64][16]; /* slice b1-b0<=64 */
  for (int b = b0; b < b1; b++) {
    for (int j = 0; j < 16; j++) {
      int s = 0;
      for (int k = 0; k < 16; k++) s += qs[b * 256 + j * 16 + k];
      bsum6[b - b0][j] = s;
    }
    for (int j = 0; j < 8; j++)
      bsum4[b - b0][j] = bsum6[b - b0][2 * j] + bsum6[b - b0][2 * j + 1];
    for (int gc = 0; gc < 64; gc++)
      for (int lane = 0; lane < 16; lane++)
        memcpy(m->ab + ((size_t)(b - b0) * 64 + gc) * 64 + lane * 4,
               qs + b * 256 + gc * 4, 4);
  }
  for (int g16 = 0; g16 < m->rows / 16; g16++) {
    __m512 outv = b0 ? _mm512_loadu_ps(out + g16 * 16)
                     : _mm512_setzero_ps();
    for (int b = b0; b < b1; b++) {
      size_t gb = (size_t)g16 * m->blocks + b;
      __m512i S = _mm512_setzero_si512(), M = _mm512_setzero_si512();
      for (int j = 0; j < J; j++) {
        __m512i acc = _mm512_setzero_si512();
        for (int chunk = 0; chunk < C; chunk++) {
          int gc = j * C + chunk;
          acc = _mm512_dpbusd_epi32(
              acc, _mm512_loadu_si512(m->w + (gb * 64 + gc) * 64),
              _mm512_loadu_si512(m->ab + ((size_t)(b - b0) * 64 + gc) * 64));
        }
        __m512i scale = m->type == 4
            ? _mm512_cvtepu8_epi32(_mm_loadu_si128(
                  (const __m128i *)(m->sc + (gb * J + j) * 16)))
            : _mm512_cvtepi8_epi32(_mm_loadu_si128(
                  (const __m128i *)(m->sc + (gb * J + j) * 16)));
        if (m->type == 4) {
          __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(
              (const __m128i *)(m->mn + (gb * 8 + j) * 16)));
          S = _mm512_add_epi32(S, _mm512_mullo_epi32(scale, acc));
          M = _mm512_add_epi32(M, _mm512_mullo_epi32(
              minv, _mm512_set1_epi32(bsum4[b - b0][j])));
        } else {
          S = _mm512_add_epi32(S, _mm512_mullo_epi32(scale,
              _mm512_sub_epi32(acc,
                  _mm512_set1_epi32(32 * bsum6[b - b0][j]))));
        }
      }
      __m512 dvec = _mm512_loadu_ps(m->d + gb * 16);
      /* s416: match engine epilogue association exactly:
       * Q4 ad*(d*S-dmin*M); Q6 (ad*d)*S (repack kernel). */
      __m512 term = m->type == 4
          ? _mm512_mul_ps(_mm512_set1_ps(ad[b]),
                _mm512_sub_ps(_mm512_mul_ps(dvec, _mm512_cvtepi32_ps(S)),
                          _mm512_mul_ps(_mm512_loadu_ps(m->dmin + gb * 16),
                                        _mm512_cvtepi32_ps(M))))
          : _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(ad[b]), dvec),
                          _mm512_cvtepi32_ps(S));
      outv = _mm512_add_ps(outv, term);
    }
    _mm512_storeu_ps(out + g16 * 16, outv);
  }
}


/* s752 ymm tier: same layout/integers/epilogue association as
 * matvec512, 16 lanes as two interleaved 8-lane halves (shared
 * broadcasts/loop overhead). UNPROVED foreign C. */
#define TGT256 __attribute__((target("avx2,avxvnni,fma")))
#define SCALE256(PTR) (m->type == 4                                     \
    ? _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(PTR)))     \
    : _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(PTR))))
#define TERM256(ADV, GB, H, S, M) (m->type == 4                         \
    ? _mm256_mul_ps((ADV), _mm256_sub_ps(                               \
          _mm256_mul_ps(_mm256_loadu_ps(m->d + (GB) * 16 + (H) * 8),    \
                        _mm256_cvtepi32_ps(S)),                         \
          _mm256_mul_ps(_mm256_loadu_ps(m->dmin + (GB) * 16 + (H) * 8), \
                        _mm256_cvtepi32_ps(M))))                        \
    : _mm256_mul_ps(_mm256_mul_ps((ADV),                                \
                        _mm256_loadu_ps(m->d + (GB) * 16 + (H) * 8)),   \
                    _mm256_cvtepi32_ps(S)))

TGT256 static void matvec256(VnniMat *m, const int8_t *qs,
                             const float *ad, float *out,
                             int b0, int b1) { /* s859 slice, see matvec512 */
  const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;
  int bsum4[64][8], bsum6[64][16];
  for (int b = b0; b < b1; b++) {
    for (int j = 0; j < 16; j++) {
      int sm = 0;
      for (int k = 0; k < 16; k++) sm += qs[b * 256 + j * 16 + k];
      bsum6[b - b0][j] = sm;
    }
    for (int j = 0; j < 8; j++)
      bsum4[b - b0][j] = bsum6[b - b0][2 * j] + bsum6[b - b0][2 * j + 1];
    for (int gc = 0; gc < 64; gc++)
      for (int lane = 0; lane < 16; lane++)
        memcpy(m->ab + ((size_t)(b - b0) * 64 + gc) * 64 + lane * 4,
               qs + b * 256 + gc * 4, 4);
  }
  for (int g16 = 0; g16 < m->rows / 16; g16++) {
    __m256 outv[2] = {b0 ? _mm256_loadu_ps(out + g16 * 16)
                         : _mm256_setzero_ps(),
                      b0 ? _mm256_loadu_ps(out + g16 * 16 + 8)
                         : _mm256_setzero_ps()};
    for (int b = b0; b < b1; b++) {
      size_t gb = (size_t)g16 * m->blocks + b;
      __m256i S[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
      __m256i M[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
      for (int j = 0; j < J; j++) {
        __m256i acc[2] = {_mm256_setzero_si256(),
                           _mm256_setzero_si256()};
        for (int chunk = 0; chunk < C; chunk++) {
          int gc = j * C + chunk;
          for (int h = 0; h < 2; h++)
            acc[h] = _mm256_dpbusd_epi32(acc[h],
                _mm256_loadu_si256((const __m256i *)(m->w +
                    (gb * 64 + gc) * 64 + h * 32)),
                _mm256_loadu_si256((const __m256i *)(m->ab +
                    ((size_t)(b - b0) * 64 + gc) * 64 + h * 32)));
        }
        for (int h = 0; h < 2; h++) {
          __m256i scale = SCALE256(m->sc + (gb * J + j) * 16 + h * 8);
          if (m->type == 4) {
            __m256i minv = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                (const __m128i *)(m->mn + (gb * 8 + j) * 16 + h * 8)));
            S[h] = _mm256_add_epi32(S[h],
                                    _mm256_mullo_epi32(scale, acc[h]));
            M[h] = _mm256_add_epi32(M[h], _mm256_mullo_epi32(
                minv, _mm256_set1_epi32(bsum4[b - b0][j])));
          } else {
            S[h] = _mm256_add_epi32(S[h], _mm256_mullo_epi32(scale,
                _mm256_sub_epi32(acc[h],
                    _mm256_set1_epi32(32 * bsum6[b - b0][j]))));
          }
        }
      }
      for (int h = 0; h < 2; h++)
        outv[h] = _mm256_add_ps(outv[h],
            TERM256(_mm256_set1_ps(ad[b]), gb, h, S[h], M[h]));
    }
    _mm256_storeu_ps(out + g16 * 16, outv[0]);
    _mm256_storeu_ps(out + g16 * 16 + 8, outv[1]);
  }
}

TGT256 static int matvec256_q8k(VnniMat *m, const VnniQ8k *acts,
                                float *out, const float *bias) {
  const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;
  int best = 0;
  float best_val = -1000000.0f;
  for (int g16 = 0; g16 < m->rows / 16; g16++) {
    __m256 outv[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int b = 0; b < m->blocks; b++) {
      size_t gb = (size_t)g16 * m->blocks + b;
      __m256i S[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
      __m256i M[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
      for (int j = 0; j < J; j++) {
        __m256i acc[2] = {_mm256_setzero_si256(),
                           _mm256_setzero_si256()};
        for (int chunk = 0; chunk < C; chunk++) {
          int gc = j * C + chunk;
          int32_t ab4;
          memcpy(&ab4, acts[b].qs + gc * 4, 4);
          __m256i qv = _mm256_set1_epi32(ab4);
          for (int h = 0; h < 2; h++)
            acc[h] = _mm256_dpbusd_epi32(acc[h],
                _mm256_loadu_si256((const __m256i *)(m->w +
                    (gb * 64 + gc) * 64 + h * 32)), qv);
        }
        for (int h = 0; h < 2; h++) {
          __m256i scale = SCALE256(m->sc + (gb * J + j) * 16 + h * 8);
          if (m->type == 4) {
            int bsum4 = (int)acts[b].bsums[2 * j] +
                        (int)acts[b].bsums[2 * j + 1];
            __m256i minv = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                (const __m128i *)(m->mn + (gb * 8 + j) * 16 + h * 8)));
            S[h] = _mm256_add_epi32(S[h],
                                    _mm256_mullo_epi32(scale, acc[h]));
            M[h] = _mm256_add_epi32(M[h], _mm256_mullo_epi32(
                minv, _mm256_set1_epi32(bsum4)));
          } else {
            S[h] = _mm256_add_epi32(S[h], _mm256_mullo_epi32(scale,
                _mm256_sub_epi32(acc[h], _mm256_set1_epi32(
                    32 * (int)acts[b].bsums[j]))));
          }
        }
      }
      for (int h = 0; h < 2; h++)
        outv[h] = _mm256_add_ps(outv[h],
            TERM256(_mm256_set1_ps(acts[b].d), gb, h, S[h], M[h]));
    }
    if (bias) {
      float vals[16];
      for (int h = 0; h < 2; h++)
        _mm256_storeu_ps(vals + h * 8, _mm256_add_ps(outv[h],
            _mm256_loadu_ps(bias + g16 * 16 + h * 8)));
      for (int lane = 0; lane < 16; lane++)
        if (vals[lane] > best_val) {
          best_val = vals[lane];
          best = g16 * 16 + lane;
        }
    } else {
      _mm256_storeu_ps(out + g16 * 16, outv[0]);
      _mm256_storeu_ps(out + g16 * 16 + 8, outv[1]);
    }
  }
  return bias ? best : 0;
}

int vnni_matvec(VnniMat *m, const int8_t *qs, const float *ad,
                float *out) {
  if (!m || !qs || !ad || !out) return -1;
  if (!m->w && vnni_r4_to_shipped(m)) return -1; /* s870 */
  for (int b = 0; b < m->blocks; b++)
    if (!isfinite(ad[b])) return -1;
  for (int b0 = 0; b0 < m->blocks; b0 += 64) { /* s859 split-cols */
    int b1 = b0 + 64 < m->blocks ? b0 + 64 : m->blocks;
    if (vnni_tier() == 1) matvec256(m, qs, ad, out, b0, b1);
    else matvec512(m, qs, ad, out, b0, b1);
  }
  return 0;
}

/* s674 decode glue: Q8K-direct kernel. Kills per-call
 * alloc/copy in the engine, the scalar ab broadcast prep
 * (~4.60MB writes/token) and scalar bsum recompute; acts are
 * register-broadcast per dpbusd, bsums read from Q8K.
 * Operand bits, integer S/M and f32 epilogue association are
 * identical to matvec512 above. UNPROVED foreign C. */
_Static_assert(sizeof(VnniQ8k) == 292, "Q8K stride");
_Static_assert(offsetof(VnniQ8k, d) == 0, "Q8K d offset");
_Static_assert(offsetof(VnniQ8k, qs) == 4, "Q8K qs offset");
_Static_assert(offsetof(VnniQ8k, bsums) == 260, "Q8K bsums offset");

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static int matvec512_q8k(VnniMat *m, const VnniQ8k *acts,
                         float *out, const float *bias) {
  const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;
  __m512 bv = _mm512_set1_ps(-1000000.0f);
  __m512i bi = _mm512_setzero_si512();
  __m512i cur = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8,
                                 7, 6, 5, 4, 3, 2, 1, 0);
  const __m512i step = _mm512_set1_epi32(16);
  for (int g16 = 0; g16 < m->rows / 16; g16++) {
    __m512 outv = _mm512_setzero_ps();
    for (int b = 0; b < m->blocks; b++) {
      size_t gb = (size_t)g16 * m->blocks + b;
      __m512i S = _mm512_setzero_si512(), M = _mm512_setzero_si512();
      for (int j = 0; j < J; j++) {
        __m512i acc = _mm512_setzero_si512();
        for (int chunk = 0; chunk < C; chunk++) {
          int gc = j * C + chunk;
          int32_t ab4;
          memcpy(&ab4, acts[b].qs + gc * 4, 4);
          acc = _mm512_dpbusd_epi32(
              acc, _mm512_loadu_si512(m->w + (gb * 64 + gc) * 64),
              _mm512_set1_epi32(ab4));
        }
        __m512i scale = m->type == 4
            ? _mm512_cvtepu8_epi32(_mm_loadu_si128(
                  (const __m128i *)(m->sc + (gb * J + j) * 16)))
            : _mm512_cvtepi8_epi32(_mm_loadu_si128(
                  (const __m128i *)(m->sc + (gb * J + j) * 16)));
        if (m->type == 4) {
          int bsum4 = (int)acts[b].bsums[2 * j] +
                      (int)acts[b].bsums[2 * j + 1];
          __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(
              (const __m128i *)(m->mn + (gb * 8 + j) * 16)));
          S = _mm512_add_epi32(S, _mm512_mullo_epi32(scale, acc));
          M = _mm512_add_epi32(M, _mm512_mullo_epi32(
              minv, _mm512_set1_epi32(bsum4)));
        } else {
          S = _mm512_add_epi32(S, _mm512_mullo_epi32(scale,
              _mm512_sub_epi32(acc,
                  _mm512_set1_epi32(32 * (int)acts[b].bsums[j]))));
        }
      }
      __m512 dvec = _mm512_loadu_ps(m->d + gb * 16);
      /* Same epilogue association as matvec512 (s416). */
      __m512 term = m->type == 4
          ? _mm512_mul_ps(_mm512_set1_ps(acts[b].d),
                _mm512_sub_ps(_mm512_mul_ps(dvec, _mm512_cvtepi32_ps(S)),
                          _mm512_mul_ps(_mm512_loadu_ps(m->dmin + gb * 16),
                                        _mm512_cvtepi32_ps(M))))
          : _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(acts[b].d), dvec),
                          _mm512_cvtepi32_ps(S));
      outv = _mm512_add_ps(outv, term);
    }
    if (bias) {
      __m512 v = _mm512_add_ps(outv, _mm512_loadu_ps(bias + g16 * 16));
      __mmask16 mask = _mm512_cmp_ps_mask(v, bv, _CMP_GT_OQ);
      bv = _mm512_mask_blend_ps(mask, bv, v);
      bi = _mm512_mask_blend_epi32(mask, bi, cur);
      cur = _mm512_add_epi32(cur, step);
    } else {
      _mm512_storeu_ps(out + g16 * 16, outv);
    }
  }
  if (!bias) return 0;
  /* Horizontal reduce exactly as argmax_masked_simd: strict >,
   * tie keeps the smaller index. */
  float vals[16];
  int32_t idxs[16];
  _mm512_storeu_ps(vals, bv);
  _mm512_storeu_si512(idxs, bi);
  int best = idxs[0];
  float best_val = vals[0];
  for (int lane = 1; lane < 16; lane++) {
    if (vals[lane] > best_val ||
        (vals[lane] == best_val && idxs[lane] < best)) {
      best_val = vals[lane];
      best = idxs[lane];
    }
  }
  return best;
}

/* s848 R4x16 q8k kernel (s746 perf-r4-s746, integrated):
 * 4 row-groups interleaved per (block,gc); one activation
 * broadcast feeds 4 independent dpbusd chains. Per-row
 * integer S/M and f32 epilogue association identical to
 * matvec512_q8k => bitwise. Requires m->w4 (rows%64==0).
 * Bias argmax semantics identical (strict >, first max). */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static int matvec512_q8k_r4(VnniMat *m, const VnniQ8k *acts,
                            float *out, const float *bias) {
  const int J = m->type == 4 ? 8 : 16, C = m->type == 4 ? 8 : 4;
  __m512 bv = _mm512_set1_ps(-1000000.0f);
  __m512i bi = _mm512_setzero_si512();
  __m512i cur = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8,
                                 7, 6, 5, 4, 3, 2, 1, 0);
  const __m512i step = _mm512_set1_epi32(16);
  for (int g64 = 0; g64 < m->rows / 64; g64++) {
    __m512 outv[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(),
                      _mm512_setzero_ps(), _mm512_setzero_ps()};
    for (int b = 0; b < m->blocks; b++) {
      size_t gb = (size_t)g64 * m->blocks + b;
      __m512i S[4], M[4];
      for (int s = 0; s < 4; s++) {
        S[s] = _mm512_setzero_si512();
        M[s] = _mm512_setzero_si512();
      }
      for (int j = 0; j < J; j++) {
        __m512i acc[4] = {_mm512_setzero_si512(),
                          _mm512_setzero_si512(),
                          _mm512_setzero_si512(),
                          _mm512_setzero_si512()};
        for (int chunk = 0; chunk < C; chunk++) {
          int gc = j * C + chunk;
          int32_t ab4;
          memcpy(&ab4, acts[b].qs + gc * 4, 4);
          __m512i ab = _mm512_set1_epi32(ab4);
          const uint8_t *wp = m->w4 + (gb * 64 + gc) * 256;
          for (int s = 0; s < 4; s++)
            acc[s] = _mm512_dpbusd_epi32(
                acc[s], _mm512_loadu_si512(wp + s * 64), ab);
        }
        for (int s = 0; s < 4; s++) {
          __m512i scale = m->type == 4
              ? _mm512_cvtepu8_epi32(_mm_loadu_si128(
                    (const __m128i *)(m->sc4 +
                                      ((gb * J + j) * 4 + s) * 16)))
              : _mm512_cvtepi8_epi32(_mm_loadu_si128(
                    (const __m128i *)(m->sc4 +
                                      ((gb * J + j) * 4 + s) * 16)));
          if (m->type == 4) {
            int bsum4 = (int)acts[b].bsums[2 * j] +
                        (int)acts[b].bsums[2 * j + 1];
            __m512i minv = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                (const __m128i *)(m->mn4 +
                                  ((gb * 8 + j) * 4 + s) * 16)));
            S[s] = _mm512_add_epi32(S[s],
                                    _mm512_mullo_epi32(scale, acc[s]));
            M[s] = _mm512_add_epi32(M[s], _mm512_mullo_epi32(
                minv, _mm512_set1_epi32(bsum4)));
          } else {
            S[s] = _mm512_add_epi32(S[s], _mm512_mullo_epi32(scale,
                _mm512_sub_epi32(acc[s], _mm512_set1_epi32(
                    32 * (int)acts[b].bsums[j]))));
          }
        }
      }
      for (int s = 0; s < 4; s++) {
        __m512 dvec = _mm512_loadu_ps(m->d4 + (gb * 4 + s) * 16);
        __m512 term = m->type == 4
            ? _mm512_mul_ps(_mm512_set1_ps(acts[b].d),
                  _mm512_sub_ps(
                      _mm512_mul_ps(dvec, _mm512_cvtepi32_ps(S[s])),
                      _mm512_mul_ps(
                          _mm512_loadu_ps(m->dmin4 + (gb * 4 + s) * 16),
                          _mm512_cvtepi32_ps(M[s]))))
            : _mm512_mul_ps(
                  _mm512_mul_ps(_mm512_set1_ps(acts[b].d), dvec),
                  _mm512_cvtepi32_ps(S[s]));
        outv[s] = _mm512_add_ps(outv[s], term);
      }
    }
    for (int s = 0; s < 4; s++) {
      if (bias) {
        __m512 v = _mm512_add_ps(
            outv[s], _mm512_loadu_ps(bias + (g64 * 4 + s) * 16));
        __mmask16 mask = _mm512_cmp_ps_mask(v, bv, _CMP_GT_OQ);
        bv = _mm512_mask_blend_ps(mask, bv, v);
        bi = _mm512_mask_blend_epi32(mask, bi, cur);
        cur = _mm512_add_epi32(cur, step);
      } else {
        _mm512_storeu_ps(out + (g64 * 4 + s) * 16, outv[s]);
      }
    }
  }
  if (!bias) return 0;
  float vals[16];
  int32_t idxs[16];
  _mm512_storeu_ps(vals, bv);
  _mm512_storeu_si512(idxs, bi);
  int best = idxs[0];
  float best_val = vals[0];
  for (int lane = 1; lane < 16; lane++) {
    if (vals[lane] > best_val ||
        (vals[lane] == best_val && idxs[lane] < best)) {
      best_val = vals[lane];
      best = idxs[lane];
    }
  }
  return best;
}

static int q8k_args_ok(VnniMat *m, const VnniQ8k *acts) {
  /* s859: no blocks cap — q8k kernels (512/256/R4) read
   * acts[b].bsums, no [64] stack array; sequential epilogue. */
  if (!m || !acts) return 0;
  for (int b = 0; b < m->blocks; b++)
    if (!isfinite(acts[b].d)) return 0;
  return 1;
}

int vnni_matvec_q8k(VnniMat *m, const VnniQ8k *acts, float *out) {
  if (!out || !q8k_args_ok(m, acts)) return -1;
  if (r4_mode() == 2) r4_lazy_convert(m); /* s870 */
  if (m->w4) matvec512_q8k_r4(m, acts, out, NULL);
  else if (vnni_tier() == 1) matvec256_q8k(m, acts, out, NULL);
  else matvec512_q8k(m, acts, out, NULL);
  return 0;
}

int vnni_argmax_q8k(VnniMat *m, const VnniQ8k *acts,
                    const float *bias) {
  if (!bias || !q8k_args_ok(m, acts)) return -1;
  if (r4_mode() == 2) r4_lazy_convert(m); /* s870 */
  if (m->w4) return matvec512_q8k_r4(m, acts, NULL, bias);
  return vnni_tier() == 1 ? matvec256_q8k(m, acts, NULL, bias)
                          : matvec512_q8k(m, acts, NULL, bias);
}

int vnni_embed_row(const VnniMat *m, int tok, float *out) {
  if (!m || !out || tok < 0 || tok >= m->rows) return -1;
  if (!m->w && !m->w4) return -1;
  int g16 = tok / 16, lane = tok % 16;
  int s4 = g16 % 4; /* s870 R4 indices when shipped freed */
  for (int b = 0; b < m->blocks; b++) {
    size_t gb = (size_t)g16 * m->blocks + b;
    size_t gb4 = (size_t)(g16 / 4) * m->blocks + b;
    float d = m->w ? m->d[gb * 16 + lane]
                   : m->d4[(gb4 * 4 + s4) * 16 + lane];
    float dmin = m->type == 4
        ? (m->w ? m->dmin[gb * 16 + lane]
                : m->dmin4[(gb4 * 4 + s4) * 16 + lane]) : 0;
    for (int pos = 0; pos < 256; pos++) {
      int gc = pos / 4, k = pos % 4;
      uint8_t u = m->w ? m->w[((gb * 64 + gc) * 64) + lane * 4 + k]
          : m->w4[(((gb4 * 64 + gc) * 4 + s4) * 64) + lane * 4 + k];
      if (m->type == 6) {
        int8_t sc = (int8_t)(m->w
            ? m->sc[(gb * 16 + pos / 16) * 16 + lane]
            : m->sc4[((gb4 * 16 + pos / 16) * 4 + s4) * 16 + lane]);
        out[b * 256 + pos] = d * (float)sc * (float)((int)u - 32);
      } else {
        int j = pos / 32;
        float sc = (float)(m->w ? m->sc[(gb * 8 + j) * 16 + lane]
            : m->sc4[((gb4 * 8 + j) * 4 + s4) * 16 + lane]);
        float mn = (float)(m->w ? m->mn[(gb * 8 + j) * 16 + lane]
            : m->mn4[((gb4 * 8 + j) * 4 + s4) * 16 + lane]);
        out[b * 256 + pos] = d * sc * (float)u - dmin * mn;
      }
    }
  }
  return 0;
}

size_t vnni_mat_bytes(const VnniMat *m) { return m ? m->bytes : 0; }

void vnni_mat_free(VnniMat *m) {
  if (!m) return;
  free(m->w); free(m->sc); free(m->mn); free(m->d);
  free(m->dmin); free(m->ab); free(m->pad_qs);
  free(m->pad_ad); free(m->pad_out);
  free(m->w4); free(m->sc4); free(m->mn4);
  free(m->d4); free(m->dmin4); free(m);
}
