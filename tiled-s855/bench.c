/* s855 spike: orig-layout tiled unpack vs shipped repack lane16.
 * Tiled arm unpacks packed Q4_K/Q6_K blocks per (16 rows x 256)
 * into a bounded lane-layout tile, reuses it across T=128 token
 * blocks, identical S/M + epilogue association to vnni_prefill
 * lane16 => bitwise exact. Repack arm = shipped TU as-is.
 * UNPROVED spike C; no engine surface touched. */
#define _GNU_SOURCE
#include "../engine-v20-residue/vnni_prefill.h"
#include <immintrin.h>
#include <malloc.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define T 128
#define REPS 2
static uint64_t rng_state = 0x855855855ULL;
static uint32_t rnd(void) {
  rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7;
  rng_state ^= rng_state << 17; return (uint32_t)(rng_state >> 32);
}
static float f16f(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000) << 16;
  int exp = (h >> 10) & 31, frac = h & 1023;
  uint32_t bits;
  if (exp == 0) bits = sign; /* synthetic d never subnormal */
  else if (exp == 31) bits = sign | 0x7f800000u | (frac << 13);
  else bits = sign | ((uint32_t)(exp + 112) << 23) | (frac << 13);
  float f; memcpy(&f, &bits, 4); return f;
}
static void scale_min(const uint8_t *p, int j, int *sc, int *mn) {
  if (j < 4) { *sc = p[j] & 63; *mn = p[j + 4] & 63; }
  else {
    *sc = (p[j + 4] & 0x0f) | ((p[j - 4] >> 6) << 4);
    *mn = (p[j + 4] >> 4) | ((p[j] >> 6) << 4);
  }
}

typedef struct {
  int type, rows, cols, blocks, bpb; /* bytes per block */
  uint8_t *packed;
  VnniPfMat *rep;
  int8_t *qs; float *ad; int16_t *bsums; float *out;
} Shape;
static Shape shapes[] = {
  {4,2048,1024,0,144,0,0,0,0,0,0},{4,1024,1024,0,144,0,0,0,0,0,0},
  {4,1024,1024,0,144,0,0,0,0,0,0},{4,1024,2048,0,144,0,0,0,0,0,0},
  {4,3072,1024,0,144,0,0,0,0,0,0},{4,3072,1024,0,144,0,0,0,0,0,0},
  {6,1024,3072,0,210,0,0,0,0,0,0},
};
#define NSH (sizeof shapes / sizeof shapes[0])

static void gen_packed(Shape *s) {
  size_t n = (size_t)s->rows * s->blocks * s->bpb;
  s->packed = malloc(n);
  for (size_t i = 0; i < n; i++) s->packed[i] = rnd();
  for (int r = 0; r < s->rows; r++)
    for (int b = 0; b < s->blocks; b++) {
      uint8_t *blk = s->packed + ((size_t)r * s->blocks + b) * s->bpb;
      uint16_t d = 0x2800 + (rnd() & 0x3ff); /* ~0.03..0.06 */
      if (s->type == 4) {
        memcpy(blk, &d, 2);
        uint16_t dm = 0x2400 + (rnd() & 0x3ff);
        memcpy(blk + 2, &dm, 2);
      } else memcpy(blk + 208, &d, 2);
    }
}
static void gen_acts(Shape *s) {
  s->qs = malloc((size_t)T * s->cols);
  s->ad = malloc((size_t)T * s->blocks * 4);
  s->bsums = malloc((size_t)T * s->blocks * 16 * 2);
  s->out = malloc((size_t)s->rows * T * 4);
  for (int i = 0; i < T * s->cols; i++) s->qs[i] = (int)(rnd() % 255) - 127;
  for (int i = 0; i < T * s->blocks; i++)
    s->ad[i] = 0.001f * (1 + (rnd() % 100) / 100.0f);
  for (int t = 0; t < T; t++)
    for (int b = 0; b < s->blocks; b++)
      for (int j = 0; j < 16; j++) {
        int sum = 0;
        for (int k = 0; k < 16; k++)
          sum += s->qs[(size_t)t * s->cols + b * 256 + j * 16 + k];
        s->bsums[((size_t)t * s->blocks + b) * 16 + j] = sum;
      }
}
/* decode packed -> create() inputs, build repack handle */
static void build_repack(Shape *s) {
  int R = s->rows, C = s->cols, B = s->blocks;
  uint8_t *u = malloc((size_t)R * C);
  uint8_t *sc = calloc((size_t)R * B * 16, 1);
  uint8_t *mn = calloc((size_t)R * B * 8, 1);
  float *d = malloc((size_t)R * B * 4), *dmin = malloc((size_t)R * B * 4);
  for (int r = 0; r < R; r++)
    for (int b = 0; b < B; b++) {
      const uint8_t *blk = s->packed + ((size_t)r * B + b) * s->bpb;
      uint8_t *ur = u + (size_t)r * C + b * 256;
      if (s->type == 4) {
        uint16_t h; memcpy(&h, blk, 2); d[r * B + b] = f16f(h);
        memcpy(&h, blk + 2, 2); dmin[r * B + b] = f16f(h);
        for (int j = 0; j < 8; j++) {
          int a, m; scale_min(blk + 4, j, &a, &m);
          sc[((size_t)r * B + b) * 16 + j] = a;
          mn[((size_t)r * B + b) * 8 + j] = m;
          for (int k = 0; k < 32; k++) {
            uint8_t byte = blk[16 + 32 * (j / 2) + k];
            ur[j * 32 + k] = (j % 2) ? byte >> 4 : byte & 15;
          }
        }
      } else {
        uint16_t h; memcpy(&h, blk + 208, 2); d[r * B + b] = f16f(h);
        memcpy(sc + ((size_t)r * B + b) * 16, blk + 192, 16);
        for (int i = 0; i < 256; i++) {
          int half = i / 128, lane = i % 32, quad = (i % 128) / 32;
          uint8_t ql0 = blk[64 * half + lane], ql1 = blk[64 * half + 32 + lane];
          uint8_t qh = blk[128 + 32 * half + lane];
          int low = quad == 0 ? ql0 & 15 : quad == 1 ? ql1 & 15
                    : quad == 2 ? ql0 >> 4 : ql1 >> 4;
          ur[i] = low | (((qh >> (2 * quad)) & 3) << 4);
        }
      }
    }
  s->rep = vnni_prefill_create(s->type, R, C, u, sc,
                               s->type == 4 ? mn : NULL, d,
                               s->type == 4 ? dmin : NULL);
  if (!s->rep) { fprintf(stderr, "create failed\n"); exit(1); }
  free(u); free(sc); free(mn); free(d); free(dmin);
}

/* ---- tiled arm ---- */
typedef struct { /* bounded workspace, reused every tile */
  uint8_t w[64 * 64];       /* [gc64][lane16][4k] */
  uint8_t sc[16 * 16], mn[8 * 16];
  float d[16], dmin[16];
  uint8_t rowbuf[256];
} Tile;
static Tile tile; /* 4864 B */

__attribute__((target("avx2"))) static void unpack_tile(
    const Shape *s, int g, int blk_i) {
  for (int lane = 0; lane < 16; lane++) {
    int r = g * 16 + lane;
    const uint8_t *blk = s->packed + ((size_t)r * s->blocks + blk_i) * s->bpb;
    uint8_t *rb = tile.rowbuf;
    if (s->type == 4) {
      uint16_t h; memcpy(&h, blk, 2); tile.d[lane] = f16f(h);
      memcpy(&h, blk + 2, 2); tile.dmin[lane] = f16f(h);
      for (int j = 0; j < 8; j++) {
        int a, m; scale_min(blk + 4, j, &a, &m);
        tile.sc[j * 16 + lane] = a; tile.mn[j * 16 + lane] = m;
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
      uint16_t h; memcpy(&h, blk + 208, 2); tile.d[lane] = f16f(h);
      for (int j = 0; j < 16; j++) tile.sc[j * 16 + lane] = blk[192 + j];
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
      memcpy(tile.w + gc * 64 + lane * 4, rb + gc * 4, 4);
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static void tiled_matmat(const Shape *s) {
  const int J = s->type == 4 ? 8 : 16, C = s->type == 4 ? 8 : 4;
  float *out = s->out;
  for (int g = 0; g < s->rows / 16; g++) {
    float accmem[T][16];
    memset(accmem, 0, sizeof accmem);
    for (int blk = 0; blk < s->blocks; blk++) {
      unpack_tile(s, g, blk);
      for (int tb = 0; tb < T; tb += 16) {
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
            for (int b = 0; b < 16; b++) {
              int32_t qc;
              memcpy(&qc, s->qs + (size_t)(tb + b) * s->cols +
                              blk * 256 + gc * 4, 4);
              acc[b] = _mm512_dpbusd_epi32(acc[b], w,
                                           _mm512_set1_epi32(qc));
            }
          }
          if (s->type == 4) {
            __m512i scale = _mm512_cvtepu8_epi32(
                _mm_loadu_si128((const __m128i *)(tile.sc + j * 16)));
            __m512i minv = _mm512_cvtepu8_epi32(
                _mm_loadu_si128((const __m128i *)(tile.mn + j * 16)));
            for (int b = 0; b < 16; b++) {
              int bs = s->bsums[((size_t)(tb + b) * s->blocks + blk) * 16 + 2 * j]
                     + s->bsums[((size_t)(tb + b) * s->blocks + blk) * 16 + 2 * j + 1];
              S[b] = _mm512_add_epi32(S[b], _mm512_mullo_epi32(scale, acc[b]));
              M[b] = _mm512_add_epi32(
                  M[b], _mm512_mullo_epi32(minv, _mm512_set1_epi32(bs)));
            }
          } else {
            __m512i scale = _mm512_cvtepi8_epi32(
                _mm_loadu_si128((const __m128i *)(tile.sc + j * 16)));
            for (int b = 0; b < 16; b++) {
              int bs = s->bsums[((size_t)(tb + b) * s->blocks + blk) * 16 + j];
              S[b] = _mm512_add_epi32(
                  S[b], _mm512_mullo_epi32(
                            scale, _mm512_sub_epi32(
                                       acc[b], _mm512_set1_epi32(32 * bs))));
            }
          }
        }
        __m512 dvec = _mm512_loadu_ps(tile.d);
        __m512 dmvec = _mm512_loadu_ps(tile.dmin);
        for (int b = 0; b < 16; b++) {
          __m512 adv = _mm512_set1_ps(
              s->ad[(size_t)(tb + b) * s->blocks + blk]);
          __m512 term = s->type == 4
              ? _mm512_mul_ps(adv, _mm512_sub_ps(
                    _mm512_mul_ps(dvec, _mm512_cvtepi32_ps(S[b])),
                    _mm512_mul_ps(dmvec, _mm512_cvtepi32_ps(M[b]))))
              : _mm512_mul_ps(_mm512_mul_ps(adv, dvec),
                              _mm512_cvtepi32_ps(S[b]));
          __m512 accf = _mm512_add_ps(
              _mm512_loadu_ps(accmem[tb + b]), term);
          _mm512_storeu_ps(accmem[tb + b], accf);
        }
      }
    }
    for (int t = 0; t < T; t++)
      for (int lane = 0; lane < 16; lane++)
        out[(size_t)(g * 16 + lane) * T + t] = accmem[t][lane];
  }
}

static double now_s(void) {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static uint64_t checksum(const Shape *s) {
  uint64_t h = 0;
  const uint32_t *p = (const uint32_t *)s->out;
  for (size_t i = 0; i < (size_t)s->rows * T; i++) h = h * 1099511628211ULL ^ p[i];
  return h;
}
static void run_arm(int tiled) {
  for (size_t i = 0; i < NSH; i++)
    if (tiled) tiled_matmat(&shapes[i]);
    else vnni_prefill_matmat_bs(shapes[i].rep, shapes[i].qs,
                                 shapes[i].ad, shapes[i].bsums, T,
                                 shapes[i].out);
}
static long vm_kb(const char *key) {
  FILE *f = fopen("/proc/self/status", "r"); char line[128]; long v = -1;
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, key, strlen(key))) { sscanf(line + strlen(key), "%ld", &v); break; }
  fclose(f); return v;
}
static int cmp_d(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
  const char *mode = argc > 1 ? argv[1] : "bench";
  for (size_t i = 0; i < NSH; i++) {
    shapes[i].blocks = shapes[i].cols / 256;
    gen_packed(&shapes[i]); gen_acts(&shapes[i]);
  }
  size_t packed_bytes = 0, repack_bytes = 0;
  for (size_t i = 0; i < NSH; i++)
    packed_bytes += (size_t)shapes[i].rows * shapes[i].blocks * shapes[i].bpb;
  if (!strcmp(mode, "rss-tiled")) {
    run_arm(1); malloc_trim(0);
    printf("rss-tiled packed=%zu workspace=%zu HWM_kB=%ld RSS_kB=%ld cksum=%016lx\n",
           packed_bytes, sizeof tile, vm_kb("VmHWM:"), vm_kb("VmRSS:"),
           (unsigned long)checksum(&shapes[6]));
    return 0;
  }
  for (size_t i = 0; i < NSH; i++) {
    build_repack(&shapes[i]);
    repack_bytes += vnni_prefill_bytes(shapes[i].rep);
  }
  if (!strcmp(mode, "rss-repack")) {
    for (size_t i = 0; i < NSH; i++) { free(shapes[i].packed); shapes[i].packed = NULL; }
    run_arm(0); malloc_trim(0);
    printf("rss-repack repack=%zu HWM_kB=%ld RSS_kB=%ld cksum=%016lx\n",
           repack_bytes, vm_kb("VmHWM:"), vm_kb("VmRSS:"),
           (unsigned long)checksum(&shapes[6]));
    return 0;
  }
  printf("packed_bytes=%zu repack_bytes=%zu ratio=%.4f workspace=%zu\n",
         packed_bytes, repack_bytes,
         (double)packed_bytes / repack_bytes, sizeof tile);
  /* exactness */
  float *ref = malloc((size_t)3072 * T * 4);
  for (size_t i = 0; i < NSH; i++) {
    vnni_prefill_matmat_bs(shapes[i].rep, shapes[i].qs, shapes[i].ad,
                           shapes[i].bsums, T, shapes[i].out);
    memcpy(ref, shapes[i].out, (size_t)shapes[i].rows * T * 4);
    tiled_matmat(&shapes[i]);
    int eq = !memcmp(ref, shapes[i].out, (size_t)shapes[i].rows * T * 4);
    printf("exact type%d %dx%d %s cksum=%016lx\n", shapes[i].type,
           shapes[i].rows, shapes[i].cols, eq ? "BITWISE" : "MISMATCH",
           (unsigned long)checksum(&shapes[i]));
    if (!eq) return 1;
  }
  /* paired ABBA: pair = R T T R, 2 reps each leg */
  double ratios[64], aa[64]; int pairs = 25; double minleg[2]={1e9,1e9};
  run_arm(0); run_arm(1); /* warm */
  for (int p = 0; p < pairs; p++) {
    double t[4];
    int order[4] = {0, 1, 1, 0};
    for (int leg = 0; leg < 4; leg++) {
      double t0 = now_s();
      for(int q=0;q<REPS;q++) run_arm(order[leg]);
      t[leg] = now_s() - t0;
    }
    for(int l=0;l<4;l++) if(t[l]<minleg[order[l]]) minleg[order[l]]=t[l];
    ratios[p] = ((t[0] + t[3]) / 2) / ((t[1] + t[2]) / 2); /* pp ratio */
    aa[p] = t[3] / t[0];
    printf("pair %d repack_s=%.4f,%.4f tiled_s=%.4f,%.4f pp_ratio=%.4f aa=%.4f\n",
           p, t[0], t[3], t[1], t[2], ratios[p], aa[p]);
    fflush(stdout);
  }
  qsort(ratios, pairs, 8, cmp_d); qsort(aa, pairs, 8, cmp_d);
  printf("pp_ratio_median=%.4f range=%.4f-%.4f aa_median=%.4f minleg_repack=%.4f minleg_tiled=%.4f min_pp_ratio=%.4f\n",
         ratios[pairs / 2], ratios[0], ratios[pairs - 1], aa[pairs / 2], minleg[0], minleg[1], minleg[0]/minleg[1]);
  return 0;
}
