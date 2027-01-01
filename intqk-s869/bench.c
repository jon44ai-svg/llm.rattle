// s869 spike: integer QK dot vs f32-dequant q8 KV, decode shape
// ctx2048 d128 nkv8 group2 layers28. Arms share buffers/softmax/V.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LAYERS 28
#define NKV 8
#define GROUP 2
#define D 128
#define CTX 2048
#define ROWB 136 // 4 q8 blocks * 34
#define SCALE 0.08838834764831845f // 1/sqrt(128)

static uint8_t *Kc, *Vc;          // [L][NKV][CTX][ROWB] s778 layout
static uint8_t *Kr;               // repacked K bytes [..][CTX][128]
static float *Ks;                 // repacked K scales [..][CTX][4]
static float Qf[LAYERS][NKV * GROUP][D];
static int8_t Qi[LAYERS][NKV * GROUP][D];
static float Qdq[LAYERS][NKV * GROUP][4];
static int Qsum[LAYERS][NKV * GROUP][4];
static float scores[GROUP][CTX], probs[GROUP][CTX];
static float outv[GROUP][D];
static double sink;

static uint64_t rngs = 0x8691234567abcdefULL;
static double rnd(void) { // xorshift64* uniform (0,1)
  rngs ^= rngs >> 12; rngs ^= rngs << 25; rngs ^= rngs >> 27;
  return ((rngs * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0) + 1e-12;
}
static float gauss(void) {
  return (float)(sqrt(-2.0 * log(rnd())) * cos(6.283185307179586 * rnd()));
}

// s778 kv8_store for one row of 128
static void store_row(uint8_t *dst, const float *v) {
  for (int b = 0; b < 4; b++) {
    float amax = 0;
    for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[b * 32 + i]));
    uint8_t *blk = dst + b * 34;
    if (amax == 0) { blk[0] = blk[1] = 0; memset(blk + 2, 128, 32); continue; }
    _Float16 h = (_Float16)(amax / 127.0f);
    float d = (float)h;
    uint16_t bits; memcpy(&bits, &h, 2);
    blk[0] = bits & 0xff; blk[1] = bits >> 8;
    for (int i = 0; i < 32; i++) {
      int q = (int)lrintf(v[b * 32 + i] / d);
      q = q > 127 ? 127 : q < -127 ? -127 : q;
      blk[2 + i] = (uint8_t)(q + 128);
    }
  }
}

static void init(void) {
  size_t n = (size_t)LAYERS * NKV * CTX;
  Kc = aligned_alloc(64, n * ROWB); Vc = aligned_alloc(64, n * ROWB);
  Kr = aligned_alloc(64, n * D); Ks = aligned_alloc(64, n * 4 * 4);
  float row[D];
  for (size_t r = 0; r < n; r++) {
    for (int i = 0; i < D; i++) row[i] = gauss();
    store_row(Kc + r * ROWB, row);
    for (int b = 0; b < 4; b++) { // repack view of same K
      const uint8_t *blk = Kc + r * ROWB + b * 34;
      uint16_t bits = blk[0] | (blk[1] << 8);
      _Float16 h; memcpy(&h, &bits, 2);
      Ks[r * 4 + b] = (float)h;
      memcpy(Kr + r * D + b * 32, blk + 2, 32);
    }
    for (int i = 0; i < D; i++) row[i] = gauss();
    store_row(Vc + r * ROWB, row);
  }
  for (int l = 0; l < LAYERS; l++)
    for (int h = 0; h < NKV * GROUP; h++) {
      for (int i = 0; i < D; i++) Qf[l][h][i] = gauss();
      for (int b = 0; b < 4; b++) {
        float amax = 0;
        for (int i = 0; i < 32; i++)
          amax = fmaxf(amax, fabsf(Qf[l][h][b * 32 + i]));
        float dq = amax / 127.0f;
        Qdq[l][h][b] = dq; Qsum[l][h][b] = 0;
        for (int i = 0; i < 32; i++) {
          int q = (int)lrintf(Qf[l][h][b * 32 + i] / dq);
          q = q > 127 ? 127 : q < -127 ? -127 : q;
          Qi[l][h][b * 32 + i] = (int8_t)q;
          Qsum[l][h][b] += q;
        }
      }
    }
}

// faithful s778 kv8_load: 16 elems at byte ptr p (block scale at p-2-(off%32))
// here p points at the 16 bytes, d passed in.
static inline __m512 kv8_load16(const uint8_t *p, float d) {
  __m512i w = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)p));
  __m512 f = _mm512_castsi512_ps(
      _mm512_or_si512(w, _mm512_set1_epi32(0x4b000000)));
  return _mm512_mul_ps(_mm512_sub_ps(f, _mm512_set1_ps(8388736.0f)),
                       _mm512_set1_ps(d));
}
static inline float block_d(const uint8_t *blk) {
  uint16_t bits = blk[0] | (blk[1] << 8);
  _Float16 h; memcpy(&h, &bits, 2);
  return (float)h;
}

// ---- QK arms: fill scores[GROUP][CTX] for one (layer,kv) ----
static void qk_dequant(int l, int kv) {
  const uint8_t *kbase = Kc + ((size_t)l * NKV + kv) * CTX * ROWB;
  __m512 q[GROUP][8];
  for (int g = 0; g < GROUP; g++)
    for (int i = 0; i < 8; i++)
      q[g][i] = _mm512_loadu_ps(Qf[l][kv * GROUP + g] + i * 16);
  for (int s = 0; s < CTX; s++) {
    const uint8_t *row = kbase + (size_t)s * ROWB;
    __m512 a[GROUP][4];
    for (int g = 0; g < GROUP; g++)
      for (int i = 0; i < 4; i++) a[g][i] = _mm512_setzero_ps();
    for (int b = 0; b < 4; b++) {
      float d = block_d(row + b * 34);
      for (int half = 0; half < 2; half++) {
        __m512 k = kv8_load16(row + b * 34 + 2 + half * 16, d);
        for (int g = 0; g < GROUP; g++)
          a[g][b] = _mm512_fmadd_ps(k, q[g][b * 2 + half], a[g][b]);
      }
    }
    for (int g = 0; g < GROUP; g++)
      scores[g][s] = _mm512_reduce_add_ps(
          _mm512_add_ps(_mm512_add_ps(a[g][0], a[g][1]),
                        _mm512_add_ps(a[g][2], a[g][3]))) * SCALE;
  }
}

static inline int hsum256(__m256i v) {
  __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),
                            _mm256_extracti128_si256(v, 1));
  s = _mm_hadd_epi32(s, s);
  s = _mm_hadd_epi32(s, s);
  return _mm_cvtsi128_si32(s);
}

// v2: scaled-lane accumulation (ggml-style): dpbusd lanes -> f32,
// mul by block scale broadcast, add to vector acc; one reduce/head.
// Bias correction -128*sum_b dk_b*dq_b*qsum_b as scalar FMA chain.
static void qk_int(int l, int kv) {
  const uint8_t *kbase = Kc + ((size_t)l * NKV + kv) * CTX * ROWB;
  __m256i q[GROUP][4];
  float cq[GROUP][4];
  for (int g = 0; g < GROUP; g++)
    for (int b = 0; b < 4; b++) {
      q[g][b] = _mm256_loadu_si256(
          (const __m256i *)(Qi[l][kv * GROUP + g] + b * 32));
      cq[g][b] = Qdq[l][kv * GROUP + g][b] * (float)Qsum[l][kv * GROUP + g][b];
    }
  for (int s = 0; s < CTX; s++) {
    const uint8_t *row = kbase + (size_t)s * ROWB;
    __m256 acc[GROUP] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
    float corr[GROUP] = {0, 0};
    for (int b = 0; b < 4; b++) {
      __m256i k = _mm256_loadu_si256((const __m256i *)(row + b * 34 + 2));
      float dk = block_d(row + b * 34);
      for (int g = 0; g < GROUP; g++) {
        __m256i dot = _mm256_dpbusd_epi32(_mm256_setzero_si256(), k, q[g][b]);
        float sc = Qdq[l][kv * GROUP + g][b] * dk;
        acc[g] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot),
                                 _mm256_set1_ps(sc), acc[g]);
        corr[g] += dk * cq[g][b];
      }
    }
    for (int g = 0; g < GROUP; g++) {
      __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(acc[g]),
                               _mm256_extractf128_ps(acc[g], 1));
      s128 = _mm_hadd_ps(s128, s128);
      s128 = _mm_hadd_ps(s128, s128);
      scores[g][s] = (_mm_cvtss_f32(s128) - 128.0f * corr[g]) * SCALE;
    }
  }
}

static void qk_repack(int l, int kv) {
  size_t base = ((size_t)l * NKV + kv) * CTX;
  const uint8_t *kbase = Kr + base * D;
  const float *sbase = Ks + base * 4;
  __m512i q[GROUP][2];
  __m512 dqperm[GROUP][2]; // [dq_{2h}]*8 ++ [dq_{2h+1}]*8
  float cq[GROUP][4];
  for (int g = 0; g < GROUP; g++) {
    for (int i = 0; i < 2; i++) {
      q[g][i] = _mm512_loadu_si512(Qi[l][kv * GROUP + g] + i * 64);
      dqperm[g][i] = _mm512_insertf32x8(
          _mm512_castps256_ps512(_mm256_set1_ps(Qdq[l][kv * GROUP + g][i * 2])),
          _mm256_set1_ps(Qdq[l][kv * GROUP + g][i * 2 + 1]), 1);
    }
    for (int b = 0; b < 4; b++)
      cq[g][b] = Qdq[l][kv * GROUP + g][b] * (float)Qsum[l][kv * GROUP + g][b];
  }
  // dk lane index: lanes 0-7 -> dk[0], 8-15 -> dk[1] (half 0); +2 for half 1
  const __m512i idx0 = _mm512_set_epi32(1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0);
  const __m512i idx1 = _mm512_set_epi32(3,3,3,3,3,3,3,3,2,2,2,2,2,2,2,2);
  for (int s = 0; s < CTX; s++) {
    const uint8_t *row = kbase + (size_t)s * D;
    const float *dk = sbase + (size_t)s * 4;
    __m512 dkvec = _mm512_castps128_ps512(_mm_loadu_ps(dk));
    __m512 dkperm[2] = {_mm512_permutexvar_ps(idx0, dkvec),
                        _mm512_permutexvar_ps(idx1, dkvec)};
    __m512 acc[GROUP] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    for (int half = 0; half < 2; half++) {
      __m512i k = _mm512_loadu_si512(row + half * 64);
      for (int g = 0; g < GROUP; g++) {
        __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), k, q[g][half]);
        acc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot),
                                 _mm512_mul_ps(dkperm[half], dqperm[g][half]),
                                 acc[g]);
      }
    }
    for (int g = 0; g < GROUP; g++) {
      float corr = dk[0] * cq[g][0] + dk[1] * cq[g][1]
                 + dk[2] * cq[g][2] + dk[3] * cq[g][3];
      scores[g][s] = (_mm512_reduce_add_ps(acc[g]) - 128.0f * corr) * SCALE;
    }
  }
}

// ---- shared softmax + V (s778 dequant pair) ----
static void softmax_v(int l, int kv) {
  const uint8_t *vbase = Vc + ((size_t)l * NKV + kv) * CTX * ROWB;
  for (int g = 0; g < GROUP; g++) {
    float mx = -1e30f;
    for (int s = 0; s < CTX; s++) mx = fmaxf(mx, scores[g][s]);
    float den = 0;
    for (int s = 0; s < CTX; s++) { probs[g][s] = expf(scores[g][s] - mx); den += probs[g][s]; }
    for (int s = 0; s < CTX; s++) probs[g][s] /= den;
  }
  __m512 o[GROUP][8];
  for (int g = 0; g < GROUP; g++)
    for (int i = 0; i < 8; i++) o[g][i] = _mm512_setzero_ps();
  for (int s = 0; s < CTX; s++) {
    const uint8_t *row = vbase + (size_t)s * ROWB;
    __m512 p[GROUP] = {_mm512_set1_ps(probs[0][s]), _mm512_set1_ps(probs[1][s])};
    for (int b = 0; b < 4; b++) {
      float d = block_d(row + b * 34);
      for (int half = 0; half < 2; half++) {
        __m512 v = kv8_load16(row + b * 34 + 2 + half * 16, d);
        for (int g = 0; g < GROUP; g++)
          o[g][b * 2 + half] = _mm512_fmadd_ps(v, p[g], o[g][b * 2 + half]);
      }
    }
  }
  for (int g = 0; g < GROUP; g++)
    for (int i = 0; i < 8; i++)
      _mm512_storeu_ps(outv[g] + i * 16, o[g][i]);
  sink += outv[0][0] + outv[1][127];
}

typedef void (*qk_fn)(int, int);
static void pass(qk_fn qk, int full) {
  for (int l = 0; l < LAYERS; l++)
    for (int kv = 0; kv < NKV; kv++) {
      qk(l, kv);
      if (full) softmax_v(l, kv);
      else sink += scores[0][CTX - 1] + scores[1][0];
    }
}

static double now(void) {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmpd(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double median(double *v, int n) {
  qsort(v, n, sizeof(double), cmpd);
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// paired AB/BA: returns median time ratio a/b (>1 means b faster)
static void paired(const char *name, qk_fn a, qk_fn b, int full, int rounds) {
  double *ratio = malloc(rounds * sizeof(double));
  double *ta = malloc(rounds * sizeof(double));
  double *tb = malloc(rounds * sizeof(double));
  for (int r = 0; r < rounds; r++) {
    double t0, t1, t2;
    if (r % 2 == 0) {
      t0 = now(); pass(a, full); t1 = now(); pass(b, full); t2 = now();
      ta[r] = t1 - t0; tb[r] = t2 - t1;
    } else {
      t0 = now(); pass(b, full); t1 = now(); pass(a, full); t2 = now();
      tb[r] = t1 - t0; ta[r] = t2 - t1;
    }
    ratio[r] = ta[r] / tb[r];
    printf("  %s round%d a=%.3fms b=%.3fms ratio=%.4f loadavg=", name, r,
           ta[r] * 1e3, tb[r] * 1e3, ratio[r]);
    FILE *f = fopen("/proc/loadavg", "r"); char buf[64] = {0};
    if (f) { if (!fgets(buf, 64, f)) buf[0] = 0; fclose(f); }
    printf("%s", buf);
    fflush(stdout);
  }
  double mn = ratio[0], mx = ratio[0];
  for (int r = 0; r < rounds; r++) { mn = fmin(mn, ratio[r]); mx = fmax(mx, ratio[r]); }
  printf("RESULT %s median_ratio=%.4f min=%.4f max=%.4f a_med=%.3fms b_med=%.3fms rounds=%d\n",
         name, median(ratio, rounds), mn, mx, median(ta, rounds) * 1e3,
         median(tb, rounds) * 1e3, rounds);
  free(ratio); free(ta); free(tb);
}

static void verify(void) {
  // exact int dots vs int64 reference, every row/head/block
  long bad = 0, checked = 0;
  for (int l = 0; l < LAYERS; l++)
    for (int kv = 0; kv < NKV; kv++) {
      const uint8_t *kbase = Kc + ((size_t)l * NKV + kv) * CTX * ROWB;
      for (int s = 0; s < CTX; s++) {
        const uint8_t *row = kbase + (size_t)s * ROWB;
        for (int b = 0; b < 4; b++)
          for (int g = 0; g < GROUP; g++) {
            __m256i k = _mm256_loadu_si256((const __m256i *)(row + b * 34 + 2));
            __m256i q = _mm256_loadu_si256(
                (const __m256i *)(Qi[l][kv * GROUP + g] + b * 32));
            int fast = hsum256(_mm256_dpbusd_epi32(_mm256_setzero_si256(), k, q))
                       - 128 * Qsum[l][kv * GROUP + g][b];
            int64_t ref = 0;
            for (int i = 0; i < 32; i++)
              ref += (int64_t)Qi[l][kv * GROUP + g][b * 32 + i] *
                     ((int)row[b * 34 + 2 + i] - 128);
            if (fast != ref) bad++;
            checked++;
          }
      }
    }
  printf("exact int dots: %ld checked, %ld mismatches\n", checked, bad);

  // score error + softmax KL, int & repack vs dequant, all heads
  static float ref[GROUP][CTX];
  double se = 0, mxe = 0, kl_sum = 0, kl_max = 0;
  long cnt = 0, heads = 0;
  for (int arm = 0; arm < 2; arm++) {
    se = 0; mxe = 0; kl_sum = 0; kl_max = 0; cnt = 0; heads = 0;
    for (int l = 0; l < LAYERS; l++)
      for (int kv = 0; kv < NKV; kv++) {
        qk_dequant(l, kv); memcpy(ref, scores, sizeof(ref));
        if (arm == 0) qk_int(l, kv); else qk_repack(l, kv);
        for (int g = 0; g < GROUP; g++) {
          double mr = -1e30, mi = -1e30;
          for (int s = 0; s < CTX; s++) {
            double e = fabs((double)scores[g][s] - ref[g][s]);
            se += e * e; mxe = fmax(mxe, e); cnt++;
            mr = fmax(mr, ref[g][s]); mi = fmax(mi, scores[g][s]);
          }
          double dr = 0, di = 0;
          for (int s = 0; s < CTX; s++) {
            dr += exp(ref[g][s] - mr); di += exp(scores[g][s] - mi);
          }
          double kl = 0; // KL(p_ref || p_int)
          for (int s = 0; s < CTX; s++) {
            double pr = exp(ref[g][s] - mr) / dr;
            double pi = exp(scores[g][s] - mi) / di;
            if (pr > 0) kl += pr * log(pr / pi);
          }
          kl_sum += kl; kl_max = fmax(kl_max, kl); heads++;
        }
      }
    printf("%s vs dequant: score RMS=%.6f max=%.6f  KL mean=%.3e max=%.3e heads=%ld\n",
           arm == 0 ? "int" : "repack", sqrt(se / cnt), mxe,
           kl_sum / heads, kl_max, heads);
  }
}

int main(void) {
  init();
  verify();
  for (int i = 0; i < 2; i++) { pass(qk_dequant, 1); pass(qk_int, 1); pass(qk_repack, 1); }
  printf("paired QK-only ctx%d [t1]:\n", CTX);
  paired("qk dequant/int", qk_dequant, qk_int, 0, 21);
  paired("qk int/repack", qk_int, qk_repack, 0, 21);
  paired("qk dequant/dequant AA", qk_dequant, qk_dequant, 0, 11);
  printf("paired full-attn (QK+softmax+V) ctx%d [t1]:\n", CTX);
  paired("full dequant/int", qk_dequant, qk_int, 1, 21);
  paired("full dequant/repack", qk_dequant, qk_repack, 1, 21);
  printf("sink=%f\n", sink);
  return 0;
}
