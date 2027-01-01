// s872 spike: vector exp + integer V on s869 repack-QK, decode
// shape ctx2048 d128 nkv8 group2 layers28. QK identical all arms.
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
#define NCHUNK (CTX / 64)
#define SCALE 0.08838834764831845f // 1/sqrt(128)

static uint8_t *Vc;   // [L][NKV][CTX][ROWB] s778 layout
static uint8_t *Kr;   // repacked K bytes [..][CTX][128]
static float *Ks;     // repacked K scales [..][CTX][4]
static uint8_t *Vt;   // transposed V [L][NKV][NCHUNK][16 t][D][4B]
static float *Vs;     // V scales [L][NKV][4][CTX]
static float Qf[LAYERS][NKV * GROUP][D];
static int8_t Qi[LAYERS][NKV * GROUP][D];
static float Qdq[LAYERS][NKV * GROUP][4];
static int Qsum[LAYERS][NKV * GROUP][4];
static float scores[GROUP][CTX], probs[GROUP][CTX];
static float outv[GROUP][D];
static double sink;

static uint64_t rngs = 0x8721234567abcdefULL;
static double rnd(void) {
  rngs ^= rngs >> 12; rngs ^= rngs << 25; rngs ^= rngs >> 27;
  return ((rngs * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0) + 1e-12;
}
static float gauss(void) {
  return (float)(sqrt(-2.0 * log(rnd())) * cos(6.283185307179586 * rnd()));
}

// s778 kv8_store for one row of 128 (same as s869)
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
static inline float block_d(const uint8_t *blk) {
  uint16_t bits = blk[0] | (blk[1] << 8);
  _Float16 h; memcpy(&h, &bits, 2);
  return (float)h;
}

static void init(void) {
  size_t n = (size_t)LAYERS * NKV * CTX;
  Vc = aligned_alloc(64, n * ROWB);
  Kr = aligned_alloc(64, n * D); Ks = aligned_alloc(64, n * 4 * 4);
  Vt = aligned_alloc(64, n * D); Vs = aligned_alloc(64, n * 4 * 4);
  float row[D];
  for (int l = 0; l < LAYERS; l++)
    for (int kv = 0; kv < NKV; kv++) {
      size_t base = ((size_t)l * NKV + kv) * CTX;
      for (int s = 0; s < CTX; s++) {
        size_t r = base + s;
        for (int i = 0; i < D; i++) row[i] = gauss();
        uint8_t krow[ROWB]; store_row(krow, row);
        for (int b = 0; b < 4; b++) {
          Ks[r * 4 + b] = block_d(krow + b * 34);
          memcpy(Kr + r * D + b * 32, krow + b * 34 + 2, 32);
        }
        for (int i = 0; i < D; i++) row[i] = gauss();
        store_row(Vc + r * ROWB, row);
        for (int b = 0; b < 4; b++) {
          Vs[(base * 4) + b * CTX + s] = block_d(Vc + r * ROWB + b * 34);
          for (int i = 0; i < 32; i++) {
            int d = b * 32 + i;
            // Vt[l][kv][chunk][t][d][s%4], chunk=s/64, t=(s%64)/4
            size_t off = (((size_t)(l * NKV + kv) * NCHUNK + s / 64) * 16 +
                          (s % 64) / 4) * D * 4 + (size_t)d * 4 + (s % 4);
            Vt[off] = Vc[r * ROWB + b * 34 + 2 + i];
          }
        }
      }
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

static inline __m512 kv8_load16(const uint8_t *p, float d) {
  __m512i w = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)p));
  __m512 f = _mm512_castsi512_ps(
      _mm512_or_si512(w, _mm512_set1_epi32(0x4b000000)));
  return _mm512_mul_ps(_mm512_sub_ps(f, _mm512_set1_ps(8388736.0f)),
                       _mm512_set1_ps(d));
}

// s869 qk_repack, verbatim
static void qk_repack(int l, int kv) {
  size_t base = ((size_t)l * NKV + kv) * CTX;
  const uint8_t *kbase = Kr + base * D;
  const float *sbase = Ks + base * 4;
  __m512i q[GROUP][2];
  __m512 dqperm[GROUP][2];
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

// ---- softmax arms ----
static void softmax_scalar(void) {
  for (int g = 0; g < GROUP; g++) {
    float mx = -1e30f;
    for (int s = 0; s < CTX; s++) mx = fmaxf(mx, scores[g][s]);
    float den = 0;
    for (int s = 0; s < CTX; s++) { probs[g][s] = expf(scores[g][s] - mx); den += probs[g][s]; }
    for (int s = 0; s < CTX; s++) probs[g][s] /= den;
  }
}

// deg-7 Taylor exp, |r|<=ln2/2 after range reduction
static inline __m512 vexp512(__m512 x) {
  x = _mm512_max_ps(x, _mm512_set1_ps(-80.0f));
  __m512i k = _mm512_cvtps_epi32(
      _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)));
  __m512 kf = _mm512_cvtepi32_ps(k);
  __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693145751953125f), x);
  r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.428606765330187e-6f), r);
  __m512 p = _mm512_set1_ps(1.0f / 5040.0f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 720.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  __m512i bits = _mm512_slli_epi32(_mm512_add_epi32(k, _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(bits));
}
static void softmax_vec(void) {
  for (int g = 0; g < GROUP; g++) {
    __m512 mxv = _mm512_set1_ps(-1e30f);
    for (int s = 0; s < CTX; s += 16)
      mxv = _mm512_max_ps(mxv, _mm512_loadu_ps(scores[g] + s));
    __m512 mx = _mm512_set1_ps(_mm512_reduce_max_ps(mxv));
    __m512 denv = _mm512_setzero_ps();
    for (int s = 0; s < CTX; s += 16) {
      __m512 e = vexp512(_mm512_sub_ps(_mm512_loadu_ps(scores[g] + s), mx));
      _mm512_storeu_ps(probs[g] + s, e);
      denv = _mm512_add_ps(denv, e);
    }
    __m512 inv = _mm512_set1_ps(1.0f / _mm512_reduce_add_ps(denv));
    for (int s = 0; s < CTX; s += 16)
      _mm512_storeu_ps(probs[g] + s,
                       _mm512_mul_ps(_mm512_loadu_ps(probs[g] + s), inv));
  }
}

// ---- V arms ----
static void v_dequant(int l, int kv) {
  const uint8_t *vbase = Vc + ((size_t)l * NKV + kv) * CTX * ROWB;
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

// quantize c=p*dv over one 64-chunk to i8; returns scale, sum
static float quant_pq(const float *p, const float *dv, int8_t *pq, int *sum) {
  __m512 c[4], mxv = _mm512_setzero_ps();
  for (int i = 0; i < 4; i++) {
    c[i] = _mm512_mul_ps(_mm512_loadu_ps(p + i * 16),
                         _mm512_loadu_ps(dv + i * 16));
    mxv = _mm512_max_ps(mxv, c[i]); // c >= 0
  }
  float amax = _mm512_reduce_max_ps(mxv);
  float scale = amax / 127.0f;
  __m512 inv = _mm512_set1_ps(amax > 0 ? 127.0f / amax : 0.0f);
  __m512i sv = _mm512_setzero_si512();
  for (int i = 0; i < 4; i++) {
    __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(c[i], inv));
    sv = _mm512_add_epi32(sv, q);
    _mm_storeu_si128((__m128i *)(pq + i * 16), _mm512_cvtepi32_epi8(q));
  }
  *sum = _mm512_reduce_add_epi32(sv);
  return scale;
}

static void v_int(int l, int kv) {
  size_t hk = (size_t)l * NKV + kv;
  const uint8_t *vt = Vt + hk * NCHUNK * 16 * D * 4;
  const float *vs = Vs + hk * 4 * CTX;
  __m512 o[GROUP][8];
  for (int g = 0; g < GROUP; g++)
    for (int i = 0; i < 8; i++) o[g][i] = _mm512_setzero_ps();
  int8_t pq[64];
  for (int chunk = 0; chunk < NCHUNK; chunk++) {
    const uint8_t *vc = vt + (size_t)chunk * 16 * D * 4;
    for (int g = 0; g < GROUP; g++)
      for (int b = 0; b < 4; b++) {
        int sum;
        float scale = quant_pq(probs[g] + chunk * 64,
                               vs + b * CTX + chunk * 64, pq, &sum);
        __m512 corr = _mm512_set1_ps(-128.0f * (float)sum);
        __m512 sc = _mm512_set1_ps(scale);
        for (int dg = 0; dg < 2; dg++) { // 16 d-lanes per dpbusd acc
          __m512i acc = _mm512_setzero_si512();
          for (int t = 0; t < 16; t++) {
            __m512i a = _mm512_loadu_si512(
                vc + ((size_t)t * D + b * 32 + dg * 16) * 4);
            uint32_t pq32; memcpy(&pq32, pq + t * 4, 4);
            acc = _mm512_dpbusd_epi32(acc, a, _mm512_set1_epi32((int)pq32));
          }
          int oi = b * 2 + dg;
          o[g][oi] = _mm512_fmadd_ps(
              _mm512_add_ps(_mm512_cvtepi32_ps(acc), corr), sc, o[g][oi]);
        }
      }
  }
  for (int g = 0; g < GROUP; g++)
    for (int i = 0; i < 8; i++)
      _mm512_storeu_ps(outv[g] + i * 16, o[g][i]);
  sink += outv[0][0] + outv[1][127];
}

typedef void (*arm_fn)(int, int);
static void arm_base(int l, int kv) { qk_repack(l, kv); softmax_scalar(); v_dequant(l, kv); }
static void arm_vexp(int l, int kv) { qk_repack(l, kv); softmax_vec(); v_dequant(l, kv); }
static void arm_intv(int l, int kv) { qk_repack(l, kv); softmax_scalar(); v_int(l, kv); }
static void arm_both(int l, int kv) { qk_repack(l, kv); softmax_vec(); v_int(l, kv); }

// REPS inside each timed pass: single passes are bimodal
// (~12 vs ~80 ms) under VM cgroup quota throttling, which
// corrupts paired medians; multi-rep passes throttle both
// arms proportionally. Times reported per pass (total/REPS).
#define REPS 8
static void pass(arm_fn a) {
  for (int rep = 0; rep < REPS; rep++)
    for (int l = 0; l < LAYERS; l++)
      for (int kv = 0; kv < NKV; kv++) a(l, kv);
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
static void paired(const char *name, arm_fn a, arm_fn b, int rounds) {
  double *ratio = malloc(rounds * sizeof(double));
  double *ta = malloc(rounds * sizeof(double));
  double *tb = malloc(rounds * sizeof(double));
  for (int r = 0; r < rounds; r++) {
    double t0, t1, t2;
    if (r % 2 == 0) {
      t0 = now(); pass(a); t1 = now(); pass(b); t2 = now();
      ta[r] = (t1 - t0) / REPS; tb[r] = (t2 - t1) / REPS;
    } else {
      t0 = now(); pass(b); t1 = now(); pass(a); t2 = now();
      tb[r] = (t1 - t0) / REPS; ta[r] = (t2 - t1) / REPS;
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
  // vector exp vs expf grid
  double maxrel = 0;
  for (int i = 0; i <= 80000; i++) {
    float x = -80.0f + i * 0.001f;
    float buf[16]; _mm512_storeu_ps(buf, vexp512(_mm512_set1_ps(x)));
    double ref = exp((double)x);
    maxrel = fmax(maxrel, fabs(buf[0] - ref) / ref);
  }
  printf("vexp vs exp grid [-80,0]: max rel err=%.3e\n", maxrel);

  static float refp[GROUP][CTX], refo[GROUP][D];
  double kl_sum = 0, kl_max = 0, se_i = 0, se_b = 0, ref2 = 0, mx_i = 0, mx_b = 0;
  long heads = 0, bad = 0, checked = 0;
  for (int l = 0; l < LAYERS; l++)
    for (int kv = 0; kv < NKV; kv++) {
      qk_repack(l, kv);
      softmax_scalar(); memcpy(refp, probs, sizeof(refp));
      v_dequant(l, kv); memcpy(refo, outv, sizeof(refo));
      // KL base||vexp
      softmax_vec();
      for (int g = 0; g < GROUP; g++) {
        double kl = 0;
        for (int s = 0; s < CTX; s++)
          if (refp[g][s] > 0) kl += refp[g][s] * log(refp[g][s] / probs[g][s]);
        kl_sum += kl; kl_max = fmax(kl_max, kl); heads++;
      }
      // intv output error (scalar probs, isolates pq quant)
      memcpy(probs, refp, sizeof(probs));
      v_int(l, kv);
      for (int g = 0; g < GROUP; g++)
        for (int d = 0; d < D; d++) {
          double e = outv[g][d] - refo[g][d];
          se_i += e * e; mx_i = fmax(mx_i, fabs(e));
          ref2 += (double)refo[g][d] * refo[g][d];
        }
      // both output error
      softmax_vec(); v_int(l, kv);
      for (int g = 0; g < GROUP; g++)
        for (int d = 0; d < D; d++) {
          double e = outv[g][d] - refo[g][d];
          se_b += e * e; mx_b = fmax(mx_b, fabs(e));
        }
      // exact int dots vs int64 (scalar probs pq, every d/chunk)
      memcpy(probs, refp, sizeof(probs));
      size_t hk = (size_t)l * NKV + kv;
      const uint8_t *vt = Vt + hk * NCHUNK * 16 * D * 4;
      const float *vs = Vs + hk * 4 * CTX;
      int8_t pq[64];
      for (int chunk = 0; chunk < NCHUNK; chunk++)
        for (int g = 0; g < GROUP; g++)
          for (int b = 0; b < 4; b++) {
            int sum; quant_pq(probs[g] + chunk * 64, vs + b * CTX + chunk * 64, pq, &sum);
            for (int dg = 0; dg < 2; dg++) {
              __m512i acc = _mm512_setzero_si512();
              for (int t = 0; t < 16; t++) {
                __m512i a = _mm512_loadu_si512(
                    vt + ((size_t)chunk * 16 + t) * D * 4 + (b * 32 + dg * 16) * 4);
                uint32_t pq32; memcpy(&pq32, pq + t * 4, 4);
                acc = _mm512_dpbusd_epi32(acc, a, _mm512_set1_epi32((int)pq32));
              }
              int32_t lanes[16]; _mm512_storeu_si512(lanes, acc);
              for (int j = 0; j < 16; j++) {
                int d = b * 32 + dg * 16 + j;
                int64_t ref = 0;
                for (int s = 0; s < 64; s++) {
                  const uint8_t *row = Vc + (hk * CTX + chunk * 64 + s) * ROWB;
                  ref += (int64_t)(uint8_t)row[b * 34 + 2 + (d % 32)] * pq[s];
                }
                if (lanes[j] != ref) bad++;
                checked++;
              }
            }
          }
    }
  long nout = (long)LAYERS * NKV * GROUP * D;
  printf("KL(p_base||p_vexp) mean=%.3e max=%.3e heads=%ld\n",
         kl_sum / heads, kl_max, heads);
  printf("intv out vs base: relRMS=%.5f maxabs=%.6f baseRMS=%.6f n=%ld\n",
         sqrt(se_i / ref2), mx_i, sqrt(ref2 / nout), nout);
  printf("both out vs base: relRMS=%.5f maxabs=%.6f\n", sqrt(se_b / ref2), mx_b);
  printf("exact int V dots: %ld checked, %ld mismatches\n", checked, bad);
}

int main(void) {
  init();
  verify();
  for (int i = 0; i < 2; i++) { pass(arm_base); pass(arm_vexp); pass(arm_intv); pass(arm_both); }
  printf("paired full-attn ctx%d [t1]:\n", CTX);
  paired("full base/vexp", arm_base, arm_vexp, 15);
  paired("full base/intv", arm_base, arm_intv, 15);
  paired("full base/both", arm_base, arm_both, 15);
  paired("full base/base AA", arm_base, arm_base, 9);
  printf("sink=%f\n", sink);
  return 0;
}
