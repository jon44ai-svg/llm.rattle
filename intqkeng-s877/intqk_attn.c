// s877 foreign-C TU: repacked-K int-QK + vector exp + q8 V
// decode attention (s869/s872/s875 kernels, variable ctx).
// UNPROVED like the VNNI TUs: exactness/quality rest on the
// gen_sha/KL gates in README.md, not machine proof. Opt-in
// only (--kv intqk); default engine path never calls this.
// Kernels carry target attributes; TU compiles x86-64-v2 and
// intqk_supported() gates every entry (q8 fallback in .rt).
#include <immintrin.h>
// no libm in image link: local fmax/exp only
#include <stdint.h>
#include <string.h>

#define D 128
#define ROWB 136 // q8 V row: 4 blocks * 34

int intqk_supported(void) {
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512bw") &&
         __builtin_cpu_supports("avx512vl") &&
         __builtin_cpu_supports("avx512dq") &&
         __builtin_cpu_supports("avx512vnni");
}


static inline float fmax2(float a, float b) { return a > b ? a : b; }
// Scalar deg-7 exp (softmax tail, x<=0): same poly as vexp512.
static inline float exp_scalar(float x) {
  if (x < -80.0f) x = -80.0f;
  int k = (int)(x * 1.4426950408889634f +
                (x >= 0 ? 0.5f : -0.5f));
  float r = x - (float)k * 0.693145751953125f -
            (float)k * 1.428606765330187e-6f;
  float p = 1.0f / 5040.0f;
  p = p * r + 1.0f / 720.0f;
  p = p * r + 1.0f / 120.0f;
  p = p * r + 1.0f / 24.0f;
  p = p * r + 1.0f / 6.0f;
  p = p * r + 0.5f;
  p = p * r + 1.0f;
  p = p * r + 1.0f;
  uint32_t bits = (uint32_t)(k + 127) << 23;
  float scale;
  memcpy(&scale, &bits, 4);
  return p * scale;
}

#define TGT __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")))

// Vectorized quantize one 128 row (s875 write fence): biased
// bytes + f16-rounded block scales (same d as s778 q8 store;
// rounding is cvtps RNE, q8 store is round-half-up: candidate
// numerics, measured by the KL gate).
TGT static void quant_row_vec(const float *v, uint8_t *bytes,
                              float *scales) {
  for (int b = 0; b < 4; b++) {
    __m512 a0 = _mm512_loadu_ps(v + b * 32);
    __m512 a1 = _mm512_loadu_ps(v + b * 32 + 16);
    float amax = fmax2(_mm512_reduce_max_ps(_mm512_abs_ps(a0)),
                       _mm512_reduce_max_ps(_mm512_abs_ps(a1)));
    float d = (float)(_Float16)(amax / 127.0f);
    scales[b] = d;
    __m512 inv = _mm512_set1_ps(d > 0 ? 1.0f / d : 0.0f);
    __m512i q0 = _mm512_add_epi32(
        _mm512_cvtps_epi32(_mm512_mul_ps(a0, inv)),
        _mm512_set1_epi32(128));
    __m512i q1 = _mm512_add_epi32(
        _mm512_cvtps_epi32(_mm512_mul_ps(a1, inv)),
        _mm512_set1_epi32(128));
    _mm_storeu_si128((__m128i *)(bytes + b * 32),
                     _mm512_cvtepi32_epi8(q0));
    _mm_storeu_si128((__m128i *)(bytes + b * 32 + 16),
                     _mm512_cvtepi32_epi8(q1));
  }
}

// Append hook: repacked K row + scales. No-op unsupported
// (decode then falls back to q8 layout, dual-stored in .rt).
void intqk_store_k(const float *row, uint8_t *repack,
                   float *scales, size_t elem_base) {
  if (!intqk_supported()) return;
  quant_row_vec(row, repack + elem_base,
                scales + elem_base / 32);
}

// Quantize one Q head: signed bytes, f32 block scales, sums.
TGT static void quant_q(const float *v, int8_t *qi, float *dq,
                        int *qsum) {
  for (int b = 0; b < 4; b++) {
    __m512 a0 = _mm512_loadu_ps(v + b * 32);
    __m512 a1 = _mm512_loadu_ps(v + b * 32 + 16);
    float amax = fmax2(_mm512_reduce_max_ps(_mm512_abs_ps(a0)),
                       _mm512_reduce_max_ps(_mm512_abs_ps(a1)));
    float d = amax / 127.0f;
    dq[b] = d;
    __m512 inv = _mm512_set1_ps(d > 0 ? 1.0f / d : 0.0f);
    _mm_storeu_si128((__m128i *)(qi + b * 32),
                     _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(
                         _mm512_mul_ps(a0, inv))));
    _mm_storeu_si128((__m128i *)(qi + b * 32 + 16),
                     _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(
                         _mm512_mul_ps(a1, inv))));
    int sum = 0;
    for (int i = 0; i < 32; i++) sum += qi[b * 32 + i];
    qsum[b] = sum;
  }
}

TGT static inline float block_d(const uint8_t *blk) {
  uint16_t bits = (uint16_t)(blk[0] | (blk[1] << 8));
  _Float16 h;
  memcpy(&h, &bits, 2);
  return (float)h;
}

TGT static inline __m512 kv8_load16(const uint8_t *p, float d) {
  __m512i w = _mm512_cvtepu8_epi32(
      _mm_loadu_si128((const __m128i *)p));
  __m512 f = _mm512_castsi512_ps(
      _mm512_or_si512(w, _mm512_set1_epi32(0x4b000000)));
  return _mm512_mul_ps(
      _mm512_sub_ps(f, _mm512_set1_ps(8388736.0f)),
      _mm512_set1_ps(d));
}

// deg-7 Taylor exp (s872), |r|<=ln2/2 after range reduction.
TGT static inline __m512 vexp512(__m512 x) {
  x = _mm512_max_ps(x, _mm512_set1_ps(-80.0f));
  __m512i k = _mm512_cvtps_epi32(
      _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)));
  __m512 kf = _mm512_cvtepi32_ps(k);
  __m512 r = _mm512_fnmadd_ps(
      kf, _mm512_set1_ps(0.693145751953125f), x);
  r = _mm512_fnmadd_ps(
      kf, _mm512_set1_ps(1.428606765330187e-6f), r);
  __m512 p = _mm512_set1_ps(1.0f / 5040.0f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 720.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  __m512i bits = _mm512_slli_epi32(
      _mm512_add_epi32(k, _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(bits));
}

// Softmax in place scores[0..n) -> probs, vector exp + tail.
TGT static void softmax_vec(const float *scores, float *probs,
                            int n) {
  __m512 mxv = _mm512_set1_ps(-1e30f);
  int s = 0;
  for (; s + 16 <= n; s += 16)
    mxv = _mm512_max_ps(mxv, _mm512_loadu_ps(scores + s));
  float mx = _mm512_reduce_max_ps(mxv);
  for (; s < n; s++) mx = fmax2(mx, scores[s]);
  __m512 mxb = _mm512_set1_ps(mx);
  __m512 denv = _mm512_setzero_ps();
  s = 0;
  for (; s + 16 <= n; s += 16) {
    __m512 e = vexp512(
        _mm512_sub_ps(_mm512_loadu_ps(scores + s), mxb));
    _mm512_storeu_ps(probs + s, e);
    denv = _mm512_add_ps(denv, e);
  }
  float den = _mm512_reduce_add_ps(denv);
  for (; s < n; s++) {
    probs[s] = exp_scalar(scores[s] - mx);
    den += probs[s];
  }
  __m512 inv = _mm512_set1_ps(1.0f / den);
  s = 0;
  for (; s + 16 <= n; s += 16)
    _mm512_storeu_ps(probs + s,
                     _mm512_mul_ps(_mm512_loadu_ps(probs + s),
                                   inv));
  float invf = 1.0f / den;
  for (; s < n; s++) probs[s] *= invf;
}

// One kv head, GQA pair (group==2): int-QK scores, vexp
// softmax, q8-V weighted sum. n = pos+1 attended tokens.
TGT static void attn_pair(const float *q, const uint8_t *kr,
                          const float *ks, const uint8_t *vc,
                          float *attn, int ha, int n,
                          float scale, float *scores,
                          float *probs, float *scores_b,
                          float *probs_b) {
  int8_t qi[2][D];
  float dq[2][4];
  int qsum[2][4];
  for (int g = 0; g < 2; g++)
    quant_q(q + (ha + g) * D, qi[g], dq[g], qsum[g]);
  __m512i qv[2][2];
  __m512 dqperm[2][2];
  float cq[2][4];
  for (int g = 0; g < 2; g++) {
    for (int i = 0; i < 2; i++) {
      qv[g][i] = _mm512_loadu_si512(qi[g] + i * 64);
      dqperm[g][i] = _mm512_insertf32x8(
          _mm512_castps256_ps512(
              _mm256_set1_ps(dq[g][i * 2])),
          _mm256_set1_ps(dq[g][i * 2 + 1]), 1);
    }
    for (int b = 0; b < 4; b++)
      cq[g][b] = dq[g][b] * (float)qsum[g][b];
  }
  const __m512i idx0 =
      _mm512_set_epi32(1, 1, 1, 1, 1, 1, 1, 1,
                       0, 0, 0, 0, 0, 0, 0, 0);
  const __m512i idx1 =
      _mm512_set_epi32(3, 3, 3, 3, 3, 3, 3, 3,
                       2, 2, 2, 2, 2, 2, 2, 2);
  for (int s = 0; s < n; s++) {
    const uint8_t *row = kr + (size_t)s * D;
    const float *dk = ks + (size_t)s * 4;
    __m512 dkvec =
        _mm512_castps128_ps512(_mm_loadu_ps(dk));
    __m512 dkperm[2] = {_mm512_permutexvar_ps(idx0, dkvec),
                        _mm512_permutexvar_ps(idx1, dkvec)};
    __m512 acc[2] = {_mm512_setzero_ps(),
                     _mm512_setzero_ps()};
    for (int half = 0; half < 2; half++) {
      __m512i k = _mm512_loadu_si512(row + half * 64);
      for (int g = 0; g < 2; g++) {
        __m512i dot = _mm512_dpbusd_epi32(
            _mm512_setzero_si512(), k, qv[g][half]);
        acc[g] = _mm512_fmadd_ps(
            _mm512_cvtepi32_ps(dot),
            _mm512_mul_ps(dkperm[half], dqperm[g][half]),
            acc[g]);
      }
    }
    float *sc[2] = {scores, scores_b};
    for (int g = 0; g < 2; g++) {
      float corr = dk[0] * cq[g][0] + dk[1] * cq[g][1] +
                   dk[2] * cq[g][2] + dk[3] * cq[g][3];
      sc[g][s] = (_mm512_reduce_add_ps(acc[g]) -
                  128.0f * corr) * scale;
    }
  }
  softmax_vec(scores, probs, n);
  softmax_vec(scores_b, probs_b, n);
  __m512 o[2][8];
  for (int g = 0; g < 2; g++)
    for (int i = 0; i < 8; i++) o[g][i] = _mm512_setzero_ps();
  for (int s = 0; s < n; s++) {
    const uint8_t *row = vc + (size_t)s * ROWB;
    __m512 p[2] = {_mm512_set1_ps(probs[s]),
                   _mm512_set1_ps(probs_b[s])};
    for (int b = 0; b < 4; b++) {
      float d = block_d(row + b * 34);
      for (int half = 0; half < 2; half++) {
        __m512 v = kv8_load16(row + b * 34 + 2 + half * 16, d);
        for (int g = 0; g < 2; g++)
          o[g][b * 2 + half] =
              _mm512_fmadd_ps(v, p[g], o[g][b * 2 + half]);
      }
    }
  }
  for (int g = 0; g < 2; g++)
    for (int i = 0; i < 8; i++)
      _mm512_storeu_ps(attn + (ha + g) * D + i * 16, o[g][i]);
}

// Returns 1 if handled, 0 -> caller q8 fallback.
int intqk_attn_decode(const float *q, const uint8_t *krepack,
                      const float *kscales,
                      const uint8_t *vcache8, float *attn,
                      int li, int nkv, int group, int cap,
                      int pos, float scale, float *scores,
                      float *probs, float *scores_b,
                      float *probs_b) {
  if (group != 2 || !intqk_supported()) return 0;
  for (int kv = 0; kv < nkv; kv++) {
    size_t base = ((size_t)li * nkv + kv) * cap;
    attn_pair(q, krepack + base * D, kscales + base * 4,
              vcache8 + base * ROWB, attn, kv * group,
              pos + 1, scale, scores, probs, scores_b, probs_b);
  }
  return 1;
}
