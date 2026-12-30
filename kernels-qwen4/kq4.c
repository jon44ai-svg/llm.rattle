/* kernels-qwen4 (s724). See kq4.h / README.md.
 * Scalar kernels carry no-tree-vectorize so paired checks compare a
 * true scalar path against AVX2 in the same binary (s438 pattern). */
#include "kq4.h"

#include <math.h>
#include <string.h>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define KQ4_HAVE_AVX2_TARGET 1
#else
#define KQ4_HAVE_AVX2_TARGET 0
#endif

#define SCALAR __attribute__((optimize("no-tree-vectorize")))

const char *kq4_strerror(int rc) {
    switch (rc) {
    case KQ4_OK: return "KQ4_OK";
    case KQ4_ERR_NULL: return "KQ4_ERR_NULL";
    case KQ4_ERR_TYPE: return "KQ4_ERR_TYPE";
    case KQ4_ERR_UNSUPPORTED: return "KQ4_ERR_UNSUPPORTED";
    case KQ4_ERR_SHAPE: return "KQ4_ERR_SHAPE";
    case KQ4_ERR_INDEX: return "KQ4_ERR_INDEX";
    default: return "KQ4_ERR_UNKNOWN";
    }
}

/* Exact f16 -> f32 (all f16 values exactly representable in f32).
 * Reused from s438 archive/kernels-q8/q8.c. */
static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t frac = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((frac & 0x400u) == 0) { frac <<= 1; exp--; }
            frac &= 0x3ffu;
            bits = sign | ((exp + 112u) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | (0xffu << 23) | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static uint16_t load_u16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return v;
}

static int use_avx2(int force_scalar) {
#if KQ4_HAVE_AVX2_TARGET
    return !force_scalar && __builtin_cpu_supports("avx2");
#else
    (void)force_scalar;
    return 0;
#endif
}

const char *kq4_cpu_path(void) { return use_avx2(0) ? "avx2" : "scalar"; }

static int check_matvec_shape(int rows, int cols, int need_block) {
    if (rows <= 0 || cols <= 0) return KQ4_ERR_SHAPE;
    if (need_block && cols % KQ4_BLOCK_ELEMS != 0) return KQ4_ERR_SHAPE;
    return KQ4_OK;
}

/* ================= Q8_0 (s438 reuse) ================= */

SCALAR int kq4_q8_dequant_row(const uint8_t *blocks, float *y, int n_blocks) {
    if (!blocks || !y) return KQ4_ERR_NULL;
    if (n_blocks <= 0) return KQ4_ERR_SHAPE;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = blocks + (size_t)b * KQ4_Q8_BLOCK_BYTES;
        float d = f16_to_f32(load_u16(blk));
        float *out = y + (size_t)b * KQ4_BLOCK_ELEMS;
        for (int i = 0; i < KQ4_BLOCK_ELEMS; i++)
            out[i] = d * (float)(int8_t)blk[2 + i];
    }
    return KQ4_OK;
}

SCALAR int kq4_q8_matvec_f32(const uint8_t *w, const float *x, float *y,
                             int rows, int cols) {
    if (!w || !x || !y) return KQ4_ERR_NULL;
    int rc = check_matvec_shape(rows, cols, 1);
    if (rc) return rc;
    int per_row = cols / KQ4_BLOCK_ELEMS;
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < per_row; b++) {
            const uint8_t *blk =
                w + ((size_t)r * per_row + b) * KQ4_Q8_BLOCK_BYTES;
            const float *xb = x + b * KQ4_BLOCK_ELEMS;
            float d = f16_to_f32(load_u16(blk));
            for (int i = 0; i < KQ4_BLOCK_ELEMS; i++)
                acc += (d * (float)(int8_t)blk[2 + i]) * xb[i];
        }
        y[r] = acc;
    }
    return KQ4_OK;
}

SCALAR int kq4_q8_quantize_act(const float *x, int8_t *q, float *d_a,
                               int cols) {
    if (!x || !q || !d_a) return KQ4_ERR_NULL;
    if (cols <= 0 || cols % KQ4_BLOCK_ELEMS != 0) return KQ4_ERR_SHAPE;
    int nb = cols / KQ4_BLOCK_ELEMS;
    for (int b = 0; b < nb; b++) {
        const float *xb = x + b * KQ4_BLOCK_ELEMS;
        float amax = 0.0f;
        for (int i = 0; i < KQ4_BLOCK_ELEMS; i++) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d == 0.0f) ? 0.0f : 1.0f / d;
        d_a[b] = d;
        for (int i = 0; i < KQ4_BLOCK_ELEMS; i++) {
            int v = (int)lrintf(xb[i] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q[b * KQ4_BLOCK_ELEMS + i] = (int8_t)v;
        }
    }
    return KQ4_OK;
}

/* Exact per-block S = sum(qs_i * q_i); |S| <= 32*128*127 = 520192. */
SCALAR static int32_t q8_block_s_scalar(const uint8_t *blk, const int8_t *q) {
    int32_t s = 0;
    for (int i = 0; i < KQ4_BLOCK_ELEMS; i++)
        s += (int32_t)(int8_t)blk[2 + i] * (int32_t)q[i];
    return s;
}

#if KQ4_HAVE_AVX2_TARGET
/* ggml sign trick (s438): maddubs unsigned x signed; aw = |w| as u8
 * (|-128| = 128 fits), sq carries w's sign. Pair sums
 * |2*128*127| = 32512 < 32767: no saturation, exact incl. -128
 * because q is bounded to [-127,127] by the act quantizer. */
__attribute__((target("avx2")))
static int32_t q8_block_s_avx2(const uint8_t *blk, const int8_t *q) {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i w = _mm256_loadu_si256((const __m256i *)(blk + 2));
    __m256i qv = _mm256_loadu_si256((const __m256i *)q);
    __m256i aw = _mm256_sign_epi8(w, w);
    __m256i sq = _mm256_sign_epi8(qv, w);
    __m256i pairs = _mm256_maddubs_epi16(aw, sq);
    __m256i dot8 = _mm256_madd_epi16(pairs, ones16);
    __m128i lo = _mm256_castsi256_si128(dot8);
    __m128i hi = _mm256_extracti128_si256(dot8, 1);
    __m128i sum4 = _mm_add_epi32(lo, hi);
    sum4 = _mm_hadd_epi32(sum4, sum4);
    sum4 = _mm_hadd_epi32(sum4, sum4);
    return _mm_cvtsi128_si32(sum4);
}

__attribute__((target("avx2")))
static int32_t hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

/* s440 widen form on an AoS block: weight widened once, shared by
 * 4 tokens; exact for full int8 range. Writes S[4]. */
__attribute__((target("avx2")))
static void q8_block_s_widen_b4(const uint8_t *blk, const int8_t *q0,
                                int q_stride, int32_t s_out[4]) {
    __m128i wlo = _mm_loadu_si128((const __m128i *)(blk + 2));
    __m128i whi = _mm_loadu_si128((const __m128i *)(blk + 2 + 16));
    __m256i w16lo = _mm256_cvtepi8_epi16(wlo);
    __m256i w16hi = _mm256_cvtepi8_epi16(whi);
    for (int t = 0; t < 4; t++) {
        const int8_t *q = q0 + (size_t)t * q_stride;
        __m256i q16lo = _mm256_cvtepi8_epi16(
            _mm_loadu_si128((const __m128i *)q));
        __m256i q16hi = _mm256_cvtepi8_epi16(
            _mm_loadu_si128((const __m128i *)(q + 16)));
        __m256i dot = _mm256_add_epi32(_mm256_madd_epi16(w16lo, q16lo),
                                       _mm256_madd_epi16(w16hi, q16hi));
        s_out[t] = hsum_epi32(dot);
    }
}
#endif

int kq4_q8_matvec_q8(const uint8_t *w, const int8_t *q, const float *d_a,
                     float *y, int rows, int cols, int force_scalar) {
    if (!w || !q || !d_a || !y) return KQ4_ERR_NULL;
    int rc = check_matvec_shape(rows, cols, 1);
    if (rc) return rc;
    int per_row = cols / KQ4_BLOCK_ELEMS;
    int avx2 = use_avx2(force_scalar);
    for (int r = 0; r < rows; r++) {
        float acc = 0.0f;
        for (int b = 0; b < per_row; b++) {
            const uint8_t *blk =
                w + ((size_t)r * per_row + b) * KQ4_Q8_BLOCK_BYTES;
            float d_w = f16_to_f32(load_u16(blk));
            int32_t s;
#if KQ4_HAVE_AVX2_TARGET
            s = avx2 ? q8_block_s_avx2(blk, q + b * KQ4_BLOCK_ELEMS)
                     : q8_block_s_scalar(blk, q + b * KQ4_BLOCK_ELEMS);
#else
            (void)avx2;
            s = q8_block_s_scalar(blk, q + b * KQ4_BLOCK_ELEMS);
#endif
            acc += (d_w * d_a[b]) * (float)s;
        }
        y[r] = acc;
    }
    return KQ4_OK;
}

int kq4_q8_matmat_q8(const uint8_t *w, const int8_t *q, const float *d_a,
                     float *y, int rows, int cols, int tokens,
                     int force_scalar) {
    if (!w || !q || !d_a || !y) return KQ4_ERR_NULL;
    int rc = check_matvec_shape(rows, cols, 1);
    if (rc) return rc;
    if (tokens <= 0) return KQ4_ERR_SHAPE;
    int nb = cols / KQ4_BLOCK_ELEMS;
#if KQ4_HAVE_AVX2_TARGET
    if (use_avx2(force_scalar)) {
        int t = 0;
        for (; t + 4 <= tokens; t += 4) {
            for (int r = 0; r < rows; r++) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (int b = 0; b < nb; b++) {
                    const uint8_t *blk =
                        w + ((size_t)r * nb + b) * KQ4_Q8_BLOCK_BYTES;
                    float d_w = f16_to_f32(load_u16(blk));
                    int32_t s[4];
                    q8_block_s_widen_b4(blk, q + (size_t)t * cols +
                                                 b * KQ4_BLOCK_ELEMS,
                                        cols, s);
                    for (int k = 0; k < 4; k++)
                        acc[k] += (d_w * d_a[(size_t)(t + k) * nb + b]) *
                                  (float)s[k];
                }
                for (int k = 0; k < 4; k++)
                    y[(size_t)(t + k) * rows + r] = acc[k];
            }
        }
        for (; t < tokens; t++) /* tail tokens: matvec path, same order */
            kq4_q8_matvec_q8(w, q + (size_t)t * cols, d_a + (size_t)t * nb,
                             y + (size_t)t * rows, rows, cols, 0);
        return KQ4_OK;
    }
#endif
    for (int t = 0; t < tokens; t++)
        kq4_q8_matvec_q8(w, q + (size_t)t * cols, d_a + (size_t)t * nb,
                         y + (size_t)t * rows, rows, cols, 1);
    return KQ4_OK;
}

/* ================= BF16 (new) ================= */

SCALAR int kq4_bf16_dequant_row(const uint16_t *w, float *y, int n) {
    if (!w || !y) return KQ4_ERR_NULL;
    if (n <= 0) return KQ4_ERR_SHAPE;
    for (int i = 0; i < n; i++) {
        uint32_t bits = (uint32_t)w[i] << 16;
        memcpy(&y[i], &bits, sizeof bits);
    }
    return KQ4_OK;
}

SCALAR static void bf16_matvec_scalar(const uint16_t *w, const float *x,
                                      float *y, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const uint16_t *wr = w + (size_t)r * cols;
        float acc = 0.0f;
        for (int c = 0; c < cols; c++) {
            uint32_t bits = (uint32_t)wr[c] << 16;
            float wf;
            memcpy(&wf, &bits, sizeof wf);
            acc += wf * x[c];
        }
        y[r] = acc;
    }
}

#if KQ4_HAVE_AVX2_TARGET
__attribute__((target("avx2")))
static void bf16_matvec_avx2(const uint16_t *w, const float *x, float *y,
                             int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        const uint16_t *wr = w + (size_t)r * cols;
        __m256 acc = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            __m128i w16 = _mm_loadu_si128((const __m128i *)(wr + c));
            __m256i w32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(w16), 16);
            __m256 wf = _mm256_castsi256_ps(w32);
            __m256 xv = _mm256_loadu_ps(x + c);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(wf, xv)); /* no FMA */
        }
        /* fixed-order hsum of the 8 lanes */
        __m128 lo = _mm256_castps256_ps128(acc);
        __m128 hi = _mm256_extractf128_ps(acc, 1);
        __m128 s = _mm_add_ps(lo, hi);
        s = _mm_hadd_ps(s, s);
        s = _mm_hadd_ps(s, s);
        float total = _mm_cvtss_f32(s);
        for (; c < cols; c++) {
            uint32_t bits = (uint32_t)wr[c] << 16;
            float wf;
            memcpy(&wf, &bits, sizeof wf);
            total += wf * x[c];
        }
        y[r] = total;
    }
}
#endif

int kq4_bf16_matvec(const uint16_t *w, const float *x, float *y,
                    int rows, int cols, int force_scalar) {
    if (!w || !x || !y) return KQ4_ERR_NULL;
    int rc = check_matvec_shape(rows, cols, 0);
    if (rc) return rc;
#if KQ4_HAVE_AVX2_TARGET
    if (use_avx2(force_scalar)) {
        bf16_matvec_avx2(w, x, y, rows, cols);
        return KQ4_OK;
    }
#endif
    bf16_matvec_scalar(w, x, y, rows, cols);
    return KQ4_OK;
}

/* ================= IQ4_NL (new) ================= */

/* kvalues_iq4nl, ggml-common.h */
static const int8_t kq4_iq4_codebook[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113,
};

SCALAR int kq4_iq4_dequant_row(const uint8_t *blocks, float *y, int n_blocks) {
    if (!blocks || !y) return KQ4_ERR_NULL;
    if (n_blocks <= 0) return KQ4_ERR_SHAPE;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = blocks + (size_t)b * KQ4_IQ4_BLOCK_BYTES;
        float d = f16_to_f32(load_u16(blk));
        float *out = y + (size_t)b * KQ4_BLOCK_ELEMS;
        /* dequantize_row_iq4_nl order: low nibble -> j, high -> j+16 */
        for (int j = 0; j < 16; j++) {
            out[j]      = d * (float)kq4_iq4_codebook[blk[2 + j] & 0xf];
            out[j + 16] = d * (float)kq4_iq4_codebook[blk[2 + j] >> 4];
        }
    }
    return KQ4_OK;
}

int kq4_iq4_gather_rows(const uint8_t *table, int64_t n_rows, int cols,
                        const int64_t *idx, int n_idx, float *out) {
    if (!table || !idx || !out) return KQ4_ERR_NULL;
    if (n_rows <= 0 || cols <= 0 || cols % KQ4_BLOCK_ELEMS != 0 ||
        n_idx <= 0)
        return KQ4_ERR_SHAPE;
    for (int i = 0; i < n_idx; i++)
        if (idx[i] < 0 || idx[i] >= n_rows) return KQ4_ERR_INDEX;
    size_t row_bytes = (size_t)(cols / KQ4_BLOCK_ELEMS) * KQ4_IQ4_BLOCK_BYTES;
    for (int i = 0; i < n_idx; i++)
        kq4_iq4_dequant_row(table + (size_t)idx[i] * row_bytes,
                            out + (size_t)i * cols, cols / KQ4_BLOCK_ELEMS);
    return KQ4_OK;
}

/* ================= dispatch ================= */

int kq4_dispatch_matvec_f32(int type_id, const void *w, const float *x,
                            float *y, int rows, int cols) {
    if (!w || !x || !y) return KQ4_ERR_NULL;
    switch (type_id) {
    case KQ4_TYPE_Q8_0:
        return kq4_q8_matvec_f32((const uint8_t *)w, x, y, rows, cols);
    case KQ4_TYPE_BF16:
        return kq4_bf16_matvec((const uint16_t *)w, x, y, rows, cols, 0);
    case KQ4_TYPE_IQ4_NL:
        return KQ4_ERR_UNSUPPORTED; /* gather-only in this lane */
    default:
        return KQ4_ERR_TYPE;
    }
}
