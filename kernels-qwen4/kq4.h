/* kernels-qwen4 (s724): Q8_0 / BF16 / IQ4_NL kernels for qwen4exp.
 * Formats from ~/workspace/llama.cpp ggml headers (ggml.h type ids,
 * ggml-common.h block structs, ggml-quants.c dequant + codebook).
 * Raw AoS packed rows in, f32 out. Named errors, no silent fallback.
 * Build exactness paths with -ffp-contract=off.
 *
 * Reused from s438 archive/kernels-q8 (f16 decoder, Q8_0 dequant /
 * matvec / act-quant / AVX2 sign-trick integer matvec) and the s440
 * archive/perf-q8_0-matmat verdict (AVX2 widen + token-block B=4
 * matmat form, adapted here from SoA to raw AoS blocks). */
#ifndef KQ4_H
#define KQ4_H

#include <stdint.h>

#define KQ4_TYPE_Q8_0   8  /* GGML_TYPE_Q8_0 */
#define KQ4_TYPE_IQ4_NL 20 /* GGML_TYPE_IQ4_NL */
#define KQ4_TYPE_BF16   30 /* GGML_TYPE_BF16 */

#define KQ4_Q8_BLOCK_BYTES  34 /* f16 d + int8 qs[32] */
#define KQ4_IQ4_BLOCK_BYTES 18 /* f16 d + uint8 qs[16] nibbles */
#define KQ4_BLOCK_ELEMS     32 /* QK8_0 == QK4_NL == 32 */

enum kq4_err {
    KQ4_OK = 0,
    KQ4_ERR_NULL = -1,        /* null pointer argument */
    KQ4_ERR_TYPE = -2,        /* unknown ggml type id */
    KQ4_ERR_UNSUPPORTED = -3, /* known type, no such op (IQ4_NL matvec) */
    KQ4_ERR_SHAPE = -4,       /* bad dims / cols not multiple of 32 */
    KQ4_ERR_INDEX = -5,       /* gather row index out of range */
};
const char *kq4_strerror(int rc);

/* ---- Q8_0 ---- */
/* Dequantize n_blocks blocks -> y[n_blocks*32]. Exact: one f32 mul. */
int kq4_q8_dequant_row(const uint8_t *blocks, float *y, int n_blocks);
/* Scalar f32 matvec y[rows] = W[rows x cols] * x[cols]. */
int kq4_q8_matvec_f32(const uint8_t *w, const float *x, float *y,
                      int rows, int cols);
/* Quantize activations per 32-block: q in [-127,127], d_a[nb] scales. */
int kq4_q8_quantize_act(const float *x, int8_t *q, float *d_a, int cols);
/* Integer q8 matvec: exact int32 block dot S, epilogue
 * acc += (d_w * d_a[b]) * (float)S in block order. force_scalar
 * pins the scalar kernel; AVX2 sign-trick path is bitwise equal. */
int kq4_q8_matvec_q8(const uint8_t *w, const int8_t *q, const float *d_a,
                     float *y, int rows, int cols, int force_scalar);
/* Prefill matmat: y[T*rows] from pre-quantized acts q[T*cols],
 * d_a[T*(cols/32)]. AVX2 widen_b4 (s440 form on AoS blocks);
 * per-(token,row) epilogue order matches matvec_q8, so outputs
 * are bitwise equal to per-token matvec. force_scalar = that
 * per-token reference. */
int kq4_q8_matmat_q8(const uint8_t *w, const int8_t *q, const float *d_a,
                     float *y, int rows, int cols, int tokens,
                     int force_scalar);

/* ---- BF16 ---- */
/* Dequantize n bf16 -> f32 (exact bit shift u16 << 16). */
int kq4_bf16_dequant_row(const uint16_t *w, float *y, int n);
/* Matvec y[rows] = W[rows x cols] * x[cols], W bf16 row-major.
 * AVX2 path (8-lane) and scalar path differ in summation order;
 * both are tolerance-gated vs the f64 oracle, not bitwise. */
int kq4_bf16_matvec(const uint16_t *w, const float *x, float *y,
                    int rows, int cols, int force_scalar);

/* ---- IQ4_NL ---- */
/* Dequantize n_blocks blocks -> y[n_blocks*32]. Exact: d*kvalue. */
int kq4_iq4_dequant_row(const uint8_t *blocks, float *y, int n_blocks);
/* Gather n_idx rows of width cols (multiple of 32) from a packed
 * table of n_rows rows -> out[n_idx*cols]. All indices validated
 * before any write: KQ4_ERR_INDEX writes nothing. This is the PLE
 * path: dequantizes only indexed rows, never the whole table. */
int kq4_iq4_gather_rows(const uint8_t *table, int64_t n_rows, int cols,
                        const int64_t *idx, int n_idx, float *out);

/* ---- dispatch ---- */
/* f32 matvec by ggml type id: Q8_0 (8) and BF16 (30) supported;
 * IQ4_NL (20) -> KQ4_ERR_UNSUPPORTED (gather-only here);
 * anything else -> KQ4_ERR_TYPE. w is packed per type. */
int kq4_dispatch_matvec_f32(int type_id, const void *w, const float *x,
                            float *y, int rows, int cols);

/* "avx2" or "scalar": path runtime dispatch would pick. */
const char *kq4_cpu_path(void);

#endif
