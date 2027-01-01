/* s317 foreign VNNI decode prototype ABI. UNPROVED foreign C:
 * correctness rests on exactness gates, not proof (s305 option B).
 * No engine call exists; integration + trust decision are Jon's. */
#ifndef VNNI_DECODE_H
#define VNNI_DECODE_H
#include <stddef.h>
#include <stdint.h>

typedef struct VnniMat VnniMat;

/* s752: 1 if a VNNI tier is usable (AVX512-VNNI zmm preferred,
 * else AVX-VNNI ymm; RATTLE_VNNI_TIER=ymm|zmm forces, =regime decode-ymm), else 0. */
int vnni_decode_supported(void);

/* Repack decoded source into lane=row VNNI layout.
 * type 4 (Q4_K: u 0..15, sc/mn 0..63) or 6 (Q6_K: u=c+32 0..63,
 * sc int8 bits, mn/dmin ignored, may be NULL).
 * u[rows][cols], sc[rows][blocks][16], mn[rows][blocks][8],
 * d/dmin[rows][blocks], blocks=cols/256.
 * Requires (runtime-checked): rows%16==0, cols%256==0, ranges as
 * above, d/dmin finite. Returns NULL on any violation / no support. */
VnniMat *vnni_mat_create(int type, int rows, int cols,
                         const uint8_t *u, const uint8_t *sc,
                         const uint8_t *mn, const float *d,
                         const float *dmin);

/* s859: decode blocks=cols/256 unbounded (split-cols /
 * q8k sequential); prefill TU still caps blocks<=64 with
 * engine portable fallback. One decode token: qs[cols] int8 activations (Q8K per 256-block),
 * ad[blocks] activation scales (finite, checked), out[rows].
 * Returns 0 ok, -1 bad argument. Bitwise = engine-v17 epilogue. */
int vnni_matvec(VnniMat *m, const int8_t *qs, const float *ad,
                float *out);

/* s674 decode glue: Q8K-direct matvec. acts[blocks] is the
 * engine's #[repr(C)] Q8K array (d@0, qs[256]@4, bsums[16]@260,
 * stride 292): no per-call alloc/copy, no ab broadcast prep
 * (register broadcast per dpbusd), bsums taken from Q8K.
 * Same integers/operands/epilogue as vnni_matvec, bitwise.
 * Returns 0 ok, -1 bad argument. UNPROVED foreign C. */
typedef struct VnniQ8k {
  float d;
  int8_t qs[256];
  int16_t bsums[16];
} VnniQ8k;
/* s848: RATTLE_R4=1 at create additionally builds the R4x16
 * interleaved decode layout (zmm tier, rows%64==0; else shipped
 * path) and q8k matvec/argmax use it, bitwise. Default off.
 * s870: RATTLE_R4=lazy builds it at first q8k decode instead
 * and frees the shipped copy (1x steady state; embed from
 * R4; prefill/non-q8k rebuild shipped from R4, reversible). */
int vnni_matvec_q8k(VnniMat *m, const VnniQ8k *acts, float *out);

/* s674 fused greedy argmax over the head matvec: tracks
 * max(logits[i] + bias[i]) in-register, strict > first-max
 * tie-break, -1e6 init (exactly argmax_masked_simd semantics;
 * rows%16==0 already required at create). Returns best id,
 * or -1 bad argument. No logits store. UNPROVED foreign C. */
int vnni_argmax_q8k(VnniMat *m, const VnniQ8k *acts,
                    const float *bias);

/* s416 RSS: dequantize embedding row tok into out[cols],
 * portable embed expression/order exactly (Q6 d*sc*(u-32);
 * Q4 d*sc*u - dmin*mn). Returns 0 ok, -1 bad argument. */
int vnni_embed_row(const VnniMat *m, int tok, float *out);

size_t vnni_mat_bytes(const VnniMat *m);
void vnni_mat_free(VnniMat *m);
#endif
