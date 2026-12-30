/* s416 foreign VNNI prefill matmat ABI. UNPROVED foreign C
 * (Jo approved 2026-12-28): correctness rests on exactness
 * gates, not proof. Layout = perf-vnni-decode repack, shared
 * with decode; epilogue order pinned to vnni_decode.c so each
 * column is bitwise the decode matvec result. */
#ifndef VNNI_PREFILL_H
#define VNNI_PREFILL_H
#include <stddef.h>
#include <stdint.h>

typedef struct VnniPfMat VnniPfMat;
/* Engine wiring: handle/layout shared with vnni_decode.h
 * VnniMat (one repack copy); matmat takes that handle. */

/* 1 if CPU+OS support AVX512F/BW/VL/VNNI (EVEX zmm), else 0. */
int vnni_prefill_supported(void);

/* Smallest T worth routing here (s396 rule); below it the
 * caller stays portable/per-token. Matmat itself is exact
 * for any T >= 1. */
int vnni_prefill_min_t(void);

/* s731: 1 if B-tile cap (B8 Q4 / B4 Q6) resolved on for
 * this host (Zen4/Zen5, or RATTLE_BTILE=on), else 0
 * (shipped lane16). Cached; numerics identical either way. */
int vnni_prefill_btile_on(void);

/* Repack decoded source into lane=row VNNI layout.
 * type 4 (Q4_K: u 0..15, sc/mn 0..63) or 6 (Q6_K: u=c+32
 * 0..63, sc int8 bits, mn/dmin ignored, may be NULL).
 * u[rows][cols], sc[rows][blocks][16], mn[rows][blocks][8],
 * d/dmin[rows][blocks], blocks=cols/256.
 * Runtime-checked: rows%16==0, cols%256==0, ranges, finite
 * d/dmin. NULL on any violation / no support -> portable. */
VnniPfMat *vnni_prefill_create(int type, int rows, int cols,
                               const uint8_t *u, const uint8_t *sc,
                               const uint8_t *mn, const float *d,
                               const float *dmin);

/* T tokens: qs[T][cols] int8 (Q8K per 256-block),
 * ad[T][blocks] finite scales, out[rows][T].
 * Tails: greedy B16/8/4/2/1, remainder T%16 in {3,5,6,7}
 * padded to next rung (s395). Returns 0 ok, -1 bad arg. */
int vnni_prefill_matmat(VnniPfMat *m, const int8_t *qs,
                        const float *ad, int T, float *out);

/* s675 bsums ABI: bsums[T][blocks][16] int16, each the exact
 * sum of its 16 qs (Q8K bsums); NULL => recompute as above.
 * Same result bitwise either way. UNPROVED foreign C. */
int vnni_prefill_matmat_bs(VnniPfMat *m, const int8_t *qs,
                           const float *ad,
                           const int16_t *bsums, int T,
                           float *out);

size_t vnni_prefill_bytes(const VnniPfMat *m);
void vnni_prefill_free(VnniPfMat *m);
#endif
