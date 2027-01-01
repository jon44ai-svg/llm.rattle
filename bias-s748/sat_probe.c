/* s748 H0: vpdpbusd pairwise int16 saturation probe.
 * lane0 pairs: (159,159)x(127,127) literal w+128 worst case;
 * (127,127)x(127,127) candidate B=96 worst case;
 * (159,159)x(-127,-127) negative side. Rest zero. */
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
__attribute__((target("avx512f,avx512bw,avx512vnni")))
int main(void) {
  uint8_t u[64] = {0};
  int8_t a[64] = {0};
  u[0] = u[1] = 159; a[0] = a[1] = 127;   /* pair 40386 if exact */
  u[4] = u[5] = 127; a[4] = a[5] = 127;   /* pair 32258 exact */
  u[8] = u[9] = 159; a[8] = a[9] = -127;  /* pair -40386 if exact */
  __m512i acc = _mm512_dpbusd_epi32(
      _mm512_setzero_si512(), _mm512_loadu_si512(u),
      _mm512_loadu_si512(a));
  int32_t out[16];
  _mm512_storeu_si512(out, acc);
  printf("w128_pos=%d (exact 40386) b96_pos=%d (exact 32258) "
         "w128_neg=%d (exact -40386)\n", out[0], out[1], out[2]);
  return !(out[0] == 40386 && out[1] == 32258 && out[2] == -40386);
}
