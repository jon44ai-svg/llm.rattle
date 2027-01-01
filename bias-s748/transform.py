#!/usr/bin/env python3
"""s748: derive patched vnni_decode.c/vnni_prefill.c from shipped
engine-v20-residue. Q6 only: store u+96 (=w+128, w=u-32), seed
acc=-128*bsum_j, delete post-chain sub. Exact: plain vpdpbusd
is exact dword (sat_probe.c H0; saturation is vpdpbusds). Anchor-asserted."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ENG = os.path.join(HERE, "..", "engine-v20-residue")

def rep(s, old, new, tag, count=1):
    assert s.count(old) == count, f"{tag}: count={s.count(old)}"
    return s.replace(old, new)

# ---- vnni_decode.c ----
s = open(os.path.join(ENG, "vnni_decode.c")).read()
# repack: Q6 bytes +64
s = rep(s, """          memcpy(m->w + (gbb * 64 + gc) * 64 + lane * 4,
                 u + (size_t)row * cols + b * 256 + gc * 4, 4);""",
"""          const uint8_t *src =
              u + (size_t)row * cols + b * 256 + gc * 4;
          uint8_t *dst = m->w + (gbb * 64 + gc) * 64 + lane * 4;
          /* s748: Q6 store u+96 (w+128); Q4 unchanged. */
          for (int k = 0; k < 4; k++)
            dst[k] = src[k] + (type == 6 ? 96 : 0);""", "dec_repack")
# matvec512 (legacy): seed + drop sub
s = rep(s, """      for (int j = 0; j < J; j++) {
        __m512i acc = _mm512_setzero_si512();
        for (int chunk = 0; chunk < C; chunk++) {
          int gc = j * C + chunk;
          acc = _mm512_dpbusd_epi32(
              acc, _mm512_loadu_si512(m->w + (gb * 64 + gc) * 64),
              _mm512_loadu_si512(m->ab + ((size_t)b * 64 + gc) * 64));
        }""",
"""      for (int j = 0; j < J; j++) {
        /* s748: seed Q6 correction -128*bsum (stored w+128). */
        __m512i acc = m->type == 6
            ? _mm512_set1_epi32(-128 * bsum6[b][j])
            : _mm512_setzero_si512();
        for (int chunk = 0; chunk < C; chunk++) {
          int gc = j * C + chunk;
          acc = _mm512_dpbusd_epi32(
              acc, _mm512_loadu_si512(m->w + (gb * 64 + gc) * 64),
              _mm512_loadu_si512(m->ab + ((size_t)b * 64 + gc) * 64));
        }""", "dec_legacy_seed")
s = rep(s, """          S = _mm512_add_epi32(S, _mm512_mullo_epi32(scale,
              _mm512_sub_epi32(acc,
                  _mm512_set1_epi32(32 * bsum6[b][j]))));""",
"""          S = _mm512_add_epi32(S, _mm512_mullo_epi32(scale, acc));""",
        "dec_legacy_sub")
# matvec512_q8k: seed + drop sub
s = rep(s, """      for (int j = 0; j < J; j++) {
        __m512i acc = _mm512_setzero_si512();
        for (int chunk = 0; chunk < C; chunk++) {
          int gc = j * C + chunk;
          int32_t ab4;""",
"""      for (int j = 0; j < J; j++) {
        /* s748: seed Q6 correction -128*bsum (stored w+128). */
        __m512i acc = m->type == 6
            ? _mm512_set1_epi32(-128 * (int)acts[b].bsums[j])
            : _mm512_setzero_si512();
        for (int chunk = 0; chunk < C; chunk++) {
          int gc = j * C + chunk;
          int32_t ab4;""", "dec_q8k_seed")
s = rep(s, """          S = _mm512_add_epi32(S, _mm512_mullo_epi32(scale,
              _mm512_sub_epi32(acc,
                  _mm512_set1_epi32(32 * (int)acts[b].bsums[j]))));""",
"""          S = _mm512_add_epi32(S, _mm512_mullo_epi32(scale, acc));""",
        "dec_q8k_sub")
# embed row Q6: stored-128 == u-32
s = rep(s, "out[b * 256 + pos] = d * (float)sc * (float)((int)u - 32);",
        "out[b * 256 + pos] = d * (float)sc * (float)((int)u - 128); /* s748 */",
        "dec_embed")
open(os.path.join(HERE, "vnni_decode.c"), "w").write(s)

# ---- vnni_prefill.c ----
s = open(os.path.join(ENG, "vnni_prefill.c")).read()
s = rep(s, """        for (int lane = 0; lane < 16; lane++)
          memcpy(m->w + (gbb * 64 + gc) * 64 + lane * 4,
                 u + (size_t)(g16 * 16 + lane) * cols + b * 256 +
                     gc * 4,
                 4);""",
"""        for (int lane = 0; lane < 16; lane++) {
          const uint8_t *src =
              u + (size_t)(g16 * 16 + lane) * cols + b * 256 + gc * 4;
          uint8_t *dst = m->w + (gbb * 64 + gc) * 64 + lane * 4;
          /* s748: Q6 store u+96 (w+128); Q4 unchanged. */
          for (int k = 0; k < 4; k++)
            dst[k] = src[k] + (type == 6 ? 96 : 0);
        }""", "pf_repack")
s = rep(s, """          __m512i acc[B];                                              \\
          for (int b = 0; b < B; b++) acc[b] = _mm512_setzero_si512(); \\""",
"""          __m512i acc[B];                                              \\
          for (int b = 0; b < B; b++)                                  \\
            acc[b] = m->type == 6                                      \\
                ? _mm512_set1_epi32(-128 * BS(b, blk, j))               \\
                : _mm512_setzero_si512();                              \\""",
        "pf_seed")
s = rep(s, """              S[b] = _mm512_add_epi32(                                 \\
                  S[b],                                                \\
                  _mm512_mullo_epi32(                                  \\
                      scale,                                           \\
                      _mm512_sub_epi32(                                \\
                          acc[b],                                      \\
                          _mm512_set1_epi32(32 * BS(b, blk, j)))));  \\""",
"""              S[b] = _mm512_add_epi32(                                 \\
                  S[b], _mm512_mullo_epi32(scale, acc[b]));            \\""",
        "pf_sub")
open(os.path.join(HERE, "vnni_prefill.c"), "w").write(s)
print("transform ok")
