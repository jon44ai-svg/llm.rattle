/* s870: bitwise hash across RATTLE_R4 off/1/lazy for a
 * sequence crossing every layout state: embed(shipped) ->
 * q8k (lazy converts+frees shipped) -> argmax -> embed(R4
 * in lazy) -> matvec non-q8k (rebuild shipped) -> prefill
 * T16 -> q8k again (re-lazy) -> embed. Same hash all modes;
 * bytes lazy==off<eager. Q4 128x512 + Q6 192x256. */
#include "../engine-v20-residue/vnni_decode.h"
#include "../engine-v20-residue/vnni_prefill.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint64_t h = 1469598103934665603ull;
static void mix(const void *p, size_t n) {
  const uint8_t *b = p;
  for (size_t i = 0; i < n; i++) { h ^= b[i]; h *= 1099511628211ull; }
}
static uint32_t rng = 870848;
static uint32_t rnd(void) { rng = rng * 1664525u + 1013904223u; return rng >> 8; }
static void run(int type, int rows, int cols) {
  int blocks = cols / 256;
  uint8_t *u = malloc((size_t)rows * cols);
  uint8_t *sc = malloc((size_t)rows * blocks * 16);
  uint8_t *mn = malloc((size_t)rows * blocks * 8);
  float *d = malloc((size_t)rows * blocks * 4);
  float *dmin = malloc((size_t)rows * blocks * 4);
  for (size_t i = 0; i < (size_t)rows * cols; i++)
    u[i] = rnd() % (type == 4 ? 16 : 64);
  for (size_t i = 0; i < (size_t)rows * blocks * 16; i++)
    sc[i] = type == 4 ? rnd() % 64 : (uint8_t)(rnd() % 31 - 15);
  for (size_t i = 0; i < (size_t)rows * blocks * 8; i++) mn[i] = rnd() % 64;
  for (size_t i = 0; i < (size_t)rows * blocks; i++) {
    d[i] = 0.001f * (1 + rnd() % 97);
    dmin[i] = 0.0007f * (1 + rnd() % 89);
  }
  VnniMat *m = vnni_mat_create(type, rows, cols, u, sc,
      type == 4 ? mn : NULL, d, type == 4 ? dmin : NULL);
  if (!m) { puts("create NULL"); exit(1); }
  printf("type%d bytes=%zu ", type, vnni_mat_bytes(m));
  float *out = malloc((size_t)rows * 16 * 4);
  float *emb = malloc((size_t)cols * 4);
  VnniQ8k *acts = malloc(sizeof(VnniQ8k) * blocks);
  int8_t *qs = malloc(cols); float *ad = malloc(blocks * 4);
  for (int b = 0; b < blocks; b++) {
    acts[b].d = 0.01f * (1 + b); ad[b] = acts[b].d;
    for (int k = 0; k < 256; k++) {
      acts[b].qs[k] = (int8_t)(rnd() % 255 - 127);
      qs[b * 256 + k] = acts[b].qs[k];
    }
    for (int j = 0; j < 16; j++) {
      int s = 0;
      for (int k = 0; k < 16; k++) s += acts[b].qs[j * 16 + k];
      acts[b].bsums[j] = (int16_t)s;
    }
  }
  float *bias = calloc(rows, 4);
  int8_t *pqs = malloc((size_t)16 * cols);
  float *pad = malloc((size_t)16 * blocks * 4);
  for (int t = 0; t < 16; t++) {
    memcpy(pqs + (size_t)t * cols, qs, cols);
    for (int b = 0; b < blocks; b++) pad[t * blocks + b] = ad[b];
  }
#define CHK(x) do { if ((x)) { puts("FAIL " #x); exit(1); } } while (0)
  CHK(vnni_embed_row(m, rows - 1, emb)); mix(emb, cols * 4);
  CHK(vnni_matvec_q8k(m, acts, out)); mix(out, rows * 4);
  int best = vnni_argmax_q8k(m, acts, bias); mix(&best, 4);
  CHK(vnni_embed_row(m, 65, emb)); mix(emb, cols * 4);
  CHK(vnni_matvec(m, qs, ad, out)); mix(out, rows * 4);
  CHK(vnni_prefill_matmat((VnniPfMat *)m, pqs, pad, 16, out));
  mix(out, (size_t)rows * 16 * 4);
  CHK(vnni_matvec_q8k(m, acts, out)); mix(out, rows * 4);
  CHK(vnni_embed_row(m, 0, emb)); mix(emb, cols * 4);
  printf("hash=%016llx\n", (unsigned long long)h);
  vnni_mat_free(m);
}
int main(void) {
  if (!vnni_decode_supported()) { puts("unsupported"); return 2; }
  run(4, 128, 512);
  run(6, 192, 256);
  return 0;
}
