/* kernels-qwen4 (s724) check probe: reads synthetic vectors from a
 * directory (written by check.py/oracle.py), runs every kernel,
 * writes outputs back, prints named rejection codes. */
#include "kq4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char dir[512];

static void *read_file(const char *name, size_t bytes) {
    char path[640];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(2); }
    void *buf = malloc(bytes ? bytes : 1);
    if (fread(buf, 1, bytes, f) != bytes) { fprintf(stderr, "short %s\n", path); exit(2); }
    fclose(f);
    return buf;
}

static void write_file(const char *name, const void *buf, size_t bytes) {
    char path[640];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(2); }
    fwrite(buf, 1, bytes, f);
    fclose(f);
}

#define ROWS 512
#define COLS 2048
#define TOKENS 32
#define NB (COLS / 32)

int main(int argc, char **argv) {
    if (argc != 2) { fprintf(stderr, "usage: probe <dir>\n"); return 2; }
    snprintf(dir, sizeof dir, "%s", argv[1]);
    printf("cpu_path %s\n", kq4_cpu_path());

    /* Q8_0 dequant: 8192 blocks */
    uint8_t *blocks = read_file("q8_blocks.bin", 8192 * 34);
    float *deq = malloc(8192 * 32 * sizeof(float));
    printf("q8_dequant %s\n", kq4_strerror(kq4_q8_dequant_row(blocks, deq, 8192)));
    write_file("q8_deq.bin", deq, 8192 * 32 * sizeof(float));

    /* Q8_0 matvec 512x2048 */
    uint8_t *w = read_file("q8_w.bin", (size_t)ROWS * NB * 34);
    float *x = read_file("x.bin", COLS * sizeof(float));
    float *y = malloc(ROWS * sizeof(float));
    printf("q8_matvec_f32 %s\n", kq4_strerror(kq4_q8_matvec_f32(w, x, y, ROWS, COLS)));
    write_file("q8_y_f32.bin", y, ROWS * sizeof(float));

    int8_t *q = malloc(COLS);
    float *da = malloc(NB * sizeof(float));
    kq4_q8_quantize_act(x, q, da, COLS);
    write_file("q8_q.bin", q, COLS);
    write_file("q8_da.bin", da, NB * sizeof(float));
    kq4_q8_matvec_q8(w, q, da, y, ROWS, COLS, 1);
    write_file("q8_y_q8_scalar.bin", y, ROWS * sizeof(float));
    kq4_q8_matvec_q8(w, q, da, y, ROWS, COLS, 0);
    write_file("q8_y_q8_avx2.bin", y, ROWS * sizeof(float));

    /* Q8_0 matmat T=32 + per-token matvec reference */
    float *xT = read_file("xT.bin", (size_t)TOKENS * COLS * sizeof(float));
    int8_t *qT = malloc((size_t)TOKENS * COLS);
    float *daT = malloc((size_t)TOKENS * NB * sizeof(float));
    for (int t = 0; t < TOKENS; t++)
        kq4_q8_quantize_act(xT + (size_t)t * COLS, qT + (size_t)t * COLS,
                            daT + (size_t)t * NB, COLS);
    write_file("q8_qT.bin", qT, (size_t)TOKENS * COLS);
    write_file("q8_daT.bin", daT, (size_t)TOKENS * NB * sizeof(float));
    float *yT = malloc((size_t)TOKENS * ROWS * sizeof(float));
    printf("q8_matmat_avx2 %s\n", kq4_strerror(
        kq4_q8_matmat_q8(w, qT, daT, yT, ROWS, COLS, TOKENS, 0)));
    write_file("q8_y_matmat_avx2.bin", yT, (size_t)TOKENS * ROWS * sizeof(float));
    kq4_q8_matmat_q8(w, qT, daT, yT, ROWS, COLS, TOKENS, 1);
    write_file("q8_y_matmat_scalar.bin", yT, (size_t)TOKENS * ROWS * sizeof(float));
    for (int t = 0; t < TOKENS; t++)
        kq4_q8_matvec_q8(w, qT + (size_t)t * COLS, daT + (size_t)t * NB,
                         yT + (size_t)t * ROWS, ROWS, COLS, 1);
    write_file("q8_y_matvec_ref.bin", yT, (size_t)TOKENS * ROWS * sizeof(float));
    /* odd token count tail (T=5) */
    kq4_q8_matmat_q8(w, qT, daT, yT, ROWS, COLS, 5, 0);
    write_file("q8_y_matmat_t5.bin", yT, (size_t)5 * ROWS * sizeof(float));

    /* corner: qs all -128, d=1; x all 127 -> q=127, d_a=1, S=-520192 */
    uint8_t corner[34];
    corner[0] = 0x00; corner[1] = 0x3c; /* f16 1.0 */
    memset(corner + 2, 0x80, 32);       /* -128 */
    float xc[32], yc[1];
    for (int i = 0; i < 32; i++) xc[i] = 127.0f;
    int8_t qc[32]; float dac[1];
    kq4_q8_quantize_act(xc, qc, dac, 32);
    kq4_q8_matvec_q8(corner, qc, dac, yc, 1, 32, 1);
    uint32_t ybits; memcpy(&ybits, yc, 4);
    printf("corner_scalar %08x\n", ybits);
    kq4_q8_matvec_q8(corner, qc, dac, yc, 1, 32, 0);
    memcpy(&ybits, yc, 4);
    printf("corner_avx2 %08x\n", ybits);

    /* BF16 dequant edge values + matvec 512x2048 */
    uint16_t *edge = read_file("bf16_edge.bin", 8 * 2);
    float edge_out[8];
    kq4_bf16_dequant_row(edge, edge_out, 8);
    write_file("bf16_edge_out.bin", edge_out, sizeof edge_out);
    uint16_t *bw = read_file("bf16_w.bin", (size_t)ROWS * COLS * 2);
    kq4_bf16_matvec(bw, x, y, ROWS, COLS, 1);
    write_file("bf16_y_scalar.bin", y, ROWS * sizeof(float));
    printf("bf16_matvec %s\n", kq4_strerror(kq4_bf16_matvec(bw, x, y, ROWS, COLS, 0)));
    write_file("bf16_y_avx2.bin", y, ROWS * sizeof(float));

    /* IQ4_NL dequant 8192 blocks + gather 256 rows of width 128
     * from a 1024-row table */
    uint8_t *iblocks = read_file("iq4_blocks.bin", 8192 * 18);
    printf("iq4_dequant %s\n", kq4_strerror(kq4_iq4_dequant_row(iblocks, deq, 8192)));
    write_file("iq4_deq.bin", deq, 8192 * 32 * sizeof(float));
    uint8_t *table = read_file("iq4_table.bin", 1024 * 4 * 18);
    int64_t *idx = read_file("iq4_idx.bin", 256 * 8);
    float *gather = malloc(256 * 128 * sizeof(float));
    printf("iq4_gather %s\n", kq4_strerror(
        kq4_iq4_gather_rows(table, 1024, 128, idx, 256, gather)));
    write_file("iq4_gather.bin", gather, 256 * 128 * sizeof(float));

    /* named rejections, no silent fallback */
    float dummy[4] = {0, 0, 0, 0};
    printf("reject_dispatch_iq4 %s\n", kq4_strerror(
        kq4_dispatch_matvec_f32(KQ4_TYPE_IQ4_NL, table, x, dummy, 4, 128)));
    printf("reject_dispatch_unknown %s\n", kq4_strerror(
        kq4_dispatch_matvec_f32(99, w, x, dummy, 4, 128)));
    printf("reject_q8_cols1000 %s\n", kq4_strerror(
        kq4_q8_matvec_f32(w, x, dummy, 4, 1000)));
    printf("reject_bf16_cols0 %s\n", kq4_strerror(
        kq4_bf16_matvec(bw, x, dummy, 4, 0, 0)));
    printf("reject_null %s\n", kq4_strerror(
        kq4_q8_matvec_f32(NULL, x, dummy, 4, 128)));
    printf("reject_matmat_tokens0 %s\n", kq4_strerror(
        kq4_q8_matmat_q8(w, q, da, dummy, 4, COLS, 0, 0)));
    /* gather OOB: sentinel must survive (validate-before-write) */
    float sentinel[128];
    for (int i = 0; i < 128; i++) sentinel[i] = 12345.0f;
    int64_t bad_idx[2] = {7, 1024}; /* second is out of range */
    int rc = kq4_iq4_gather_rows(table, 1024, 128, bad_idx, 2, sentinel);
    int untouched = 1;
    for (int i = 0; i < 128; i++) if (sentinel[i] != 12345.0f) untouched = 0;
    printf("reject_gather_oob %s untouched=%d\n", kq4_strerror(rc), untouched);
    int64_t neg_idx[1] = {-1};
    printf("reject_gather_neg %s\n", kq4_strerror(
        kq4_iq4_gather_rows(table, 1024, 128, neg_idx, 1, sentinel)));
    printf("reject_gather_cols100 %s\n", kq4_strerror(
        kq4_iq4_gather_rows(table, 1024, 100, idx, 1, sentinel)));
    printf("dispatch_q8 %s\n", kq4_strerror(
        kq4_dispatch_matvec_f32(KQ4_TYPE_Q8_0, w, x, y, ROWS, COLS)));
    write_file("q8_y_dispatch.bin", y, ROWS * sizeof(float));
    printf("dispatch_bf16 %s\n", kq4_strerror(
        kq4_dispatch_matvec_f32(KQ4_TYPE_BF16, bw, x, y, ROWS, COLS)));
    write_file("bf16_y_dispatch.bin", y, ROWS * sizeof(float));
    return 0;
}
