/* kernels-qwen4 (s724) bench: GMAC/s, median of repeats.
 * Run: bash build.sh && taskset -c 0 ./bench
 * Label [VM Xeon-8321HC t1]; other lanes contend, absolutes
 * indicative, exactness (check.py) is the gate. Buffers < 32 MB. */
#include "kq4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t lcg_state = 0x724;
static uint8_t rnd_byte(void) {
    lcg_state = lcg_state * 6364136223846793005ull + 1442695040888963407ull;
    return (uint8_t)(lcg_state >> 33);
}
static float rnd_x(void) { /* [-1,1) */
    return (float)(rnd_byte() - 128) / 128.0f;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* median seconds per call over `reps` rounds of `iters` calls */
#define REPS 7
static double bench_median(void (*fn)(void *), void *ctx, int iters) {
    double times[REPS];
    fn(ctx); /* warm */
    for (int r = 0; r < REPS; r++) {
        double t0 = now_s();
        for (int i = 0; i < iters; i++) fn(ctx);
        times[r] = (now_s() - t0) / iters;
    }
    qsort(times, REPS, sizeof(double), cmp_double);
    return times[REPS / 2];
}

struct ctx {
    const uint8_t *w8;
    const uint16_t *wb;
    const float *x;
    const int8_t *q;
    const float *da;
    float *y;
    int rows, cols, tokens;
    const uint8_t *table;
    const int64_t *idx;
    int n_idx;
    double sink;
};

static void run_q8_matvec_q8(void *p) {
    struct ctx *c = p;
    kq4_q8_matvec_q8(c->w8, c->q, c->da, c->y, c->rows, c->cols, 0);
    c->sink += c->y[0];
}
static void run_q8_matvec_f32(void *p) {
    struct ctx *c = p;
    kq4_q8_matvec_f32(c->w8, c->x, c->y, c->rows, c->cols);
    c->sink += c->y[0];
}
static void run_q8_matmat(void *p) {
    struct ctx *c = p;
    kq4_q8_matmat_q8(c->w8, c->q, c->da, c->y, c->rows, c->cols,
                     c->tokens, 0);
    c->sink += c->y[0];
}
static void run_bf16_matvec(void *p) {
    struct ctx *c = p;
    kq4_bf16_matvec(c->wb, c->x, c->y, c->rows, c->cols, 0);
    c->sink += c->y[0];
}
static void run_iq4_gather(void *p) {
    struct ctx *c = p;
    kq4_iq4_gather_rows(c->table, 65536, 128, c->idx, c->n_idx, c->y);
    c->sink += c->y[0];
}

static void loadavg(const char *when) {
    FILE *f = fopen("/proc/loadavg", "r");
    char buf[128] = "?";
    if (f) { if (!fgets(buf, sizeof buf, f)) buf[0] = '?'; fclose(f); }
    printf("loadavg %s: %s", when, buf);
}

int main(void) {
    printf("kernels-qwen4 bench [VM Xeon-8321HC t1] cpu_path=%s\n",
           kq4_cpu_path());
    loadavg("before");

    const int shapes[2][2] = {{2048, 2048}, {512, 2048}};
    for (int s = 0; s < 2; s++) {
        int rows = shapes[s][0], cols = shapes[s][1], nb = cols / 32;
        size_t w8_bytes = (size_t)rows * nb * 34;
        uint8_t *w8 = malloc(w8_bytes);
        for (size_t i = 0; i < w8_bytes; i++) w8[i] = rnd_byte();
        for (int b = 0; b < rows * nb; b++) { /* sane d ~0.001 */
            w8[(size_t)b * 34] = 0x00; w8[(size_t)b * 34 + 1] = 0x14;
        }
        uint16_t *wb = malloc((size_t)rows * cols * 2);
        for (int i = 0; i < rows * cols; i++)
            wb[i] = (uint16_t)(0x3c00 + (rnd_byte() & 0x3f)); /* ~0.01-0.02 */
        float *x = malloc(cols * sizeof(float));
        for (int i = 0; i < cols; i++) x[i] = rnd_x();
        const int T = 32;
        float *xT = malloc((size_t)T * cols * sizeof(float));
        for (int i = 0; i < T * cols; i++) xT[i] = rnd_x();
        int8_t *qT = malloc((size_t)T * cols);
        float *daT = malloc((size_t)T * nb * sizeof(float));
        for (int t = 0; t < T; t++)
            kq4_q8_quantize_act(xT + (size_t)t * cols, qT + (size_t)t * cols,
                                daT + (size_t)t * nb, cols);
        float *y = malloc((size_t)T * rows * sizeof(float));
        double macs = (double)rows * cols;
        struct ctx c = {0};
        c.w8 = w8; c.wb = wb; c.x = x; c.q = qT; c.da = daT; c.y = y;
        c.rows = rows; c.cols = cols; c.tokens = T;

        int iters = rows >= 2048 ? 30 : 120;
        double t;
        t = bench_median(run_q8_matvec_f32, &c, iters);
        printf("q8_matvec_f32  %dx%d  %.3f GMAC/s [VM Xeon-8321HC t1]\n",
               rows, cols, macs / t / 1e9);
        t = bench_median(run_q8_matvec_q8, &c, iters);
        printf("q8_matvec_q8   %dx%d  %.3f GMAC/s [VM Xeon-8321HC t1]\n",
               rows, cols, macs / t / 1e9);
        t = bench_median(run_bf16_matvec, &c, iters);
        printf("bf16_matvec    %dx%d  %.3f GMAC/s [VM Xeon-8321HC t1]\n",
               rows, cols, macs / t / 1e9);
        t = bench_median(run_q8_matmat, &c, iters / 4 + 1);
        printf("q8_matmat_q8   %dx%d T=%d  %.3f GMAC/s [VM Xeon-8321HC t1]\n",
               rows, cols, T, macs * T / t / 1e9);
        printf("sink %.6f\n", c.sink);
        free(w8); free(wb); free(x); free(xT); free(qT); free(daT); free(y);
    }

    /* IQ4_NL gather: 4096 random width-128 rows, 65536-row table */
    size_t table_bytes = (size_t)65536 * 4 * 18;
    uint8_t *table = malloc(table_bytes);
    for (size_t i = 0; i < table_bytes; i++) table[i] = rnd_byte();
    for (int b = 0; b < 65536 * 4; b++) {
        table[(size_t)b * 18] = 0x00; table[(size_t)b * 18 + 1] = 0x14;
    }
    int64_t *idx = malloc(4096 * sizeof(int64_t));
    for (int i = 0; i < 4096; i++)
        idx[i] = ((int64_t)rnd_byte() << 8 | rnd_byte()) & 65535;
    float *out = malloc(4096 * 128 * sizeof(float));
    struct ctx c = {0};
    c.table = table; c.idx = idx; c.n_idx = 4096; c.y = out;
    double t = bench_median(run_iq4_gather, &c, 30);
    printf("iq4_gather 4096x128 from 65536 rows  %.3f Gelem/s "
           "(%.2f GB/s packed) [VM Xeon-8321HC t1]\n",
           4096.0 * 128 / t / 1e9, 4096.0 * 72 / t / 1e9);
    printf("sink %.6f\n", c.sink);
    loadavg("after");
    return 0;
}
