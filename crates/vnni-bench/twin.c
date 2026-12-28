// s285 C twins for proved vnni_dot: c1 = single zmm accumulator
// (instruction twin of the proved asm), c4 = 4 accumulators
// (ceiling). Same data/shapes/checksum as src/main.rt.
// Build: cc -O3 -mavx512f -mavx512bw -mavx512vnni -mavx512vbmi
//        -mavx512vbmi2 -mavx512vpopcntdq twin.c -o twin
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int32_t dot_c1(const int8_t *w, const uint8_t *v, size_t n) {
    __m512i acc = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512i vv = _mm512_loadu_si512(v + i);
        __m512i ww = _mm512_loadu_si512(w + i);
        acc = _mm512_dpbusd_epi32(acc, vv, ww);
    }
    int32_t total = _mm512_reduce_add_epi32(acc);
    for (; i < n; i++) total += (int32_t)w[i] * v[i];
    return total;
}

static int32_t dot_c4(const int8_t *w, const uint8_t *v, size_t n) {
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512(), a3 = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 256 <= n; i += 256) {
        a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(v + i),
                                 _mm512_loadu_si512(w + i));
        a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(v + i + 64),
                                 _mm512_loadu_si512(w + i + 64));
        a2 = _mm512_dpbusd_epi32(a2, _mm512_loadu_si512(v + i + 128),
                                 _mm512_loadu_si512(w + i + 128));
        a3 = _mm512_dpbusd_epi32(a3, _mm512_loadu_si512(v + i + 192),
                                 _mm512_loadu_si512(w + i + 192));
    }
    __m512i acc = _mm512_add_epi32(_mm512_add_epi32(a0, a1),
                                   _mm512_add_epi32(a2, a3));
    for (; i + 64 <= n; i += 64)
        acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(v + i),
                                  _mm512_loadu_si512(w + i));
    int32_t total = _mm512_reduce_add_epi32(acc);
    for (; i < n; i++) total += (int32_t)w[i] * v[i];
    return total;
}

typedef int32_t (*dot_fn)(const int8_t *, const uint8_t *, size_t);

static int64_t round_(dot_fn f, const int8_t *w, const uint8_t *v,
                      size_t buf, size_t row, size_t reps) {
    int64_t acc = 0;
    for (size_t r = 0; r < reps; r++)
        for (size_t off = 0; off < buf; off += row) {
            size_t len = buf - off < row ? buf - off : row;
            acc += f(w + off, v + off, len);
        }
    return acc;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static void bench(const char *variant, dot_fn f, const char *shape,
                  size_t buf, size_t row, size_t reps) {
    int8_t *w = malloc(buf);
    uint8_t *v = malloc(buf);
    for (size_t i = 0; i < buf; i++) {
        w[i] = (int8_t)((int)((i * 37 + 11) % 255) - 127);
        v[i] = (uint8_t)((i * 17 + 5) % 16);
    }
    uint64_t best = UINT64_MAX;
    int64_t checksum = 0;
    for (int r = 0; r < 6; r++) {
        uint64_t t0 = now_ns();
        checksum = round_(f, w, v, buf, row, reps);
        uint64_t took = now_ns() - t0;
        if (r > 0 && took < best) best = took;
    }
    printf("vnni %s shape=%s elements=%zu best_ns=%llu checksum=%lld\n",
           variant, shape, buf * reps, (unsigned long long)best,
           (long long)checksum);
    free(w);
    free(v);
}

int main(void) {
    struct { const char *shape; size_t buf, row, reps; } shapes[] = {
        {"row256", 256, 256, 200000},   {"row1024", 1024, 1024, 50000},
        {"row3072", 3072, 3072, 20000}, {"cache", 65536, 65536, 2000},
        {"stream", 16777216, 65536, 8},
    };
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        bench("c1", dot_c1, shapes[s].shape, shapes[s].buf, shapes[s].row,
              shapes[s].reps);
        bench("c4", dot_c4, shapes[s].shape, shapes[s].buf, shapes[s].row,
              shapes[s].reps);
    }
    return 0;
}
