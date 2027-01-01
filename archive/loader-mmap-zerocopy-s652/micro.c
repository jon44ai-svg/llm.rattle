// s652 mmap zero-copy GGUF view loader candidate.
// One arm per process (clean RSS/HWM/faults). Parses GGUF header
// + tensor table; zero-copy arms point into a PROT_READ mapping
// (no data-section copy), arena arms pread the data section into
// anonymous memory (shipped orig-drop shape, +/- zero-fill).
// usage: micro <arm> <model.gguf>
// arms: zerocopy_lazy zerocopy_touch zerocopy_populate
//       arena_pread arena_zero
#define _GNU_SOURCE
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec / 1e9;
}
static uint64_t stream_sum(const unsigned char *p, size_t n) {
  const uint64_t *w = (const uint64_t *)p; size_t m = n / 8;
  uint64_t a = 0, b = 0, c = 0, d = 0;
  for (size_t i = 0; i + 4 <= m; i += 4) {
    a += w[i]; b += w[i+1]; c += w[i+2]; d += w[i+3];
  }
  return a + b * 3 + c * 5 + d * 7;
}
static long status_kb(const char *key) {
  FILE *f = fopen("/proc/self/status", "r"); char line[256]; long v = -1;
  size_t k = strlen(key);
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, key, k)) { v = strtol(line + k, NULL, 10); break; }
  fclose(f); return v;
}
static void smaps(long *pss, long *priv, long *shared) {
  *pss = *priv = *shared = -1;
  FILE *f = fopen("/proc/self/smaps_rollup", "r"); char line[256];
  while (fgets(line, sizeof line, f)) {
    if (!strncmp(line, "Pss:", 4)) *pss = strtol(line + 4, NULL, 10);
    else if (!strncmp(line, "Private_Clean:", 14)) *priv = strtol(line + 14, NULL, 10);
    else if (!strncmp(line, "Private_Dirty:", 14)) *priv += strtol(line + 14, NULL, 10);
    else if (!strncmp(line, "Shared_Clean:", 13)) *shared = strtol(line + 13, NULL, 10);
    else if (!strncmp(line, "Shared_Dirty:", 13)) *shared += strtol(line + 13, NULL, 10);
  }
  fclose(f);
}

// --- GGUF parse over a byte view (header only; no copies) ---
typedef struct { const unsigned char *p, *end; } Cur;
static uint32_t rd32(Cur *c) { uint32_t v; memcpy(&v, c->p, 4); c->p += 4; return v; }
static uint64_t rd64(Cur *c) { uint64_t v; memcpy(&v, c->p, 8); c->p += 8; return v; }
static const unsigned char *rdstr(Cur *c, uint64_t *len) {
  *len = rd64(c); const unsigned char *s = c->p; c->p += *len; return s;
}
static const int scalar_sz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
static void skip_value(Cur *c, uint32_t type, uint64_t *alignment,
                       const unsigned char *key, uint64_t klen) {
  if (type == 8) { uint64_t l; rdstr(c, &l); return; }
  if (type == 9) {
    uint32_t et = rd32(c); uint64_t n = rd64(c);
    for (uint64_t i = 0; i < n; i++) skip_value(c, et, NULL, NULL, 0);
    return;
  }
  if (alignment && key && klen == 17 &&
      !memcmp(key, "general.alignment", 17) && type == 4)
    *alignment = rd32(c);
  else c->p += scalar_sz[type];
}
typedef struct {
  uint64_t tensors, kv, alignment, data_start;
  uint64_t type_count[64];
  uint64_t table_hash;   // FNV over name/type/offset/dims
  uint64_t first_off, last_end; // data-relative
} Gguf;
static int parse_gguf(const unsigned char *base, size_t len, Gguf *g) {
  memset(g, 0, sizeof *g); g->alignment = 32;
  Cur c = {base, base + len};
  if (len < 24 || memcmp(c.p, "GGUF", 4)) return -1;
  c.p += 4; uint32_t version = rd32(&c);
  if (version < 2 || version > 3) return -2;
  g->tensors = rd64(&c); g->kv = rd64(&c);
  for (uint64_t i = 0; i < g->kv; i++) {
    uint64_t klen; const unsigned char *key = rdstr(&c, &klen);
    uint32_t type = rd32(&c);
    skip_value(&c, type, &g->alignment, key, klen);
    if (c.p > c.end) return -3;
  }
  uint64_t h = 1469598103934665603ULL;
  uint64_t offs[4096]; uint32_t types[4096];
  if (g->tensors > 4096) return -4;
  for (uint64_t i = 0; i < g->tensors; i++) {
    uint64_t nlen; const unsigned char *name = rdstr(&c, &nlen);
    uint32_t nd = rd32(&c);
    for (uint32_t d = 0; d < nd; d++) { uint64_t dim = rd64(&c); h = (h ^ dim) * 1099511628211ULL; }
    uint32_t type = rd32(&c); uint64_t off = rd64(&c);
    for (uint64_t j = 0; j < nlen; j++) h = (h ^ name[j]) * 1099511628211ULL;
    h = (h ^ type) * 1099511628211ULL; h = (h ^ off) * 1099511628211ULL;
    if (type < 64) g->type_count[type]++;
    offs[i] = off; types[i] = type;
    if (i == 0 || off < g->first_off) g->first_off = off;
    if (c.p > c.end) return -5;
  }
  g->table_hash = h;
  size_t hdr = c.p - base;
  g->data_start = (hdr + g->alignment - 1) / g->alignment * g->alignment;
  // alignment audit deferred to caller (needs data base pointer)
  (void)offs; (void)types;
  return 0;
}
// second pass for pointer alignment: re-walk offsets cheaply via hash
// is not possible; instead caller passes data base and we recount
// misaligned using stored offsets from a fresh parse into arrays.
static uint64_t misaligned_count(const unsigned char *base, size_t len,
                                 const unsigned char *data) {
  Gguf g; if (parse_gguf(base, len, &g)) return UINT64_MAX;
  Cur c = {base + 24, base + len};
  // skip kv again
  for (uint64_t i = 0; i < g.kv; i++) {
    uint64_t klen; rdstr(&c, &klen); uint32_t type = rd32(&c);
    skip_value(&c, type, NULL, NULL, 0);
  }
  uint64_t bad = 0;
  for (uint64_t i = 0; i < g.tensors; i++) {
    uint64_t nlen; rdstr(&c, &nlen); uint32_t nd = rd32(&c);
    c.p += 8 * nd; rd32(&c); uint64_t off = rd64(&c);
    if ((uintptr_t)(data + off) % 32) bad++;
  }
  return bad;
}

int main(int argc, char **argv) {
  const char *arm = argv[1], *path = argv[2];
  int fd = open(path, O_RDONLY);
  if (fd < 0) { perror("open"); return 1; }
  off_t file_len = lseek(fd, 0, SEEK_END);
  long rss0 = status_kb("VmRSS:");
  double t0 = now_s(), t_ready, t_load, t_stream2 = -1, t_drop;
  uint64_t sum = 0;
  unsigned char *base = NULL; size_t map_len = 0;
  Gguf g; uint64_t misaligned = UINT64_MAX;
  int is_zc = !strncmp(arm, "zerocopy", 8);
  if (is_zc) {
    base = mmap(NULL, file_len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); return 1; }
    map_len = file_len;
    if (parse_gguf(base, file_len, &g)) { fprintf(stderr, "parse fail\n"); return 1; }
    misaligned = misaligned_count(base, file_len, base + g.data_start);
    t_ready = now_s() - t0;  // mapping + tensor table usable, no copy
    double t1 = now_s();
    size_t data_len = file_len - g.data_start;
    if (!strcmp(arm, "zerocopy_lazy")) {
      sum = stream_sum(base, 4096);
    } else {
      if (!strcmp(arm, "zerocopy_populate")) {
        // populate data range only (page-rounded by kernel)
        size_t pg = 4096;
        unsigned char *s = base + (g.data_start / pg) * pg;
        madvise(s, (base + file_len) - s, MADV_POPULATE_READ);
      }
      sum = stream_sum(base + g.data_start, data_len);
    }
    t_load = now_s() - t1;
    if (strcmp(arm, "zerocopy_lazy")) {
      t1 = now_s(); sum += stream_sum(base + g.data_start, data_len);
      t_stream2 = now_s() - t1;
    }
  } else {
    // arena: header via small pread, data via pread into anon arena
    unsigned char *hdr = malloc(1 << 23);
    ssize_t hn = pread(fd, hdr, 1 << 23, 0);
    if (hn <= 0) { perror("pread hdr"); return 1; }
    if (parse_gguf(hdr, hn, &g)) { fprintf(stderr, "parse fail\n"); return 1; }
    size_t data_len = file_len - g.data_start;
    base = mmap(NULL, data_len, PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) { perror("mmap anon"); return 1; }
    map_len = data_len;
    misaligned = misaligned_count(hdr, hn, base);
    double t1 = now_s();
    if (!strcmp(arm, "arena_zero")) memset(base, 0, data_len);
    size_t done = 0;
    while (done < data_len) {
      ssize_t r = pread(fd, base + done, data_len - done,
                        g.data_start + done);
      if (r <= 0) { perror("pread"); return 1; }
      done += r;
    }
    t_load = now_s() - t1;
    t_ready = now_s() - t0;  // arena usable only after full copy
    sum = stream_sum(base, data_len);
    t1 = now_s(); sum += stream_sum(base, data_len);
    t_stream2 = now_s() - t1;
    free(hdr);
  }
  long rss = status_kb("VmRSS:"), hwm = status_kb("VmHWM:");
  long pss, priv, shared; smaps(&pss, &priv, &shared);
  struct rusage ru; getrusage(RUSAGE_SELF, &ru);
  double t1 = now_s(); munmap(base, map_len); t_drop = now_s() - t1;
  long rss_after = status_kb("VmRSS:");
  printf("arm=%s t_ready=%.4f t_load=%.4f t_stream2=%.4f t_drop=%.4f "
         "sum=%016" PRIx64 " tensors=%" PRIu64 " kv=%" PRIu64
         " alignment=%" PRIu64 " data_start=%" PRIu64
         " table_hash=%016" PRIx64 " misaligned32=%" PRIu64
         " q4k=%" PRIu64 " q6k=%" PRIu64 " f32t=%" PRIu64
         " rss0_kb=%ld rss_kb=%ld hwm_kb=%ld pss_kb=%ld "
         "private_kb=%ld shared_kb=%ld minflt=%ld rss_after_kb=%ld\n",
         arm, t_ready, t_load, t_stream2, t_drop, sum, g.tensors, g.kv,
         g.alignment, g.data_start, g.table_hash, misaligned,
         g.type_count[12], g.type_count[14], g.type_count[0],
         rss0, rss, hwm, pss, priv, shared, ru.ru_minflt, rss_after);
  return 0;
}
