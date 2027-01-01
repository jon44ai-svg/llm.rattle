// s875 spike: repacked-K int-QK+vexp vs f32 KV, decode shape
// ctx2048 d128 nkv8 group2 layers28. Kernels verbatim s869/s872.
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LAYERS 28
#define NKV 8
#define GROUP 2
#define D 128
#define CTX 2048
#define ROWB 136 // 4 q8 blocks * 34
#define NCHUNK (CTX / 64)
#define SCALE 0.08838834764831845f // 1/sqrt(128)

static uint8_t *Vc;   // [L][NKV][CTX][ROWB] s778 layout
static uint8_t *Kr;   // repacked K bytes [..][CTX][128]
static float *Ks;     // repacked K scales [..][CTX][4]
static float *Kf, *Vf; // f32 KV [L][NKV][CTX][D], same rows
static float Qf[LAYERS][NKV * GROUP][D];
static int8_t Qi[LAYERS][NKV * GROUP][D];
static float Qdq[LAYERS][NKV * GROUP][4];
static int Qsum[LAYERS][NKV * GROUP][4];
static float scores[GROUP][CTX], probs[GROUP][CTX];
static float outv[GROUP][D];
static double sink;

static uint64_t rngs = 0x8721234567abcdefULL;
static double rnd(void) {
  rngs ^= rngs >> 12; rngs ^= rngs << 25; rngs ^= rngs >> 27;
  return ((rngs * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0) + 1e-12;
}
static float gauss(void) {
  return (float)(sqrt(-2.0 * log(rnd())) * cos(6.283185307179586 * rnd()));
}

// s778 kv8_store for one row of 128 (same as s869)
static void store_row(uint8_t *dst, const float *v) {
  for (int b = 0; b < 4; b++) {
    float amax = 0;
    for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[b * 32 + i]));
    uint8_t *blk = dst + b * 34;
    if (amax == 0) { blk[0] = blk[1] = 0; memset(blk + 2, 128, 32); continue; }
    _Float16 h = (_Float16)(amax / 127.0f);
    float d = (float)h;
    uint16_t bits; memcpy(&bits, &h, 2);
    blk[0] = bits & 0xff; blk[1] = bits >> 8;
    for (int i = 0; i < 32; i++) {
      int q = (int)lrintf(v[b * 32 + i] / d);
      q = q > 127 ? 127 : q < -127 ? -127 : q;
      blk[2 + i] = (uint8_t)(q + 128);
    }
  }
}
static inline float block_d(const uint8_t *blk) {
  uint16_t bits = blk[0] | (blk[1] << 8);
  _Float16 h; memcpy(&h, &bits, 2);
  return (float)h;
}

static void init(void) {
  size_t n = (size_t)LAYERS * NKV * CTX;
  Vc = aligned_alloc(64, n * ROWB);
  Kr = aligned_alloc(64, n * D); Ks = aligned_alloc(64, n * 4 * 4);
  Kf = aligned_alloc(64, n * D * 4); Vf = aligned_alloc(64, n * D * 4);
  float row[D];
  for (int l = 0; l < LAYERS; l++)
    for (int kv = 0; kv < NKV; kv++) {
      size_t base = ((size_t)l * NKV + kv) * CTX;
      for (int s = 0; s < CTX; s++) {
        size_t r = base + s;
        for (int i = 0; i < D; i++) row[i] = gauss();
        memcpy(Kf + r * D, row, D * 4);
        uint8_t krow[ROWB]; store_row(krow, row);
        for (int b = 0; b < 4; b++) {
          Ks[r * 4 + b] = block_d(krow + b * 34);
          memcpy(Kr + r * D + b * 32, krow + b * 34 + 2, 32);
        }
        for (int i = 0; i < D; i++) row[i] = gauss();
        memcpy(Vf + r * D, row, D * 4);
        store_row(Vc + r * ROWB, row);
      }
    }
  for (int l = 0; l < LAYERS; l++)
    for (int h = 0; h < NKV * GROUP; h++) {
      for (int i = 0; i < D; i++) Qf[l][h][i] = gauss();
      for (int b = 0; b < 4; b++) {
        float amax = 0;
        for (int i = 0; i < 32; i++)
          amax = fmaxf(amax, fabsf(Qf[l][h][b * 32 + i]));
        float dq = amax / 127.0f;
        Qdq[l][h][b] = dq; Qsum[l][h][b] = 0;
        for (int i = 0; i < 32; i++) {
          int q = (int)lrintf(Qf[l][h][b * 32 + i] / dq);
          q = q > 127 ? 127 : q < -127 ? -127 : q;
          Qi[l][h][b * 32 + i] = (int8_t)q;
          Qsum[l][h][b] += q;
        }
      }
    }
}

static inline __m512 kv8_load16(const uint8_t *p, float d) {
  __m512i w = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)p));
  __m512 f = _mm512_castsi512_ps(
      _mm512_or_si512(w, _mm512_set1_epi32(0x4b000000)));
  return _mm512_mul_ps(_mm512_sub_ps(f, _mm512_set1_ps(8388736.0f)),
                       _mm512_set1_ps(d));
}

// s869 qk_repack, verbatim
static void qk_repack(int l, int kv) {
  size_t base = ((size_t)l * NKV + kv) * CTX;
  const uint8_t *kbase = Kr + base * D;
  const float *sbase = Ks + base * 4;
  __m512i q[GROUP][2];
  __m512 dqperm[GROUP][2];
  float cq[GROUP][4];
  for (int g = 0; g < GROUP; g++) {
    for (int i = 0; i < 2; i++) {
      q[g][i] = _mm512_loadu_si512(Qi[l][kv * GROUP + g] + i * 64);
      dqperm[g][i] = _mm512_insertf32x8(
          _mm512_castps256_ps512(_mm256_set1_ps(Qdq[l][kv * GROUP + g][i * 2])),
          _mm256_set1_ps(Qdq[l][kv * GROUP + g][i * 2 + 1]), 1);
    }
    for (int b = 0; b < 4; b++)
      cq[g][b] = Qdq[l][kv * GROUP + g][b] * (float)Qsum[l][kv * GROUP + g][b];
  }
  const __m512i idx0 = _mm512_set_epi32(1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0);
  const __m512i idx1 = _mm512_set_epi32(3,3,3,3,3,3,3,3,2,2,2,2,2,2,2,2);
  for (int s = 0; s < CTX; s++) {
    const uint8_t *row = kbase + (size_t)s * D;
    const float *dk = sbase + (size_t)s * 4;
    __m512 dkvec = _mm512_castps128_ps512(_mm_loadu_ps(dk));
    __m512 dkperm[2] = {_mm512_permutexvar_ps(idx0, dkvec),
                        _mm512_permutexvar_ps(idx1, dkvec)};
    __m512 acc[GROUP] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    for (int half = 0; half < 2; half++) {
      __m512i k = _mm512_loadu_si512(row + half * 64);
      for (int g = 0; g < GROUP; g++) {
        __m512i dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), k, q[g][half]);
        acc[g] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot),
                                 _mm512_mul_ps(dkperm[half], dqperm[g][half]),
                                 acc[g]);
      }
    }
    for (int g = 0; g < GROUP; g++) {
      float corr = dk[0] * cq[g][0] + dk[1] * cq[g][1]
                 + dk[2] * cq[g][2] + dk[3] * cq[g][3];
      scores[g][s] = (_mm512_reduce_add_ps(acc[g]) - 128.0f * corr) * SCALE;
    }
  }
}

// ---- softmax arms ----
static void softmax_scalar(void) {
  for (int g = 0; g < GROUP; g++) {
    float mx = -1e30f;
    for (int s = 0; s < CTX; s++) mx = fmaxf(mx, scores[g][s]);
    float den = 0;
    for (int s = 0; s < CTX; s++) { probs[g][s] = expf(scores[g][s] - mx); den += probs[g][s]; }
    for (int s = 0; s < CTX; s++) probs[g][s] /= den;
  }
}

// deg-7 Taylor exp, |r|<=ln2/2 after range reduction
static inline __m512 vexp512(__m512 x) {
  x = _mm512_max_ps(x, _mm512_set1_ps(-80.0f));
  __m512i k = _mm512_cvtps_epi32(
      _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f)));
  __m512 kf = _mm512_cvtepi32_ps(k);
  __m512 r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(0.693145751953125f), x);
  r = _mm512_fnmadd_ps(kf, _mm512_set1_ps(1.428606765330187e-6f), r);
  __m512 p = _mm512_set1_ps(1.0f / 5040.0f);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 720.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
  __m512i bits = _mm512_slli_epi32(_mm512_add_epi32(k, _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(bits));
}
static void softmax_vec(void) {
  for (int g = 0; g < GROUP; g++) {
    __m512 mxv = _mm512_set1_ps(-1e30f);
    for (int s = 0; s < CTX; s += 16)
      mxv = _mm512_max_ps(mxv, _mm512_loadu_ps(scores[g] + s));
    __m512 mx = _mm512_set1_ps(_mm512_reduce_max_ps(mxv));
    __m512 denv = _mm512_setzero_ps();
    for (int s = 0; s < CTX; s += 16) {
      __m512 e = vexp512(_mm512_sub_ps(_mm512_loadu_ps(scores[g] + s), mx));
      _mm512_storeu_ps(probs[g] + s, e);
      denv = _mm512_add_ps(denv, e);
    }
    __m512 inv = _mm512_set1_ps(1.0f / _mm512_reduce_add_ps(denv));
    for (int s = 0; s < CTX; s += 16)
      _mm512_storeu_ps(probs[g] + s,
                       _mm512_mul_ps(_mm512_loadu_ps(probs[g] + s), inv));
  }
}

// ---- V arms ----
static void v_dequant(int l, int kv) {
  const uint8_t *vbase = Vc + ((size_t)l * NKV + kv) * CTX * ROWB;
  __m512 o[GROUP][8];
  for (int g = 0; g < GROUP; g++)
    for (int i = 0; i < 8; i++) o[g][i] = _mm512_setzero_ps();
  for (int s = 0; s < CTX; s++) {
    const uint8_t *row = vbase + (size_t)s * ROWB;
    __m512 p[GROUP] = {_mm512_set1_ps(probs[0][s]), _mm512_set1_ps(probs[1][s])};
    for (int b = 0; b < 4; b++) {
      float d = block_d(row + b * 34);
      for (int half = 0; half < 2; half++) {
        __m512 v = kv8_load16(row + b * 34 + 2 + half * 16, d);
        for (int g = 0; g < GROUP; g++)
          o[g][b * 2 + half] = _mm512_fmadd_ps(v, p[g], o[g][b * 2 + half]);
      }
    }
  }
  for (int g = 0; g < GROUP; g++)
    for (int i = 0; i < 8; i++)
      _mm512_storeu_ps(outv[g] + i * 16, o[g][i]);
  sink += outv[0][0] + outv[1][127];
}


// ---- f32 KV arms (shipped-like) ----
static void qk_f32(int l, int kv) {
  const float *kb = Kf + ((size_t)l * NKV + kv) * CTX * D;
  __m512 q[GROUP][8];
  for (int g = 0; g < GROUP; g++)
    for (int i = 0; i < 8; i++)
      q[g][i] = _mm512_loadu_ps(Qf[l][kv * GROUP + g] + i * 16);
  for (int s = 0; s < CTX; s++) {
    const float *row = kb + (size_t)s * D;
    __m512 a[GROUP] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    for (int i = 0; i < 8; i++) {
      __m512 k = _mm512_loadu_ps(row + i * 16);
      for (int g = 0; g < GROUP; g++) a[g] = _mm512_fmadd_ps(k, q[g][i], a[g]);
    }
    for (int g = 0; g < GROUP; g++)
      scores[g][s] = _mm512_reduce_add_ps(a[g]) * SCALE;
  }
}
static void v_f32(int l, int kv) {
  const float *vb = Vf + ((size_t)l * NKV + kv) * CTX * D;
  __m512 o[GROUP][8];
  for (int g = 0; g < GROUP; g++)
    for (int i = 0; i < 8; i++) o[g][i] = _mm512_setzero_ps();
  for (int s = 0; s < CTX; s++) {
    const float *row = vb + (size_t)s * D;
    __m512 p[GROUP] = {_mm512_set1_ps(probs[0][s]), _mm512_set1_ps(probs[1][s])};
    for (int i = 0; i < 8; i++) {
      __m512 v = _mm512_loadu_ps(row + i * 16);
      for (int g = 0; g < GROUP; g++)
        o[g][i] = _mm512_fmadd_ps(v, p[g], o[g][i]);
    }
  }
  for (int g = 0; g < GROUP; g++)
    for (int i = 0; i < 8; i++) _mm512_storeu_ps(outv[g] + i * 16, o[g][i]);
  sink += outv[0][0] + outv[1][127];
}
typedef void (*arm_fn)(int, int);

// REPS inside each timed pass: single passes are bimodal
// (~12 vs ~80 ms) under VM cgroup quota throttling, which
// corrupts paired medians; multi-rep passes throttle both
// arms proportionally. Times reported per pass (total/REPS).
#define REPS 8
static void pass(arm_fn a) {
  for (int rep = 0; rep < REPS; rep++)
    for (int l = 0; l < LAYERS; l++)
      for (int kv = 0; kv < NKV; kv++) a(l, kv);
}
static double now(void) {
  struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static int cmpd(const void *a, const void *b) {
  double x = *(const double *)a, y = *(const double *)b;
  return (x > y) - (x < y);
}
static double median(double *v, int n) {
  qsort(v, n, sizeof(double), cmpd);
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static void paired(const char *name, arm_fn a, arm_fn b, int rounds) {
  double *ratio = malloc(rounds * sizeof(double));
  double *ta = malloc(rounds * sizeof(double));
  double *tb = malloc(rounds * sizeof(double));
  for (int r = 0; r < rounds; r++) {
    double t0, t1, t2;
    if (r % 2 == 0) {
      t0 = now(); pass(a); t1 = now(); pass(b); t2 = now();
      ta[r] = (t1 - t0) / REPS; tb[r] = (t2 - t1) / REPS;
    } else {
      t0 = now(); pass(b); t1 = now(); pass(a); t2 = now();
      tb[r] = (t1 - t0) / REPS; ta[r] = (t2 - t1) / REPS;
    }
    ratio[r] = ta[r] / tb[r];
    printf("  %s round%d a=%.3fms b=%.3fms ratio=%.4f loadavg=", name, r,
           ta[r] * 1e3, tb[r] * 1e3, ratio[r]);
    FILE *f = fopen("/proc/loadavg", "r"); char buf[64] = {0};
    if (f) { if (!fgets(buf, 64, f)) buf[0] = 0; fclose(f); }
    printf("%s", buf);
    fflush(stdout);
  }
  double mn = ratio[0], mx = ratio[0];
  for (int r = 0; r < rounds; r++) { mn = fmin(mn, ratio[r]); mx = fmax(mx, ratio[r]); }
  printf("RESULT %s median_ratio=%.4f min=%.4f max=%.4f a_med=%.3fms b_med=%.3fms rounds=%d\n",
         name, median(ratio, rounds), mn, mx, median(ta, rounds) * 1e3,
         median(tb, rounds) * 1e3, rounds);
  free(ratio); free(ta); free(tb);
}


static void arm_f32(int l,int kv){qk_f32(l,kv);softmax_scalar();v_f32(l,kv);}
static void arm_f32vexp(int l,int kv){qk_f32(l,kv);softmax_vec();v_f32(l,kv);}
static void arm_cand(int l,int kv){qk_repack(l,kv);softmax_scalar();v_dequant(l,kv);}
static void arm_candvexp(int l,int kv){qk_repack(l,kv);softmax_vec();v_dequant(l,kv);}
// write path per token, all layers: append one K+V row per kv head
static float wrow[LAYERS*NKV*2*D]; static uint8_t wbuf[LAYERS*NKV*ROWB];
static float wf32[LAYERS*NKV*2*D]; static uint8_t wkr[LAYERS*NKV*D];
static float wks[LAYERS*NKV*4];
static void write_f32(void){for(int i=0;i<LAYERS*NKV;i++){memcpy(wf32+i*2*D,wrow+(size_t)i*2*D,2*D*4);}sink+=wf32[3];}
static void write_cand(void){
  for(int i=0;i<LAYERS*NKV;i++){
    const float *k=wrow+(size_t)i*2*D, *v=k+D;
    uint8_t krow[ROWB]; store_row(krow,k);
    for(int b=0;b<4;b++){wks[i*4+b]=block_d(krow+b*34);memcpy(wkr+i*D+b*32,krow+b*34+2,32);}
    store_row(wbuf+i*ROWB,v);
  }
  // Q quantization, 16 heads x 28 layers
  for(int l=0;l<LAYERS;l++)for(int h=0;h<NKV*GROUP;h++)for(int b=0;b<4;b++){
    float amax=0;for(int i=0;i<32;i++)amax=fmaxf(amax,fabsf(Qf[l][h][b*32+i]));
    float dq=amax/127.0f;int sum=0;
    for(int i=0;i<32;i++){int q=(int)lrintf(Qf[l][h][b*32+i]/dq);q=q>127?127:q<-127?-127:q;Qi[l][h][b*32+i]=(int8_t)q;sum+=q;}
    Qdq[l][h][b]=dq;Qsum[l][h][b]=sum;
  }
  sink+=wkr[3]+wbuf[5];
}

// exploratory (post-hoc, no hypothesis): vectorized quantize write
static void quant_row_vec(const float *v,uint8_t *bytes,float *scales){
  for(int b=0;b<4;b++){
    __m512 a0=_mm512_loadu_ps(v+b*32),a1=_mm512_loadu_ps(v+b*32+16);
    float amax=fmaxf(_mm512_reduce_max_ps(_mm512_abs_ps(a0)),
                     _mm512_reduce_max_ps(_mm512_abs_ps(a1)));
    _Float16 h=(_Float16)(amax/127.0f); float d=(float)h; scales[b]=d;
    __m512 inv=_mm512_set1_ps(d>0?1.0f/d:0.0f);
    __m512i q0=_mm512_cvtps_epi32(_mm512_mul_ps(a0,inv));
    __m512i q1=_mm512_cvtps_epi32(_mm512_mul_ps(a1,inv));
    q0=_mm512_add_epi32(q0,_mm512_set1_epi32(128));
    q1=_mm512_add_epi32(q1,_mm512_set1_epi32(128));
    _mm_storeu_si128((__m128i*)(bytes+b*32),_mm512_cvtepi32_epi8(q0));
    _mm_storeu_si128((__m128i*)(bytes+b*32+16),_mm512_cvtepi32_epi8(q1));
  }
}
static void write_cand_vec(void){
  for(int i=0;i<LAYERS*NKV;i++){
    const float *k=wrow+(size_t)i*2*D,*v=k+D; float sc[4];
    quant_row_vec(k,wkr+i*D,wks+i*4);
    uint8_t vb[D]; quant_row_vec(v,vb,sc);
    for(int b=0;b<4;b++){_Float16 h=(_Float16)sc[b];uint16_t bits;memcpy(&bits,&h,2);
      wbuf[i*ROWB+b*34]=bits&0xff;wbuf[i*ROWB+b*34+1]=bits>>8;
      memcpy(wbuf+i*ROWB+b*34+2,vb+b*32,32);}
  }
  for(int l=0;l<LAYERS;l++)for(int h=0;h<NKV*GROUP;h++){
    float sc[4]; uint8_t qb[D];
    // Q quant without +128 bias: reuse then subtract
    quant_row_vec(Qf[l][h],qb,sc);
    for(int b=0;b<4;b++){int sum=0;
      for(int i=0;i<32;i++){int q=(int)qb[b*32+i]-128;Qi[l][h][b*32+i]=(int8_t)q;sum+=q;}
      Qdq[l][h][b]=sc[b];Qsum[l][h][b]=sum;}
  }
  sink+=wkr[3]+wbuf[5];
}
static void write_bench(void){
  for(int i=0;i<LAYERS*NKV*2*D;i++)wrow[i]=gauss();
  const int N=2000; double tf[9],tc[9];
  for(int r=0;r<9;r++){double t0=now();
    if(r%2==0){for(int i=0;i<N;i++)write_f32();double t1=now();for(int i=0;i<N;i++)write_cand();double t2=now();tf[r]=(t1-t0)/N;tc[r]=(t2-t1)/N;}
    else{for(int i=0;i<N;i++)write_cand();double t1=now();for(int i=0;i<N;i++)write_f32();double t2=now();tc[r]=(t1-t0)/N;tf[r]=(t2-t1)/N;}}
  printf("RESULT writepath f32_med=%.2fus cand_med=%.2fus ratio=%.3f per token all layers\n",
         median(tf,9)*1e6,median(tc,9)*1e6,median(tc,9)/median(tf,9));
  double tv[9];
  for(int r=0;r<9;r++){double t0=now();for(int i=0;i<N;i++)write_cand_vec();tv[r]=(now()-t0)/N;}
  printf("RESULT writepath cand_vec_med=%.2fus ratio_vs_f32=%.3f (exploratory)\n",
         median(tv,9)*1e6,median(tv,9)/median(tf,9));
}

static void verify(void){
  static float refp[GROUP][CTX],refo[GROUP][D];
  double kl=0,klm=0,klv=0,se=0,ref2=0,mx=0; long heads=0;
  for(int l=0;l<LAYERS;l++)for(int kv=0;kv<NKV;kv++){
    qk_f32(l,kv);softmax_scalar();memcpy(refp,probs,sizeof refp);
    v_f32(l,kv);memcpy(refo,outv,sizeof refo);
    qk_repack(l,kv);softmax_vec();
    for(int g=0;g<GROUP;g++){double k=0;
      for(int s=0;s<CTX;s++)if(refp[g][s]>0)k+=refp[g][s]*log(refp[g][s]/probs[g][s]);
      kl+=k;klm=fmax(klm,k);heads++;}
    v_dequant(l,kv);
    for(int g=0;g<GROUP;g++)for(int d=0;d<D;d++){double e=outv[g][d]-refo[g][d];
      se+=e*e;mx=fmax(mx,fabs(e));ref2+=(double)refo[g][d]*refo[g][d];}
    qk_f32(l,kv);softmax_vec();
    for(int g=0;g<GROUP;g++)for(int s=0;s<CTX;s++)
      if(refp[g][s]>0)klv+=refp[g][s]*log(refp[g][s]/probs[g][s]);
  }
  long nout=(long)LAYERS*NKV*GROUP*D;
  printf("KL(p_f32||p_candvexp) mean=%.3e max=%.3e heads=%ld\n",kl/heads,klm,heads);
  printf("KL(p_f32||p_f32vexp) mean=%.3e\n",klv/heads);
  printf("candvexp out vs f32: relRMS=%.5f maxabs=%.6f f32RMS=%.6f\n",
         sqrt(se/ref2),mx,sqrt(ref2/nout));
}
int main(int argc,char**argv){
  init(); verify(); write_bench(); if(argc>1){printf("sink=%f\n",sink);return 0;}
  for(int i=0;i<2;i++){pass(arm_f32);pass(arm_f32vexp);pass(arm_cand);pass(arm_candvexp);}
  printf("paired full-attn ctx%d [t1]:\n",CTX);
  paired("full f32/candvexp",arm_f32,arm_candvexp,15);
  paired("full f32vexp/candvexp",arm_f32vexp,arm_candvexp,15);
  paired("full f32/cand",arm_f32,arm_cand,15);
  paired("full f32/f32 AA",arm_f32,arm_f32,9);
  printf("sink=%f\n",sink); return 0;
}
