// s716 micro: f16 KV widen+dot streaming, shipped vs cheap-guard vs guardless vs vcvtph2ps.
// Attn-component only (s506 stratum), not engine-level. [VM t1] label in README.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static __m512 widen_shipped(const uint16_t*p){
  __m512i h=_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p));
  __m512i sign=_mm512_slli_epi32(_mm512_and_si512(h,_mm512_set1_epi32(0x8000)),16);
  __m512i mag=_mm512_slli_epi32(_mm512_and_si512(h,_mm512_set1_epi32(0x7fff)),13);
  __m512 f=_mm512_castsi512_ps(_mm512_or_si512(sign,mag));
  __m512 finite=_mm512_mul_ps(f,_mm512_set1_ps(5.192296858534828e33f));
  __m512i sb=_mm512_or_si512(sign,_mm512_or_si512(_mm512_set1_epi32(0x7f800000),
    _mm512_slli_epi32(_mm512_and_si512(h,_mm512_set1_epi32(0x03ff)),13)));
  __mmask16 sp=_mm512_cmpeq_epi32_mask(_mm512_and_si512(h,_mm512_set1_epi32(0x7c00)),_mm512_set1_epi32(0x7c00));
  return _mm512_mask_blend_ps(sp,finite,_mm512_castsi512_ps(sb));}
static __m512 widen_cheap(const uint16_t*p){
  __m512i h=_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p));
  __m512i sign=_mm512_slli_epi32(_mm512_and_si512(h,_mm512_set1_epi32(0x8000)),16);
  __m512i mag=_mm512_slli_epi32(_mm512_and_si512(h,_mm512_set1_epi32(0x7fff)),13);
  __m512 f=_mm512_castsi512_ps(_mm512_or_si512(sign,mag));
  __m512 finite=_mm512_mul_ps(f,_mm512_set1_ps(5.192296858534828e33f));
  __mmask16 sp=_mm512_cmpeq_epi32_mask(_mm512_and_si512(h,_mm512_set1_epi32(0x7c00)),_mm512_set1_epi32(0x7c00));
  __m512i delta=_mm512_maskz_mov_epi32(sp,_mm512_set1_epi32(0x38000000));
  return _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(finite),delta));}
static __m512 widen_guardless(const uint16_t*p){
  __m512i h=_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p));
  __m512i sign=_mm512_slli_epi32(_mm512_and_si512(h,_mm512_set1_epi32(0x8000)),16);
  __m512i mag=_mm512_slli_epi32(_mm512_and_si512(h,_mm512_set1_epi32(0x7fff)),13);
  __m512 f=_mm512_castsi512_ps(_mm512_or_si512(sign,mag));
  return _mm512_mul_ps(f,_mm512_set1_ps(5.192296858534828e33f));}
static __m512 widen_cvtph(const uint16_t*p){
  return _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p));}
typedef __m512 (*W)(const uint16_t*);
static W ws[4]={widen_shipped,widen_cheap,widen_guardless,widen_cvtph};
static const char*names[4]={"shipped","cheap","guardless","cvtph"};
int main(void){
  // exactness on all patterns, vector form
  static uint16_t pat[65536]; for(int i=0;i<65536;i++)pat[i]=i;
  for(int v=1;v<4;v++){long diff=0;for(int i=0;i<65536;i+=16){
    __m512i a=_mm512_castps_si512(ws[0](pat+i)),b=_mm512_castps_si512(ws[v](pat+i));
    diff+=__builtin_popcount(_mm512_cmpneq_epi32_mask(a,b));}
    printf("exact %s diff_vs_shipped=%ld/65536\n",names[v],diff);}
  const size_t N=(getenv("N")?strtoul(getenv("N"),0,10):(16u<<20)); printf("N=%zu f16 (%zu KiB)\n",N,N*2/1024);
  uint16_t*buf=malloc(N*2); float*q=malloc(128*4);
  uint32_t s=12345; for(size_t i=0;i<N;i++){s=s*1664525+1013904223;buf[i]=0x3c00|((s>>16)&0x3ff)|((s>>8)&0x8000);}
  for(int i=0;i<128;i++)q[i]=0.01f*(i%7-3);
  const int ROUNDS=9,PASSES=(getenv("PASSES")?atoi(getenv("PASSES")):6); double t[4][9];
  for(int r=0;r<ROUNDS;r++)for(int k=0;k<4;k++){int v=(k+r)%4; // rotate order
    double t0=now(); __m512 acc=_mm512_setzero_ps();
#define RUN(W) for(int p=0;p<PASSES;p++)for(size_t i=0;i<N;i+=128)\
      for(int j=0;j<128;j+=16)acc=_mm512_fmadd_ps(W(buf+i+j),_mm512_loadu_ps(q+j),acc);
    switch(v){case 0:RUN(widen_shipped)break;case 1:RUN(widen_cheap)break;
      case 2:RUN(widen_guardless)break;default:RUN(widen_cvtph)break;}
    t[v][r]=now()-t0; volatile float sink=_mm512_reduce_add_ps(acc);(void)sink;}
  for(int v=0;v<4;v++){ // median
    double a[9];memcpy(a,t[v],sizeof a);
    for(int i=0;i<9;i++)for(int j=i+1;j<9;j++)if(a[j]<a[i]){double x=a[i];a[i]=a[j];a[j]=x;}
    printf("%s median_s=%.4f rounds=",names[v],a[4]);
    for(int r=0;r<9;r++)printf("%.3f ",t[v][r]); printf("\n");}
  return 0;}
