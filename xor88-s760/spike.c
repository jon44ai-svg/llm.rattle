/* s760 paired micro: shipped vpdpbusd+correction vs XOR-signed
 * maddubs form. Lane=row layout both, exact int32 out. */
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define ROWS 8192
#define COLS 1024
#define J (COLS/32)          /* Q4 subblocks */
#define G (ROWS/16)
static uint8_t *wu, *ws;     /* [g][j][chunk8][lane16][4k] u / u-8 */
static int32_t *corr;        /* [g][j][lane] 128*sum(w') */
static int8_t qs[COLS];
static int bsum[J];
static uint32_t rng=12345;
static uint32_t rnd(void){rng=rng*1664525u+1013904223u;return rng>>8;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
  return t.tv_sec+1e-9*t.tv_nsec;}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void shipped(int32_t*out){
  for(int g=0;g<G;g++){ __m512i S=_mm512_setzero_si512();
    for(int j=0;j<J;j++){ __m512i acc=_mm512_setzero_si512();
      for(int c=0;c<8;c++){ int32_t qc; memcpy(&qc,qs+j*32+c*4,4);
        acc=_mm512_dpbusd_epi32(acc,
          _mm512_loadu_si512(wu+(((size_t)g*J+j)*8+c)*64),
          _mm512_set1_epi32(qc)); }
      S=_mm512_add_epi32(S,_mm512_sub_epi32(acc,
          _mm512_set1_epi32(8*bsum[j]))); }
    _mm512_storeu_si512(out+g*16,S); } }

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void xorform(int32_t*out){
  /* acts unsigned once per token: qs^0x80 == qs+128 */
  uint8_t qu[COLS]; for(int i=0;i<COLS;i++) qu[i]=(uint8_t)qs[i]^0x80;
  const __m512i ones=_mm512_set1_epi16(1);
  for(int g=0;g<G;g++){ __m512i S=_mm512_setzero_si512();
    for(int j=0;j<J;j++){ __m512i acc=_mm512_setzero_si512();
      for(int c=0;c<8;c++){ int32_t qc; memcpy(&qc,qu+j*32+c*4,4);
        __m512i p=_mm512_maddubs_epi16(_mm512_set1_epi32(qc),
          _mm512_loadu_si512(ws+(((size_t)g*J+j)*8+c)*64));
        acc=_mm512_add_epi32(acc,_mm512_madd_epi16(p,ones)); }
      S=_mm512_add_epi32(S,_mm512_sub_epi32(acc,
          _mm512_loadu_si512(corr+((size_t)g*J+j)*16))); }
    _mm512_storeu_si512(out+g*16,S); } }

/* H3 conversion: packed nibbles -> signed bytes (lo block, hi block) */
#define PN (4<<20)
static uint8_t *packed,*conv_out;
__attribute__((target("avx512f,avx512bw")))
static void conv_psubb(void){
  const __m512i m=_mm512_set1_epi8(0x0F), e=_mm512_set1_epi8(8);
  for(size_t i=0;i<PN;i+=64){ __m512i p=_mm512_loadu_si512(packed+i);
    _mm512_storeu_si512(conv_out+2*i,
      _mm512_sub_epi8(_mm512_and_si512(p,m),e));
    _mm512_storeu_si512(conv_out+2*i+64,
      _mm512_sub_epi8(_mm512_and_si512(_mm512_srli_epi16(p,4),m),e)); } }
__attribute__((target("avx512f,avx512bw")))
static void conv_xor(void){ /* best case: XOR + pshufb LUT sign-extend */
  const __m512i m=_mm512_set1_epi8(0x0F), x=_mm512_set1_epi8((char)0x88);
  /* LUT[n]=signed4(n) for n=u^8 in 0..15, replicated per 16B lane */
  __m512i lut=_mm512_set_epi8( /* args are byte63..byte0 */
    -1,-2,-3,-4,-5,-6,-7,-8,7,6,5,4,3,2,1,0,
    -1,-2,-3,-4,-5,-6,-7,-8,7,6,5,4,3,2,1,0,
    -1,-2,-3,-4,-5,-6,-7,-8,7,6,5,4,3,2,1,0,
    -1,-2,-3,-4,-5,-6,-7,-8,7,6,5,4,3,2,1,0);
  for(size_t i=0;i<PN;i+=64){ __m512i p=_mm512_xor_si512(
      _mm512_loadu_si512(packed+i),x);
    _mm512_storeu_si512(conv_out+2*i,
      _mm512_shuffle_epi8(lut,_mm512_and_si512(p,m)));
    _mm512_storeu_si512(conv_out+2*i+64,
      _mm512_shuffle_epi8(lut,_mm512_and_si512(
        _mm512_srli_epi16(p,4),m))); } }

static int cmpd(const void*a,const void*b){
  double x=*(double*)a,y=*(double*)b; return (x>y)-(x<y); }
int main(void){
  /* exhaustive nibble identity */
  for(int u=0;u<16;u++){ int s=(u^8)>=8?(u^8)-16:(u^8);
    if(s!=u-8){printf("FAIL nibble %d\n",u);return 1;} }
  wu=aligned_alloc(64,(size_t)ROWS*COLS);
  ws=aligned_alloc(64,(size_t)ROWS*COLS);
  corr=aligned_alloc(64,(size_t)G*J*16*4);
  for(int i=0;i<COLS;i++) qs[i]=(int8_t)(rnd()&0xFF);
  for(int j=0;j<J;j++){int s=0;for(int k=0;k<32;k++)s+=qs[j*32+k];bsum[j]=s;}
  for(int g=0;g<G;g++)for(int j=0;j<J;j++){
    int32_t cs[16]={0};
    for(int c=0;c<8;c++)for(int lane=0;lane<16;lane++)for(int k=0;k<4;k++){
      uint8_t u=rnd()&15; size_t idx=(((size_t)g*J+j)*8+c)*64+lane*4+k;
      wu[idx]=u; ws[idx]=(uint8_t)(int8_t)(u-8); cs[lane]+=u-8; }
    for(int lane=0;lane<16;lane++) corr[((size_t)g*J+j)*16+lane]=128*cs[lane]; }
  int32_t *o1=malloc(ROWS*4),*o2=malloc(ROWS*4);
  shipped(o1); xorform(o2);
  if(memcmp(o1,o2,ROWS*4)){printf("FAIL dot identity\n");return 1;}
  /* scalar spot-check 64 rows */
  for(int r=0;r<ROWS;r+=127){ long s=0; int g=r/16,lane=r%16;
    for(int j=0;j<J;j++)for(int c=0;c<8;c++)for(int k=0;k<4;k++)
      s+=(long)qs[j*32+c*4+k]*((int)wu[(((size_t)g*J+j)*8+c)*64+lane*4+k]-8);
    if(s!=o1[r]){printf("FAIL scalar row %d %ld vs %d\n",r,s,o1[r]);return 1;} }
  printf("identity OK: shipped==xor==scalar, %d rows, checksum %d\n",
         ROWS,o1[0]+o1[ROWS-1]);
  packed=malloc(PN); conv_out=malloc(2*PN);
  for(size_t i=0;i<PN;i++) packed[i]=rnd()&0xFF;
  conv_psubb(); uint8_t *ref=malloc(2*PN); memcpy(ref,conv_out,2*PN);
  conv_xor();
  if(memcmp(ref,conv_out,2*PN)){printf("FAIL conv identity\n");return 1;}
  printf("conv identity OK: psubb==xor+LUT, %d nibbles\n",2*PN);
  /* paired AB/BA */
  enum{R=11,K=300};
  double ratio[R],cratio[R],ta[R],tb[R];
  for(int r=0;r<R;r++){ double t0,t1,t2;
    if(r%2==0){ t0=now();for(int i=0;i<K;i++)shipped(o1);t1=now();
                for(int i=0;i<K;i++)xorform(o2);t2=now();
      ta[r]=t1-t0;tb[r]=t2-t1; }
    else { t0=now();for(int i=0;i<K;i++)xorform(o2);t1=now();
           for(int i=0;i<K;i++)shipped(o1);t2=now();
      tb[r]=t1-t0;ta[r]=t2-t1; }
    ratio[r]=ta[r]/tb[r]; }
  for(int r=0;r<R;r++){ double t0,t1,t2,a,b;
    if(r%2==0){ t0=now();for(int i=0;i<60;i++)conv_psubb();t1=now();
                for(int i=0;i<60;i++)conv_xor();t2=now();a=t1-t0;b=t2-t1; }
    else { t0=now();for(int i=0;i<60;i++)conv_xor();t1=now();
           for(int i=0;i<60;i++)conv_psubb();t2=now();b=t1-t0;a=t2-t1; }
    cratio[r]=a/b; }
  qsort(ratio,R,8,cmpd); qsort(cratio,R,8,cmpd);
  qsort(ta,R,8,cmpd); qsort(tb,R,8,cmpd);
  printf("dot [t1] shipped %.3f ms/call xor %.3f ms/call "
         "paired speedup xor/shipped median %.4fx min %.4fx max %.4fx\n",
         ta[R/2]/K*1e3,tb[R/2]/K*1e3,ratio[R/2],ratio[0],ratio[R-1]);
  printf("conv [t1] paired speedup xor+LUT/psubb median %.4fx "
         "min %.4fx max %.4fx\n",cratio[R/2],cratio[0],cratio[R-1]);
  printf("gate >=1.02: %s\n",ratio[R/2]>=1.02?"KEEP":"KILL");
  return 0; }
