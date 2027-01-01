/* s755 multi-row accumulators, shipped layout (no repack):
 * G g16 row-groups at once, lane=row, no hsum. Arms: shipped
 * G=1 (verbatim logic engine-v20-residue/vnni_decode.c
 * matvec512_q8k), G2/G4/G8, G4S2 (split acc chunk-parity),
 * R4 = s746 R4x16 interleaved-layout reference. UNPROVED. */
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct { float d; int8_t qs[256]; int16_t bsums[16]; } Q8k;
_Static_assert(sizeof(Q8k) == 292, "stride");
typedef struct {
  int type, rows, cols, blocks;
  uint8_t *w, *sc, *mn; float *d, *dmin;
  uint8_t *w4, *sc4, *mn4; float *d4, *dmin4;
} Mat;
static void *xalloc(size_t n){ return aligned_alloc(64,(n+63)&~(size_t)63); }
static uint64_t rng_state = 0x755755755ULL;
static uint32_t rnd(void){ rng_state^=rng_state<<13; rng_state^=rng_state>>7;
  rng_state^=rng_state<<17; return (uint32_t)(rng_state>>32); }

static Mat *build(int type,int rows,int cols){
  Mat *m=calloc(1,sizeof *m); m->type=type;m->rows=rows;m->cols=cols;
  int blocks=cols/256, J=type==4?8:16; m->blocks=blocks;
  size_t gb=(size_t)(rows/16)*blocks, g64=(size_t)(rows/64)*blocks;
  m->w=xalloc((size_t)rows*cols); m->w4=xalloc((size_t)rows*cols);
  m->sc=xalloc(gb*J*16); m->sc4=xalloc(g64*J*64);
  m->mn=type==4?xalloc(gb*8*16):NULL; m->mn4=type==4?xalloc(g64*8*64):NULL;
  m->d=xalloc(gb*64); m->d4=xalloc(g64*256);
  m->dmin=type==4?xalloc(gb*64):NULL; m->dmin4=type==4?xalloc(g64*256):NULL;
  uint8_t umax=type==4?15:63;
  for(int g16=0;g16<rows/16;g16++) for(int b=0;b<blocks;b++){
    size_t gbb=(size_t)g16*blocks+b;
    size_t g64b=(size_t)(g16/4)*blocks+b; int s4=g16%4;
    for(int gc=0;gc<64;gc++) for(int lane=0;lane<16;lane++)
      for(int k=0;k<4;k++){ uint8_t u=rnd()%(umax+1);
        m->w[(gbb*64+gc)*64+lane*4+k]=u;
        m->w4[((g64b*64+gc)*4+s4)*64+lane*4+k]=u; }
    for(int j=0;j<J;j++) for(int lane=0;lane<16;lane++){
      uint8_t s=type==4?rnd()%64:(uint8_t)(rnd()%17)-8;
      m->sc[(gbb*J+j)*16+lane]=s; m->sc4[((g64b*J+j)*4+s4)*16+lane]=s;
      if(type==4){ uint8_t mn=rnd()%64;
        m->mn[(gbb*8+j)*16+lane]=mn; m->mn4[((g64b*8+j)*4+s4)*16+lane]=mn; } }
    for(int lane=0;lane<16;lane++){
      float d=0.001f*(1+rnd()%100), dm=0.001f*(rnd()%50);
      m->d[gbb*16+lane]=d; m->d4[(g64b*4+s4)*16+lane]=d;
      if(type==4){ m->dmin[gbb*16+lane]=dm; m->dmin4[(g64b*4+s4)*16+lane]=dm; } }
  }
  return m;
}

#define TGT __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
#define SCALE(M,PTR) ((M)->type==4 \
  ?_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(PTR))) \
  :_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(PTR))))
#define TERM(M,ACT,GB,S,MM,D,DMIN) ((M)->type==4 \
  ?_mm512_mul_ps(_mm512_set1_ps((ACT)->d),_mm512_sub_ps( \
      _mm512_mul_ps(_mm512_loadu_ps((D)+(GB)*16),_mm512_cvtepi32_ps(S)), \
      _mm512_mul_ps(_mm512_loadu_ps((DMIN)+(GB)*16),_mm512_cvtepi32_ps(MM)))) \
  :_mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps((ACT)->d), \
      _mm512_loadu_ps((D)+(GB)*16)),_mm512_cvtepi32_ps(S)))

/* G row-groups on shipped layout; SPLIT=2 halves dpbusd chain.
 * Base pointers hoisted per group (integration form); v1
 * recomputed gb arithmetic in the chunk loop and handicapped
 * G>1 arms, discarded. */
#define GEN(NAME,G,SPLIT) \
TGT static void NAME(Mat *m,const Q8k *acts,float *out){ \
  const int J=m->type==4?8:16, C=m->type==4?8:4; \
  for(int g0=0;g0<m->rows/16;g0+=G){ \
    __m512 outv[G]; \
    for(int s=0;s<G;s++) outv[s]=_mm512_setzero_ps(); \
    for(int b=0;b<m->blocks;b++){ \
      const uint8_t *wp[G],*scp[G],*mnp[G]; \
      const float *dp[G],*dmp[G]; \
      for(int s=0;s<G;s++){ size_t gb=(size_t)(g0+s)*m->blocks+b; \
        wp[s]=m->w+gb*4096; scp[s]=m->sc+gb*J*16; \
        mnp[s]=m->mn?m->mn+gb*128:NULL; \
        dp[s]=m->d+gb*16; dmp[s]=m->dmin?m->dmin+gb*16:NULL; } \
      __m512i S[G],M[G]; \
      for(int s=0;s<G;s++){S[s]=_mm512_setzero_si512();M[s]=_mm512_setzero_si512();} \
      for(int j=0;j<J;j++){ \
        __m512i acc[G][SPLIT]; \
        for(int s=0;s<G;s++) for(int p=0;p<SPLIT;p++) \
          acc[s][p]=_mm512_setzero_si512(); \
        for(int chunk=0;chunk<C;chunk++){ int gc=j*C+chunk; int32_t ab4; \
          memcpy(&ab4,acts[b].qs+gc*4,4); \
          __m512i ab=_mm512_set1_epi32(ab4); \
          for(int s=0;s<G;s++) \
            acc[s][chunk&(SPLIT-1)]=_mm512_dpbusd_epi32( \
              acc[s][chunk&(SPLIT-1)], \
              _mm512_loadu_si512(wp[s]+gc*64),ab); } \
        for(int s=0;s<G;s++){ \
          __m512i a=acc[s][0]; \
          for(int p=1;p<SPLIT;p++) a=_mm512_add_epi32(a,acc[s][p]); \
          __m512i scale=SCALE(m,scp[s]+j*16); \
          if(m->type==4){ \
            int bs=(int)acts[b].bsums[2*j]+(int)acts[b].bsums[2*j+1]; \
            __m512i minv=_mm512_cvtepu8_epi32(_mm_loadu_si128( \
              (const __m128i*)(mnp[s]+j*16))); \
            S[s]=_mm512_add_epi32(S[s],_mm512_mullo_epi32(scale,a)); \
            M[s]=_mm512_add_epi32(M[s],_mm512_mullo_epi32(minv, \
              _mm512_set1_epi32(bs))); \
          } else { \
            S[s]=_mm512_add_epi32(S[s],_mm512_mullo_epi32(scale, \
              _mm512_sub_epi32(a,_mm512_set1_epi32( \
                32*(int)acts[b].bsums[j])))); } } \
      } \
      for(int s=0;s<G;s++) \
        outv[s]=_mm512_add_ps(outv[s], m->type==4 \
          ?_mm512_mul_ps(_mm512_set1_ps(acts[b].d),_mm512_sub_ps( \
              _mm512_mul_ps(_mm512_loadu_ps(dp[s]),_mm512_cvtepi32_ps(S[s])), \
              _mm512_mul_ps(_mm512_loadu_ps(dmp[s]),_mm512_cvtepi32_ps(M[s])))) \
          :_mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(acts[b].d), \
              _mm512_loadu_ps(dp[s])),_mm512_cvtepi32_ps(S[s]))); \
    } \
    for(int s=0;s<G;s++) _mm512_storeu_ps(out+(g0+s)*16,outv[s]); \
  } \
}
GEN(shipped,1,1)
GEN(g2,2,1)
GEN(g4,4,1)
GEN(g8,8,1)
GEN(g4s2,4,2)

/* s746 R4x16 reference (interleaved layout). */
TGT static void r4(Mat *m,const Q8k *acts,float *out){
  const int J=m->type==4?8:16, C=m->type==4?8:4;
  for(int g64=0;g64<m->rows/64;g64++){
    __m512 outv[4];
    for(int s=0;s<4;s++) outv[s]=_mm512_setzero_ps();
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g64*m->blocks+b;
      __m512i S[4],M[4];
      for(int s=0;s<4;s++){S[s]=_mm512_setzero_si512();M[s]=_mm512_setzero_si512();}
      for(int j=0;j<J;j++){
        __m512i acc[4];
        for(int s=0;s<4;s++) acc[s]=_mm512_setzero_si512();
        for(int chunk=0;chunk<C;chunk++){ int gc=j*C+chunk; int32_t ab4;
          memcpy(&ab4,acts[b].qs+gc*4,4);
          __m512i ab=_mm512_set1_epi32(ab4);
          const uint8_t *wp=m->w4+(gb*64+gc)*256;
          for(int s=0;s<4;s++)
            acc[s]=_mm512_dpbusd_epi32(acc[s],
              _mm512_loadu_si512(wp+s*64),ab); }
        for(int s=0;s<4;s++){
          __m512i scale=SCALE(m,m->sc4+((gb*J+j)*4+s)*16);
          if(m->type==4){
            int bs=(int)acts[b].bsums[2*j]+(int)acts[b].bsums[2*j+1];
            __m512i minv=_mm512_cvtepu8_epi32(_mm_loadu_si128(
              (const __m128i*)(m->mn4+((gb*8+j)*4+s)*16)));
            S[s]=_mm512_add_epi32(S[s],_mm512_mullo_epi32(scale,acc[s]));
            M[s]=_mm512_add_epi32(M[s],_mm512_mullo_epi32(minv,
              _mm512_set1_epi32(bs)));
          } else {
            S[s]=_mm512_add_epi32(S[s],_mm512_mullo_epi32(scale,
              _mm512_sub_epi32(acc[s],_mm512_set1_epi32(
                32*(int)acts[b].bsums[j]))));
          }
        }
      }
      for(int s=0;s<4;s++)
        outv[s]=_mm512_add_ps(outv[s],
          TERM(m,&acts[b],(gb*4+s),S[s],M[s],m->d4,m->dmin4));
    }
    for(int s=0;s<4;s++) _mm512_storeu_ps(out+(g64*4+s)*16,outv[s]);
  }
}

static double now_s(void){ struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+ts.tv_nsec*1e-9; }
static int cmp_d(const void *a,const void *b){
  double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y); }
typedef void (*Fn)(Mat*,const Q8k*,float*);

int main(void){
  struct {int type,rows,cols,reps;} shapes[]={
    {4,3072,1024,400},{4,1024,3072,400},{4,2048,1024,600},
    {6,151936,1024,6}};
  const char *names[]={"shipped","g2","g4","g8","g4s2","r4"};
  Fn fns[]={shipped,g2,g4,g8,g4s2,r4};
  enum {NV=6,ROUNDS=25};
  for(unsigned si=0;si<sizeof shapes/sizeof *shapes;si++){
    int type=shapes[si].type,rows=shapes[si].rows,cols=shapes[si].cols;
    int reps=shapes[si].reps, blocks=cols/256;
    Mat *m=build(type,rows,cols);
    Q8k *acts=xalloc(blocks*sizeof(Q8k));
    for(int b=0;b<blocks;b++){ acts[b].d=0.01f*(1+b);
      for(int k=0;k<256;k++) acts[b].qs[k]=(int8_t)(rnd()%255)-127;
      for(int j=0;j<16;j++){ int s=0;
        for(int k=0;k<16;k++) s+=acts[b].qs[j*16+k]; acts[b].bsums[j]=s; } }
    float *o1=xalloc(rows*4),*o2=xalloc(rows*4);
    shipped(m,acts,o1);
    printf("Q%d %dx%d exact:",type,rows,cols);
    for(int v=1;v<NV;v++){ memset(o2,0xA5,rows*4); fns[v](m,acts,o2);
      int exact=memcmp(o1,o2,rows*4)==0;
      printf(" %s=%d",names[v],exact);
      if(!exact){ printf(" BITWISE FAIL\n"); return 1; } }
    printf("\n"); fflush(stdout);
    double t[ROUNDS][NV];
    for(int rd=0;rd<ROUNDS;rd++)
      for(int k=0;k<NV;k++){ int v=(k+rd)%NV; /* rotate order */
        double t0=now_s();
        for(int i=0;i<reps;i++) fns[v](m,acts,o2);
        t[rd][v]=now_s()-t0; }
    for(int v=0;v<NV;v++){
      double ratio[ROUNDS],us[ROUNDS];
      for(int rd=0;rd<ROUNDS;rd++){
        ratio[rd]=t[rd][0]/t[rd][v]; us[rd]=t[rd][v]/reps*1e6; }
      qsort(ratio,ROUNDS,8,cmp_d); qsort(us,ROUNDS,8,cmp_d);
      printf("  %-8s ratio_vs_shipped median=%.4f [%.4f..%.4f] us=%.1f GB/s=%.2f\n",
        names[v],ratio[ROUNDS/2],ratio[0],ratio[ROUNDS-1],us[ROUNDS/2],
        (double)rows*cols/(us[ROUNDS/2]*1e-6)/1e9);
    }
    /* direct g4-vs-r4 and g4s2-vs-r4 per-round */
    const int pairs[][2]={{2,5},{4,5}};
    for(int p=0;p<2;p++){ double ratio[ROUNDS];
      for(int rd=0;rd<ROUNDS;rd++)
        ratio[rd]=t[rd][pairs[p][1]]/t[rd][pairs[p][0]];
      qsort(ratio,ROUNDS,8,cmp_d);
      printf("  %s_vs_r4 speed median=%.4f [%.4f..%.4f]\n",
        names[pairs[p][0]],ratio[ROUNDS/2],ratio[0],ratio[ROUNDS-1]); }
    fflush(stdout);
    free(m->w);free(m->w4);free(m->sc);free(m->sc4);free(m->mn);free(m->mn4);
    free(m->d);free(m->d4);free(m->dmin);free(m->dmin4);free(m);
    free(acts);free(o1);free(o2);
  }
  return 0;
}
