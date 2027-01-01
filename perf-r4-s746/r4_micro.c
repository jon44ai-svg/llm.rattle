/* s746 R4x16 micro: shipped matvec512_q8k (verbatim logic,
 * engine-v20-residue/vnni_decode.c) vs R4-style 4-row-group
 * interleave. UNPROVED foreign C. Bitwise gate + paired bench. */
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
  uint8_t *w, *sc, *mn; float *d, *dmin;      /* shipped layout */
  uint8_t *w4, *sc4, *mn4; float *d4, *dmin4; /* R4 layout */
} Mat;

static void *xalloc(size_t n){ return aligned_alloc(64,(n+63)&~(size_t)63); }
static uint64_t rng_state = 0x746746746ULL;
static uint32_t rnd(void){ rng_state^=rng_state<<13; rng_state^=rng_state>>7;
  rng_state^=rng_state<<17; return (uint32_t)(rng_state>>32); }

/* Build both layouts from same logical tensors (random in-range). */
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

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static void shipped(Mat *m,const Q8k *acts,float *out){
  const int J=m->type==4?8:16, C=m->type==4?8:4;
  for(int g16=0;g16<m->rows/16;g16++){
    __m512 outv=_mm512_setzero_ps();
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g16*m->blocks+b;
      __m512i S=_mm512_setzero_si512(),M=_mm512_setzero_si512();
      for(int j=0;j<J;j++){
        __m512i acc=_mm512_setzero_si512();
        for(int chunk=0;chunk<C;chunk++){ int gc=j*C+chunk; int32_t ab4;
          memcpy(&ab4,acts[b].qs+gc*4,4);
          acc=_mm512_dpbusd_epi32(acc,
            _mm512_loadu_si512(m->w+(gb*64+gc)*64),_mm512_set1_epi32(ab4)); }
        __m512i scale=m->type==4
          ?_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(m->sc+(gb*J+j)*16)))
          :_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(m->sc+(gb*J+j)*16)));
        if(m->type==4){
          int bsum4=(int)acts[b].bsums[2*j]+(int)acts[b].bsums[2*j+1];
          __m512i minv=_mm512_cvtepu8_epi32(_mm_loadu_si128(
            (const __m128i*)(m->mn+(gb*8+j)*16)));
          S=_mm512_add_epi32(S,_mm512_mullo_epi32(scale,acc));
          M=_mm512_add_epi32(M,_mm512_mullo_epi32(minv,_mm512_set1_epi32(bsum4)));
        } else {
          S=_mm512_add_epi32(S,_mm512_mullo_epi32(scale,
            _mm512_sub_epi32(acc,_mm512_set1_epi32(32*(int)acts[b].bsums[j]))));
        }
      }
      __m512 dvec=_mm512_loadu_ps(m->d+gb*16);
      __m512 term=m->type==4
        ?_mm512_mul_ps(_mm512_set1_ps(acts[b].d),
            _mm512_sub_ps(_mm512_mul_ps(dvec,_mm512_cvtepi32_ps(S)),
              _mm512_mul_ps(_mm512_loadu_ps(m->dmin+gb*16),_mm512_cvtepi32_ps(M))))
        :_mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(acts[b].d),dvec),
            _mm512_cvtepi32_ps(S));
      outv=_mm512_add_ps(outv,term);
    }
    _mm512_storeu_ps(out+g16*16,outv);
  }
}

/* R4x16: 4 row-groups interleaved per (block,gc); one broadcast
 * feeds 4 independent dpbusd chains. Per-row ops identical. */
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,fma")))
static void r4(Mat *m,const Q8k *acts,float *out){
  const int J=m->type==4?8:16, C=m->type==4?8:4;
  for(int g64=0;g64<m->rows/64;g64++){
    __m512 outv[4]={_mm512_setzero_ps(),_mm512_setzero_ps(),
                     _mm512_setzero_ps(),_mm512_setzero_ps()};
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g64*m->blocks+b;
      __m512i S[4],M[4];
      for(int s=0;s<4;s++){S[s]=_mm512_setzero_si512();M[s]=_mm512_setzero_si512();}
      for(int j=0;j<J;j++){
        __m512i acc[4]={_mm512_setzero_si512(),_mm512_setzero_si512(),
                         _mm512_setzero_si512(),_mm512_setzero_si512()};
        for(int chunk=0;chunk<C;chunk++){ int gc=j*C+chunk; int32_t ab4;
          memcpy(&ab4,acts[b].qs+gc*4,4);
          __m512i ab=_mm512_set1_epi32(ab4);
          const uint8_t *wp=m->w4+(gb*64+gc)*256;
          for(int s=0;s<4;s++)
            acc[s]=_mm512_dpbusd_epi32(acc[s],
              _mm512_loadu_si512(wp+s*64),ab); }
        for(int s=0;s<4;s++){
          __m512i scale=m->type==4
            ?_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(m->sc4+((gb*J+j)*4+s)*16)))
            :_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(m->sc4+((gb*J+j)*4+s)*16)));
          if(m->type==4){
            int bsum4=(int)acts[b].bsums[2*j]+(int)acts[b].bsums[2*j+1];
            __m512i minv=_mm512_cvtepu8_epi32(_mm_loadu_si128(
              (const __m128i*)(m->mn4+((gb*8+j)*4+s)*16)));
            S[s]=_mm512_add_epi32(S[s],_mm512_mullo_epi32(scale,acc[s]));
            M[s]=_mm512_add_epi32(M[s],_mm512_mullo_epi32(minv,_mm512_set1_epi32(bsum4)));
          } else {
            S[s]=_mm512_add_epi32(S[s],_mm512_mullo_epi32(scale,
              _mm512_sub_epi32(acc[s],_mm512_set1_epi32(32*(int)acts[b].bsums[j]))));
          }
        }
      }
      for(int s=0;s<4;s++){
        __m512 dvec=_mm512_loadu_ps(m->d4+(gb*4+s)*16);
        __m512 term=m->type==4
          ?_mm512_mul_ps(_mm512_set1_ps(acts[b].d),
              _mm512_sub_ps(_mm512_mul_ps(dvec,_mm512_cvtepi32_ps(S[s])),
                _mm512_mul_ps(_mm512_loadu_ps(m->dmin4+(gb*4+s)*16),_mm512_cvtepi32_ps(M[s]))))
          :_mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(acts[b].d),dvec),
              _mm512_cvtepi32_ps(S[s]));
        outv[s]=_mm512_add_ps(outv[s],term);
      }
    }
    for(int s=0;s<4;s++) _mm512_storeu_ps(out+(g64*4+s)*16,outv[s]);
  }
}

static double now_s(void){ struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec+ts.tv_nsec*1e-9; }
static int cmp_d(const void *a,const void *b){
  double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y); }

int main(void){
  struct {int type,rows,cols,reps;} shapes[]={
    {4,3072,1024,3000},{4,1024,3072,3000},{4,2048,1024,4500},
    {6,151936,1024,40}};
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
    shipped(m,acts,o1); r4(m,acts,o2);
    int exact=memcmp(o1,o2,rows*4)==0;
    printf("Q%d %dx%d exact=%d ",type,rows,cols,exact); fflush(stdout);
    if(!exact){ printf("BITWISE FAIL\n"); return 1; }
    /* paired interleaved AB/BA rounds, ratio r4/shipped speed */
    enum {ROUNDS=9}; double ratios[ROUNDS],tship[ROUNDS];
    for(int rd=0;rd<ROUNDS;rd++){
      double ta,tb;
      if(rd%2==0){ double t0=now_s();
          for(int i=0;i<reps;i++) shipped(m,acts,o1); ta=now_s()-t0;
          t0=now_s(); for(int i=0;i<reps;i++) r4(m,acts,o2); tb=now_s()-t0;
      } else { double t0=now_s();
          for(int i=0;i<reps;i++) r4(m,acts,o2); tb=now_s()-t0;
          t0=now_s(); for(int i=0;i<reps;i++) shipped(m,acts,o1); ta=now_s()-t0; }
      ratios[rd]=ta/tb; tship[rd]=ta/reps*1e6;
    }
    qsort(ratios,ROUNDS,8,cmp_d); qsort(tship,ROUNDS,8,cmp_d);
    printf("paired median ratio=%.4f [%.4f..%.4f] shipped_us=%.1f GB/s=%.2f\n",
      ratios[ROUNDS/2],ratios[0],ratios[ROUNDS-1],tship[ROUNDS/2],
      (double)rows*cols/(tship[ROUNDS/2]*1e-6)/1e9);
    free(m->w);free(m->w4);free(m->sc);free(m->sc4);free(m->mn);free(m->mn4);
    free(m->d);free(m->d4);free(m->dmin);free(m->dmin4);free(m);
    free(acts);free(o1);free(o2);
  }
  return 0;
}
