/* s317 bench harness: row-lane baseline + oracle extracted from
 * perf-verify-vnni/verify_vnni.c (s232, itself s200), single-token
 * adaptation; foreign side via vnni_decode.h only. */
#define _GNU_SOURCE
#include "vnni_decode.h"
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now_s(void){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
static void *xalloc(size_t n){void*p=aligned_alloc(64,(n+63)&~(size_t)63);if(!p){perror("alloc");exit(1);}return p;}
static void loadavg(char*buf,size_t n){FILE*f=fopen("/proc/loadavg","r");if(f){if(!fgets(buf,n,f))buf[0]=0;fclose(f);}else buf[0]=0;char*nl=strchr(buf,'\n');if(nl)*nl=0;}
typedef struct{int8_t qs[256];int16_t bsums[16];float d;} Q8K;
static Q8K acts[12];
static int bsum4[12][8],bsum6[12][16];
typedef struct{
  int type,rows,cols,blocks,count; const char *name; uint64_t seed;
  long long elem; size_t bytes_rl;
  float *out,*ref;
  uint8_t *rl_u,*rl_sc,*rl_mn; float *rl_d,*rl_dmin;
} Mat;
typedef struct{uint64_t s,buf;int bits;} BitGen;
static uint64_t bg_next(BitGen*g){uint64_t x=g->s;x^=x>>12;x^=x<<25;x^=x>>27;g->s=x;return x*0x2545F4914F6CDD1DULL;}
static uint32_t bg_get(BitGen*g,int n){
  if(g->bits<n){g->buf=bg_next(g);g->bits=64;}
  uint32_t v=(uint32_t)(g->buf&((1ULL<<n)-1));g->buf>>=n;g->bits-=n;return v;
}
// source chunk: u[nr][cols] (Q4 0..15, Q6 c+32 0..63),
// sc[nr][blocks][16], mn[nr][blocks][8] (Q4), d/dmin[nr][blocks]
typedef struct{uint8_t*u,*sc,*mn;float*d,*dmin;} Src;
static void gen_chunk(const Mat*m,int nr,BitGen*g,Src*src){
  int J=m->type==4?8:16;
  for(int lr=0;lr<nr;lr++)for(int b=0;b<m->blocks;b++){
    uint8_t*u=src->u+((size_t)lr*m->cols+b*256);
    if(m->type==4)for(int k=0;k<256;k++)u[k]=(uint8_t)bg_get(g,4);
    else for(int k=0;k<256;k++)u[k]=(uint8_t)bg_get(g,6);
    uint8_t*sc=src->sc+((size_t)lr*m->blocks+b)*16;
    for(int j=0;j<J;j++)sc[j]=(uint8_t)bg_get(g,6); // Q4 0..63; Q6 bits of -32..31
    if(m->type==4){
      uint8_t*mn=src->mn+((size_t)lr*m->blocks+b)*8;
      for(int j=0;j<8;j++)mn[j]=(uint8_t)bg_get(g,6);
    }
    src->d[(size_t)lr*m->blocks+b]=0.001f+bg_get(g,10)*1e-6f;
    if(m->type==4)src->dmin[(size_t)lr*m->blocks+b]=0.0005f+bg_get(g,10)*5e-7f;
  }
}
#define CHUNK 4096
static Src src_alloc(const Mat*m,int nr){
  Src s;s.u=xalloc((size_t)nr*m->cols);s.sc=xalloc((size_t)nr*m->blocks*16);
  s.mn=m->type==4?xalloc((size_t)nr*m->blocks*8):NULL;
  s.d=xalloc((size_t)nr*m->blocks*4);s.dmin=m->type==4?xalloc((size_t)nr*m->blocks*4):NULL;
  return s;
}
static void src_free(Src*s){free(s->u);free(s->sc);free(s->mn);free(s->d);free(s->dmin);}
static void build_rl(Mat*m){
  int blocks=m->blocks;
  if(m->type==4){
    int groups=m->rows/64; size_t gb=(size_t)groups*blocks;
    m->rl_u=xalloc(gb*256*32);m->rl_sc=xalloc(gb*8*64);m->rl_mn=xalloc(gb*8*64);
    m->rl_d=xalloc(gb*64*4);m->rl_dmin=xalloc(gb*64*4);
    m->bytes_rl=gb*(256*32+8*64*2+64*8);
  }else{
    int groups=m->rows/32; size_t gb=(size_t)groups*blocks;
    m->rl_u=xalloc(gb*256*32);m->rl_sc=xalloc(gb*16*32);
    m->rl_d=xalloc(gb*32*4);
    m->bytes_rl=gb*(256*32+16*32+32*4);
  }
  BitGen g={m->seed,0,0};
  for(int r0=0;r0<m->rows;r0+=CHUNK){
    int nr=m->rows-r0<CHUNK?m->rows-r0:CHUNK;
    Src src=src_alloc(m,nr);gen_chunk(m,nr,&g,&src);
    if(m->type==4){
      for(int g64=r0/64;g64<(r0+nr)/64;g64++)for(int b=0;b<blocks;b++){
        size_t gb=(size_t)g64*blocks+b;
        for(int j=0;j<8;j++)for(int k=0;k<32;k++)for(int p=0;p<32;p++){
          int re=g64*64+2*p-r0,ro=re+1,kk=b*256+j*32+k;
          m->rl_u[(gb*256+j*32+k)*32+p]=(uint8_t)(src.u[(size_t)re*m->cols+kk]|(src.u[(size_t)ro*m->cols+kk]<<4));
        }
        for(int j=0;j<8;j++)for(int ml=0;ml<64;ml++){
          int row=g64*64+(ml>=32?2*(ml-32)+1:2*ml)-r0;
          m->rl_sc[(gb*8+j)*64+ml]=src.sc[((size_t)row*blocks+b)*16+j];
          m->rl_mn[(gb*8+j)*64+ml]=src.mn[((size_t)row*blocks+b)*8+j];
        }
        for(int ml=0;ml<64;ml++){
          int row=g64*64+(ml>=32?2*(ml-32)+1:2*ml)-r0;
          m->rl_d[gb*64+ml]=src.d[(size_t)row*blocks+b];
          m->rl_dmin[gb*64+ml]=src.dmin[(size_t)row*blocks+b];
        }
      }
    }else{
      for(int g32=r0/32;g32<(r0+nr)/32;g32++)for(int b=0;b<blocks;b++){
        size_t gb=(size_t)g32*blocks+b;
        for(int j=0;j<16;j++)for(int k=0;k<16;k++)for(int lane=0;lane<32;lane++){
          int row=g32*32+lane-r0;
          m->rl_u[(gb*256+j*16+k)*32+lane]=(uint8_t)(src.u[(size_t)row*m->cols+b*256+j*16+k]-32);
        }
        for(int j=0;j<16;j++)for(int lane=0;lane<32;lane++){
          int row=g32*32+lane-r0;
          m->rl_sc[(gb*16+j)*32+lane]=src.sc[((size_t)row*blocks+b)*16+j];
        }
        for(int lane=0;lane<32;lane++){
          int row=g32*32+lane-r0;
          m->rl_d[gb*32+lane]=src.d[(size_t)row*blocks+b];
        }
      }
    }
    src_free(&src);
  }
}
static void free_rl(Mat*m){free(m->rl_u);free(m->rl_sc);free(m->rl_mn);free(m->rl_d);free(m->rl_dmin);
  m->rl_u=m->rl_sc=m->rl_mn=NULL;m->rl_d=m->rl_dmin=NULL;}

__attribute__((target("avx2,fma"))) static inline __m256i widen_lo(__m256i v){return _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v));}
__attribute__((target("avx2,fma"))) static inline __m256i widen_hi(__m256i v){return _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v,1));}

__attribute__((target("avx2,fma"))) static void run_rl_q4(const Mat*m){
  const __m256i mask=_mm256_set1_epi8(0x0f);
  int groups=m->rows/64;
  for(int g=0;g<groups;g++){
    __m256 oe[4],oo[4];
    for(int q=0;q<4;q++){oe[q]=_mm256_setzero_ps();oo[q]=_mm256_setzero_ps();}
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g*m->blocks+b;
      __m256i se[4],so[4],me[4],mo[4];
      for(int q=0;q<4;q++){se[q]=so[q]=me[q]=mo[q]=_mm256_setzero_si256();}
      for(int j=0;j<8;j++){
        __m256i ae[2],be[2],ao[2],bo[2];
        for(int h=0;h<2;h++){ae[h]=be[h]=ao[h]=bo[h]=_mm256_setzero_si256();}
        for(int k=0;k<32;k++){
          __m256i bytes=_mm256_loadu_si256((const __m256i*)(m->rl_u+(gb*256+j*32+k)*32));
          __m256i lo=_mm256_and_si256(bytes,mask);
          __m256i hi=_mm256_and_si256(_mm256_srli_epi16(bytes,4),mask);
          __m256i ue[2]={_mm256_cvtepu8_epi16(_mm256_castsi256_si128(lo)),
                         _mm256_cvtepu8_epi16(_mm256_extracti128_si256(lo,1))};
          __m256i uo[2]={_mm256_cvtepu8_epi16(_mm256_castsi256_si128(hi)),
                         _mm256_cvtepu8_epi16(_mm256_extracti128_si256(hi,1))};
          __m256i q=_mm256_set1_epi16(acts[b].qs[j*32+k]);
          if(k<16)for(int h=0;h<2;h++){
            ae[h]=_mm256_add_epi16(ae[h],_mm256_mullo_epi16(ue[h],q));
            ao[h]=_mm256_add_epi16(ao[h],_mm256_mullo_epi16(uo[h],q));
          }else for(int h=0;h<2;h++){
            be[h]=_mm256_add_epi16(be[h],_mm256_mullo_epi16(ue[h],q));
            bo[h]=_mm256_add_epi16(bo[h],_mm256_mullo_epi16(uo[h],q));
          }
        }
        const uint8_t*sc=m->rl_sc+(gb*8+j)*64,*mn=m->rl_mn+(gb*8+j)*64;
        __m256i sce[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)sc)),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sc+16)))};
        __m256i sco[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sc+32))),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(sc+48)))};
        __m256i mne[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)mn)),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(mn+16)))};
        __m256i mno[2]={_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(mn+32))),
                        _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(mn+48)))};
        __m256i bs=_mm256_set1_epi32(bsum4[b][j]);
        for(int h=0;h<2;h++){
          __m256i sum_e[2]={_mm256_add_epi32(widen_lo(ae[h]),widen_lo(be[h])),
                            _mm256_add_epi32(widen_hi(ae[h]),widen_hi(be[h]))};
          __m256i sum_o[2]={_mm256_add_epi32(widen_lo(ao[h]),widen_lo(bo[h])),
                            _mm256_add_epi32(widen_hi(ao[h]),widen_hi(bo[h]))};
          __m256i sc_e[2]={widen_lo(sce[h]),widen_hi(sce[h])};
          __m256i sc_o[2]={widen_lo(sco[h]),widen_hi(sco[h])};
          __m256i mn_e[2]={widen_lo(mne[h]),widen_hi(mne[h])};
          __m256i mn_o[2]={widen_lo(mno[h]),widen_hi(mno[h])};
          for(int qq=0;qq<2;qq++){int q=h*2+qq;
            se[q]=_mm256_add_epi32(se[q],_mm256_mullo_epi32(sum_e[qq],sc_e[qq]));
            so[q]=_mm256_add_epi32(so[q],_mm256_mullo_epi32(sum_o[qq],sc_o[qq]));
            me[q]=_mm256_add_epi32(me[q],_mm256_mullo_epi32(mn_e[qq],bs));
            mo[q]=_mm256_add_epi32(mo[q],_mm256_mullo_epi32(mn_o[qq],bs));
          }
        }
      }
      const float*dp=m->rl_d+gb*64,*dmp=m->rl_dmin+gb*64;
      __m256 ad=_mm256_set1_ps(acts[b].d);
      for(int q=0;q<4;q++){
        __m256 de=_mm256_loadu_ps(dp+q*8),doe=_mm256_loadu_ps(dp+32+q*8);
        __m256 dme=_mm256_loadu_ps(dmp+q*8),dmo=_mm256_loadu_ps(dmp+32+q*8);
        oe[q]=_mm256_add_ps(oe[q],_mm256_mul_ps(ad,_mm256_sub_ps(
          _mm256_mul_ps(de,_mm256_cvtepi32_ps(se[q])),
          _mm256_mul_ps(dme,_mm256_cvtepi32_ps(me[q])))));
        oo[q]=_mm256_add_ps(oo[q],_mm256_mul_ps(ad,_mm256_sub_ps(
          _mm256_mul_ps(doe,_mm256_cvtepi32_ps(so[q])),
          _mm256_mul_ps(dmo,_mm256_cvtepi32_ps(mo[q])))));
      }
    }
    float ev[32],ov[32];
    for(int q=0;q<4;q++){_mm256_storeu_ps(ev+q*8,oe[q]);_mm256_storeu_ps(ov+q*8,oo[q]);}
    float*out=m->out+g*64;
    for(int p=0;p<32;p++){out[2*p]=ev[p];out[2*p+1]=ov[p];}
  }
}

__attribute__((target("avx2,fma"))) static void run_rl_q6(const Mat*m){
  int groups=m->rows/32;
  for(int g=0;g<groups;g++){
    __m256 out[4];
    for(int q=0;q<4;q++)out[q]=_mm256_setzero_ps();
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g*m->blocks+b;
      __m256i tt[4];
      for(int q=0;q<4;q++)tt[q]=_mm256_setzero_si256();
      for(int j=0;j<16;j++){
        __m256i a[2],bb[2];
        for(int h=0;h<2;h++){a[h]=bb[h]=_mm256_setzero_si256();}
        for(int k=0;k<16;k++){
          const int8_t*cp=(const int8_t*)(m->rl_u+(gb*256+j*16+k)*32);
          __m256i c[2]={_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)cp)),
                        _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(cp+16)))};
          __m256i q=_mm256_set1_epi16(acts[b].qs[j*16+k]);
          if(k<8)for(int h=0;h<2;h++)a[h]=_mm256_add_epi16(a[h],_mm256_mullo_epi16(c[h],q));
          else for(int h=0;h<2;h++)bb[h]=_mm256_add_epi16(bb[h],_mm256_mullo_epi16(c[h],q));
        }
        const int8_t*sc=(const int8_t*)(m->rl_sc+(gb*16+j)*32);
        __m256i s[2]={_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)sc)),
                      _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(sc+16)))};
        for(int h=0;h<2;h++){
          __m256i sum[2]={_mm256_add_epi32(widen_lo(a[h]),widen_lo(bb[h])),
                          _mm256_add_epi32(widen_hi(a[h]),widen_hi(bb[h]))};
          __m256i scq[2]={widen_lo(s[h]),widen_hi(s[h])};
          for(int qq=0;qq<2;qq++){int q=h*2+qq;
            tt[q]=_mm256_add_epi32(tt[q],_mm256_mullo_epi32(sum[qq],scq[qq]));
          }
        }
      }
      const float*dp=m->rl_d+gb*32;
      __m256 ad=_mm256_set1_ps(acts[b].d);
      for(int q=0;q<4;q++)
        out[q]=_mm256_add_ps(out[q],_mm256_mul_ps(ad,
          _mm256_mul_ps(_mm256_loadu_ps(dp+q*8),_mm256_cvtepi32_ps(tt[q]))));
    }
    float*outp=m->out+g*32;
    for(int q=0;q<4;q++)_mm256_storeu_ps(outp+q*8,out[q]);
  }
}
static void run_rl(const Mat*m){if(m->type==4)run_rl_q4(m);else run_rl_q6(m);}
static float oracle(const Mat*m,const Src*src,int row){
  float out=0;
  for(int b=0;b<m->blocks;b++){
    const uint8_t*u=src->u+(size_t)row*m->cols+b*256;
    const uint8_t*sc=src->sc+((size_t)row*m->blocks+b)*16;
    if(m->type==4){
      const uint8_t*mn=src->mn+((size_t)row*m->blocks+b)*8;
      int32_t S=0,M=0;
      for(int j=0;j<8;j++){
        int32_t acc=0;
        for(int k=0;k<32;k++)acc+=u[j*32+k]*acts[b].qs[j*32+k];
        S+=acc*sc[j]; M+=(int32_t)mn[j]*bsum4[b][j];
      }
      out+=acts[b].d*(src->d[(size_t)row*m->blocks+b]*(float)S
                        -src->dmin[(size_t)row*m->blocks+b]*(float)M);
    }else{
      int32_t T=0;
      for(int j=0;j<16;j++){
        int32_t acc=0;
        for(int k=0;k<16;k++)acc+=(u[j*16+k]-32)*acts[b].qs[j*16+k];
        T+=acc*(int8_t)sc[j];
      }
      out+=acts[b].d*(src->d[(size_t)row*m->blocks+b]*(float)T);
    }
  }
  return out;
}

static int cmp_d(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return x<y?-1:x>y?1:0;}
static void init_acts(void){
  uint64_t rs=0x2325eed1234567ULL;
  for(int b=0;b<12;b++){
    for(int k=0;k<256;k++){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;acts[b].qs[k]=(int8_t)((int)((rs>>32)%255)-127);}
    for(int j=0;j<16;j++){int s=0;for(int k=0;k<16;k++)s+=acts[b].qs[j*16+k];acts[b].bsums[j]=s;bsum6[b][j]=s;}
    for(int j=0;j<8;j++)bsum4[b][j]=acts[b].bsums[2*j]+acts[b].bsums[2*j+1];
    acts[b].d=0.01f+((rs>>32)&1023)*1e-5f;
  }
}
/* foreign handle from same deterministic source as build_rl */
static VnniMat *foreign_of(Mat*m){
  Src src=src_alloc(m,m->rows);BitGen g={m->seed,0,0};gen_chunk(m,m->rows,&g,&src);
  VnniMat *v=vnni_mat_create(m->type,m->rows,m->cols,src.u,src.sc,src.mn,src.d,src.dmin);
  src_free(&src);return v;
}
static int foreign_run(VnniMat*v,Mat*m,float*out){
  int8_t qs[3072];float ad[12];
  for(int b=0;b<m->blocks;b++){memcpy(qs+b*256,acts[b].qs,256);ad[b]=acts[b].d;}
  return vnni_matvec(v,qs,ad,out);
}
int main(int argc,char**argv){
  int rounds=argc>1?atoi(argv[1]):9;
  int exact_only=argc>2&&!strcmp(argv[2],"--exact-only");
  if(rounds<1||rounds>16){fprintf(stderr,"rounds 1..16\n");return 2;}
  if(!vnni_decode_supported()){printf("SKIP: AVX512-VNNI unsupported on this CPU\n");return 0;}
  char la[128];loadavg(la,sizeof la);
  printf("s317 foreign vnni decode [VM t1] loadavg_start=%s rounds=%d\n",la,rounds);
  init_acts();
  /* boundary rejects */
  {
    uint8_t u[16*256]={0},sc[16*16]={0},mn[16*8]={0};float d[16]={1},dm[16]={1};
    int bad=0;
    if(vnni_mat_create(5,16,256,u,sc,mn,d,dm))bad++;
    if(vnni_mat_create(4,15,256,u,sc,mn,d,dm))bad++;
    if(vnni_mat_create(4,16,128,u,sc,mn,d,dm))bad++;
    u[0]=16; if(vnni_mat_create(4,16,256,u,sc,mn,d,dm))bad++; u[0]=0;
    d[0]=NAN; if(vnni_mat_create(4,16,256,u,sc,mn,d,dm))bad++; d[0]=1;
    VnniMat*v=vnni_mat_create(4,16,256,u,sc,mn,d,dm);
    if(!v)bad++;
    else{int8_t qs[256]={0};float ad[1]={NAN},out[16];
      if(vnni_matvec(v,qs,ad,out)!=-1)bad++;
      ad[0]=1; if(vnni_matvec(v,qs,ad,out)!=0)bad++;
      vnni_mat_free(v);}
    printf("boundary rejects bad=%d\n",bad); if(bad)return 1;
  }
  /* oracle exactness, small mats */
  {
    long bad=0;
    struct{int type,rows,cols;uint64_t seed;} sm[2]={{4,128,512,0x2320001ULL},{6,64,512,0x2320002ULL}};
    for(int i=0;i<2;i++){
      Mat m;memset(&m,0,sizeof m);
      m.type=sm[i].type;m.rows=sm[i].rows;m.cols=sm[i].cols;m.blocks=m.cols/256;m.seed=sm[i].seed;
      m.out=xalloc((size_t)m.rows*4);
      Src src=src_alloc(&m,m.rows);BitGen g={m.seed,0,0};gen_chunk(&m,m.rows,&g,&src);
      VnniMat*v=vnni_mat_create(m.type,m.rows,m.cols,src.u,src.sc,src.mn,src.d,src.dmin);
      if(!v||foreign_run(v,&m,m.out)){printf("foreign create/run failed\n");return 1;}
      for(int r=0;r<m.rows;r++){float o=oracle(&m,&src,r);if(memcmp(&o,&m.out[r],4))bad++;}
      src_free(&src);vnni_mat_free(v);free(m.out);
    }
    printf("oracle bad=%ld (Q4 128x512 + Q6 64x512 bitwise)\n",bad); if(bad)return 1;
  }
  if(exact_only){printf("exact-only OK\n");return 0;}
  /* aggregate, sharded halves, paired interleaved */
  struct{int type,rows,cols,count;const char*name;} defs[]={
    {4,2048,1024,28,"q"},{4,1024,1024,28,"k"},
    {4,1024,1024,14,"v_q4"},{6,1024,1024,14,"v_q6"},
    {4,1024,2048,28,"wo"},{4,3072,1024,28,"gate"},{4,3072,1024,28,"up"},
    {4,1024,3072,14,"down_q4"},{6,1024,3072,14,"down_q6"},
    {6,151936,1024,1,"logits"}};
  double t_rl[16]={0},t_vn[16]={0};
  long long elem=0;size_t bytes_rl=0,bytes_vn=0;
  for(int shard=0;shard<2;shard++){
    Mat ms[10];VnniMat*vs[10];int n=0;
    for(unsigned i=0;i<sizeof defs/sizeof defs[0];i++){
      Mat*m=&ms[n];memset(m,0,sizeof *m);
      m->type=defs[i].type;m->rows=defs[i].rows;m->cols=defs[i].cols;
      m->blocks=m->cols/256;m->name=defs[i].name;m->count=defs[i].count;
      m->seed=0x2321000ULL+i*0x9E3779B97F4A7C15ULL;
      if(m->count==1){m->rows/=2;m->seed^=0x5A17ULL+shard;}else m->count/=2;
      m->elem=(long long)m->rows*m->cols;
      m->out=xalloc((size_t)m->rows*4);m->ref=xalloc((size_t)m->rows*4);
      build_rl(m);vs[n]=foreign_of(m);
      if(!vs[n]){printf("foreign create failed %s\n",m->name);return 1;}
      elem+=m->elem*m->count;bytes_rl+=m->bytes_rl*m->count;
      bytes_vn+=vnni_mat_bytes(vs[n])*m->count;
      run_rl(m);memcpy(m->ref,m->out,(size_t)m->rows*4);
      memset(m->out,0xA5,(size_t)m->rows*4);
      if(foreign_run(vs[n],m,m->out)||memcmp(m->out,m->ref,(size_t)m->rows*4)){
        printf("aggregate mismatch %s shard%d\n",m->name,shard);return 1;}
      n++;
    }
    printf("shard%d aggregate bitwise OK (%d mats)\n",shard,n);
    for(int r=0;r<rounds;r++){
      for(int side=0;side<2;side++){
        int vn=(side+r)%2;
        double t0=now_s();
        for(int i=0;i<n;i++)for(int c=0;c<ms[i].count;c++)
          if(vn)foreign_run(vs[i],&ms[i],ms[i].out);else run_rl(&ms[i]);
        if(vn)t_vn[r]+=now_s()-t0;else t_rl[r]+=now_s()-t0;
      }
    }
    for(int i=0;i<n;i++){free_rl(&ms[i]);vnni_mat_free(vs[i]);free(ms[i].out);free(ms[i].ref);}
  }
  double cs[16],trl[16],tvn[16];
  for(int r=0;r<rounds;r++){cs[r]=t_vn[r]/t_rl[r];trl[r]=t_rl[r];tvn[r]=t_vn[r];
    printf("round %d rowlane=%.2fms foreign=%.2fms c=%.3f\n",r,t_rl[r]*1e3,t_vn[r]*1e3,cs[r]);}
  qsort(cs,rounds,8,cmp_d);qsort(trl,rounds,8,cmp_d);qsort(tvn,rounds,8,cmp_d);
  printf("summary [VM t1] elem=%lld bytes_rl=%.1fMB bytes_vn=%.1fMB ratio=%.3f\n",
    elem,bytes_rl/1e6,bytes_vn/1e6,(double)bytes_vn/bytes_rl);
  printf("rowlane med=%.2fms foreign med=%.2fms c_matvec med=%.3f [%.3f..%.3f] foreign GB/s=%.1f\n",
    trl[rounds/2]*1e3,tvn[rounds/2]*1e3,cs[rounds/2],cs[0],cs[rounds-1],
    (double)bytes_vn/tvn[rounds/2]/1e9);
  loadavg(la,sizeof la);printf("loadavg_end=%s\n",la);
  return 0;
}
