/* s757 spike: replicate matvec512_q8k op mix; A int8, B int7,
 * C int7 drop bsums corrections (wrong-math ceiling). */
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t rng = 0x123456789abcdefULL;
static uint32_t rnd(void){rng=rng*6364136223846793005ULL+1442695040888963407ULL;return rng>>33;}
static double gauss(void){double u=(rnd()+1.0)/4294967297.0,v=(rnd()+1.0)/4294967297.0;
  return sqrt(-2*log(u))*cos(6.283185307179586*v);}

typedef struct{float d;int8_t qs[256];int16_t bsums[16];} Q8K; /* pad ignored */
typedef struct{int type,rows,cols,blocks;uint8_t*w,*sc,*mn;float*d,*dmin;} Mat;

static void* xa(size_t n){return aligned_alloc(64,(n+63)&~(size_t)63);}

static Mat* make_mat(int type,int rows,int cols){
  Mat*m=calloc(1,sizeof*m);m->type=type;m->rows=rows;m->cols=cols;m->blocks=cols/256;
  int J=type==4?8:16;size_t gb=(size_t)(rows/16)*m->blocks;
  m->w=xa((size_t)rows*cols);m->sc=xa(gb*J*16);m->mn=type==4?xa(gb*8*16):NULL;
  m->d=xa(gb*16*4);m->dmin=type==4?xa(gb*16*4):NULL;
  for(size_t i=0;i<(size_t)rows*cols;i++)m->w[i]=rnd()%(type==4?16:64);
  for(size_t i=0;i<gb*J*16;i++)m->sc[i]=type==4?rnd()%64:(int8_t)(rnd()%17-8);
  if(m->mn)for(size_t i=0;i<gb*8*16;i++)m->mn[i]=rnd()%64;
  for(size_t i=0;i<gb*16;i++){m->d[i]=0.001f*(1+rnd()%100)/100;if(m->dmin)m->dmin[i]=m->d[i]*0.5f;}
  return m;
}
/* quantize acts like ggml Q8_K but level L (127 int8 / 63 int7) */
static void quant(const float*x,int cols,int L,Q8K*out){
  for(int b=0;b<cols/256;b++){
    float max=0,amax=0;
    for(int j=0;j<256;j++){float ax=fabsf(x[b*256+j]);if(ax>amax){amax=ax;max=x[b*256+j];}}
    if(amax==0){out[b].d=0;memset(out[b].qs,0,256);memset(out[b].bsums,0,32);continue;}
    float iscale=-(float)L/max;
    for(int j=0;j<256;j++){int v=lrintf(iscale*x[b*256+j]);if(v>L)v=L;if(v<-L)v=-L;out[b].qs[j]=v;}
    for(int j=0;j<16;j++){int s=0;for(int k=0;k<16;k++)s+=out[b].qs[j*16+k];out[b].bsums[j]=s;}
    out[b].d=1.0f/iscale;
  }
}
/* variant 0/1 full corrections, 2 drop corrections */
static void matvec(Mat*m,const Q8K*acts,float*out,int var){
  const int J=m->type==4?8:16,C=m->type==4?8:4;
  for(int g16=0;g16<m->rows/16;g16++){
    __m512 outv=_mm512_setzero_ps();
    for(int b=0;b<m->blocks;b++){
      size_t gb=(size_t)g16*m->blocks+b;
      __m512i S=_mm512_setzero_si512(),M=_mm512_setzero_si512();
      for(int j=0;j<J;j++){
        __m512i acc=_mm512_setzero_si512();
        for(int chunk=0;chunk<C;chunk++){
          int gc=j*C+chunk;int32_t ab4;memcpy(&ab4,acts[b].qs+gc*4,4);
          acc=_mm512_dpbusd_epi32(acc,_mm512_loadu_si512(m->w+(gb*64+gc)*64),
                                  _mm512_set1_epi32(ab4));
        }
        __m512i scale=m->type==4
          ?_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(m->sc+(gb*J+j)*16)))
          :_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(m->sc+(gb*J+j)*16)));
        if(m->type==4){
          S=_mm512_add_epi32(S,_mm512_mullo_epi32(scale,acc));
          if(var<2){
            int bsum4=acts[b].bsums[2*j]+acts[b].bsums[2*j+1];
            __m512i minv=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(m->mn+(gb*8+j)*16)));
            M=_mm512_add_epi32(M,_mm512_mullo_epi32(minv,_mm512_set1_epi32(bsum4)));
          }
        }else{
          __m512i a=var<2?_mm512_sub_epi32(acc,_mm512_set1_epi32(32*(int)acts[b].bsums[j])):acc;
          S=_mm512_add_epi32(S,_mm512_mullo_epi32(scale,a));
        }
      }
      __m512 dvec=_mm512_loadu_ps(m->d+gb*16);
      __m512 term=m->type==4
        ?_mm512_mul_ps(_mm512_set1_ps(acts[b].d),
            _mm512_sub_ps(_mm512_mul_ps(dvec,_mm512_cvtepi32_ps(S)),
                          _mm512_mul_ps(_mm512_loadu_ps(m->dmin+gb*16),_mm512_cvtepi32_ps(M))))
        :_mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(acts[b].d),dvec),_mm512_cvtepi32_ps(S));
      outv=_mm512_add_ps(outv,term);
    }
    _mm512_storeu_ps(out+g16*16,outv);
  }
}
/* scalar ref for variant's own math, one row */
static double ref_row(Mat*m,const Q8K*acts,int row,int var){
  int J=m->type==4?8:16,sub=m->type==4?32:16;double tot=0;
  int g16=row/16,lane=row%16;
  for(int b=0;b<m->blocks;b++){
    size_t gb=(size_t)g16*m->blocks+b;long S=0,M=0;
    for(int j=0;j<J;j++){
      long acc=0;
      for(int k=0;k<sub;k++){int gc=(j*sub+k)/4;
        acc+=(long)m->w[(gb*64+gc)*64+lane*4+(k%4)]*acts[b].qs[j*sub+k];}
      int scale=m->type==4?m->sc[(gb*J+j)*16+lane]:(int8_t)m->sc[(gb*J+j)*16+lane];
      if(m->type==4){S+=(long)scale*acc;
        if(var<2)M+=(long)m->mn[(gb*8+j)*16+lane]*(acts[b].bsums[2*j]+acts[b].bsums[2*j+1]);
      }else S+=(long)scale*(acc-(var<2?32L*acts[b].bsums[j]:0));
    }
    double d=m->d[gb*16+lane];
    tot+=m->type==4?acts[b].d*(d*S-m->dmin[gb*16+lane]*M):acts[b].d*d*S;
  }
  return tot;
}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
  return t.tv_sec+t.tv_nsec*1e-9;}

int main(void){
  struct{int type,rows,cols;} shapes[]={{4,4096,1024},{6,8192,1024}};
  for(int si=0;si<2;si++){
    Mat*m=make_mat(shapes[si].type,shapes[si].rows,shapes[si].cols);
    float*x=malloc(m->cols*4);
    for(int i=0;i<m->cols;i++)x[i]=gauss()*(i%97==0?8:1); /* outlier-ish */
    Q8K*a8=malloc(m->blocks*sizeof(Q8K)),*a7=malloc(m->blocks*sizeof(Q8K));
    quant(x,m->cols,127,a8);quant(x,m->cols,63,a7);
    float*out[3];for(int v=0;v<3;v++)out[v]=xa(m->rows*4);
    const Q8K*acts[3]={a8,a7,a7};
    for(int v=0;v<3;v++){
      matvec(m,acts[v],out[v],v);
      double worst=0;
      for(int r=0;r<m->rows;r+=997){double e=fabs(out[v][r]-ref_row(m,acts[v],r,v));
        if(e>worst)worst=e;}
      printf("Q%d var%d scalar-ref maxabs err %.3g\n",m->type,v,worst);
    }
    double num=0,den=0;int diff=0;
    for(int r=0;r<m->rows;r++){double d=out[1][r]-out[0][r];num+=d*d;den+=(double)out[0][r]*out[0][r];
      if(out[1][r]!=out[0][r])diff++;}
    printf("Q%d B-vs-A rows differing %d/%d relRMS %.4f\n",m->type,diff,m->rows,sqrt(num/den));
    /* paired interleaved timing, median of ratios */
    double ratios[2][15];
    for(int rep=0;rep<15;rep++){
      double t[3];
      for(int v=0;v<3;v++){int vv=(v+rep)%3;double s=now();
        for(int it=0;it<200;it++)matvec(m,acts[vv],out[vv],vv);
        t[vv]=now()-s;}
      ratios[0][rep]=t[0]/t[1];ratios[1][rep]=t[0]/t[2];
    }
    for(int k=0;k<2;k++){ /* median */
      for(int i=0;i<15;i++)for(int j=i+1;j<15;j++)
        if(ratios[k][j]<ratios[k][i]){double tmp=ratios[k][i];ratios[k][i]=ratios[k][j];ratios[k][j]=tmp;}
      printf("Q%d %s/A paired median %.4f range %.4f..%.4f [VM t1]\n",
             m->type,k?"C(drop-corr)":"B(int7)",ratios[k][7],ratios[k][0],ratios[k][14]);
    }
  }
  /* quality: act quant rel RMS, 3 distributions */
  const char*names[]={"gauss","laplace","outlier-mix"};
  for(int dist=0;dist<3;dist++){
    double e8=0,e7=0,den=0;
    for(int blk=0;blk<4000;blk++){
      float x[256];
      for(int i=0;i<256;i++){
        if(dist==0)x[i]=gauss();
        else if(dist==1){double u=(rnd()+1.0)/4294967297.0-0.5;x[i]=-copysign(log(1-2*fabs(u)),u);}
        else x[i]=gauss()*(rnd()%100<2?10:1);
      }
      Q8K q8,q7;quant(x,256,127,&q8);quant(x,256,63,&q7);
      for(int i=0;i<256;i++){double d8=q8.d*q8.qs[i]-x[i],d7=q7.d*q7.qs[i]-x[i];
        e8+=d8*d8;e7+=d7*d7;den+=(double)x[i]*x[i];}
    }
    printf("quality %s int8 relRMS %.5f int7 %.5f ratio %.3f\n",
           names[dist],sqrt(e8/den),sqrt(e7/den),sqrt(e7/e8));
  }
  return 0;
}
