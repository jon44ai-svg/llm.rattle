// s784 synthetic decode-attn: per-head (shipped group>2) vs pair-blocked
// GQA reuse. AVX-512 f32x16, 4-acc dot, 8-acc weighted-V, no FMA,
// per-head arithmetic identical; outputs asserted bitwise equal.
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define D 128
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static float *Q,*K,*V,*O1,*O2,*SC,*PR,*SCB,*PRB;
static int NKV,CTX,GROUP;
static void head(int j,float*out){
  int kv=j/GROUP; const float*kb=K+(size_t)kv*CTX*D; const float*vb=V+(size_t)kv*CTX*D;
  __m512 q0=_mm512_loadu_ps(Q+j*D),q1=_mm512_loadu_ps(Q+j*D+16),q2=_mm512_loadu_ps(Q+j*D+32),q3=_mm512_loadu_ps(Q+j*D+48),
         q4=_mm512_loadu_ps(Q+j*D+64),q5=_mm512_loadu_ps(Q+j*D+80),q6=_mm512_loadu_ps(Q+j*D+96),q7=_mm512_loadu_ps(Q+j*D+112);
  float mx=-1e6f;
  for(int s=0;s<CTX;s++){const float*k=kb+(size_t)s*D;
    __m512 a0=_mm512_mul_ps(_mm512_loadu_ps(k),q0); a0=_mm512_add_ps(a0,_mm512_mul_ps(_mm512_loadu_ps(k+16),q1));
    __m512 a1=_mm512_mul_ps(_mm512_loadu_ps(k+32),q2); a1=_mm512_add_ps(a1,_mm512_mul_ps(_mm512_loadu_ps(k+48),q3));
    __m512 a2=_mm512_mul_ps(_mm512_loadu_ps(k+64),q4); a2=_mm512_add_ps(a2,_mm512_mul_ps(_mm512_loadu_ps(k+80),q5));
    __m512 a3=_mm512_mul_ps(_mm512_loadu_ps(k+96),q6); a3=_mm512_add_ps(a3,_mm512_mul_ps(_mm512_loadu_ps(k+112),q7));
    SC[s]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0,a1),_mm512_add_ps(a2,a3)))*0.08838835f;
    if(SC[s]>mx)mx=SC[s];}
  float den=0; for(int s=0;s<CTX;s++){PR[s]=expf(SC[s]-mx);den+=PR[s];}
  for(int s=0;s<CTX;s++)PR[s]/=den;
  __m512 o0=_mm512_setzero_ps(),o1=o0,o2=o0,o3=o0,o4=o0,o5=o0,o6=o0,o7=o0;
  for(int s=0;s<CTX;s++){const float*v=vb+(size_t)s*D;__m512 p=_mm512_set1_ps(PR[s]);
    o0=_mm512_add_ps(o0,_mm512_mul_ps(_mm512_loadu_ps(v),p));o1=_mm512_add_ps(o1,_mm512_mul_ps(_mm512_loadu_ps(v+16),p));
    o2=_mm512_add_ps(o2,_mm512_mul_ps(_mm512_loadu_ps(v+32),p));o3=_mm512_add_ps(o3,_mm512_mul_ps(_mm512_loadu_ps(v+48),p));
    o4=_mm512_add_ps(o4,_mm512_mul_ps(_mm512_loadu_ps(v+64),p));o5=_mm512_add_ps(o5,_mm512_mul_ps(_mm512_loadu_ps(v+80),p));
    o6=_mm512_add_ps(o6,_mm512_mul_ps(_mm512_loadu_ps(v+96),p));o7=_mm512_add_ps(o7,_mm512_mul_ps(_mm512_loadu_ps(v+112),p));}
  _mm512_storeu_ps(out,o0);_mm512_storeu_ps(out+16,o1);_mm512_storeu_ps(out+32,o2);_mm512_storeu_ps(out+48,o3);
  _mm512_storeu_ps(out+64,o4);_mm512_storeu_ps(out+80,o5);_mm512_storeu_ps(out+96,o6);_mm512_storeu_ps(out+112,o7);
}
static void pair(int ja,int jb,float*out){
  int kv=ja/GROUP; const float*kb=K+(size_t)kv*CTX*D; const float*vb=V+(size_t)kv*CTX*D;
  __m512 q[8],r[8]; for(int i=0;i<8;i++){q[i]=_mm512_loadu_ps(Q+ja*D+i*16);r[i]=_mm512_loadu_ps(Q+jb*D+i*16);}
  float mx=-1e6f,mxb=-1e6f;
  for(int s=0;s<CTX;s++){const float*k=kb+(size_t)s*D;__m512 a[4],b[4];
    for(int i=0;i<4;i++){__m512 k0=_mm512_loadu_ps(k+i*32),k1=_mm512_loadu_ps(k+i*32+16);
      a[i]=_mm512_add_ps(_mm512_mul_ps(k0,q[2*i]),_mm512_mul_ps(k1,q[2*i+1]));
      b[i]=_mm512_add_ps(_mm512_mul_ps(k0,r[2*i]),_mm512_mul_ps(k1,r[2*i+1]));}
    SC[s]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0],a[1]),_mm512_add_ps(a[2],a[3])))*0.08838835f;
    SCB[s]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(b[0],b[1]),_mm512_add_ps(b[2],b[3])))*0.08838835f;
    if(SC[s]>mx)mx=SC[s]; if(SCB[s]>mxb)mxb=SCB[s];}
  float den=0,denb=0; for(int s=0;s<CTX;s++){PR[s]=expf(SC[s]-mx);den+=PR[s];PRB[s]=expf(SCB[s]-mxb);denb+=PRB[s];}
  __m512 o[8],w[8]; for(int i=0;i<8;i++)o[i]=w[i]=_mm512_setzero_ps();
  for(int s=0;s<CTX;s++){const float*v=vb+(size_t)s*D;__m512 pa=_mm512_set1_ps(PR[s]/den),pb=_mm512_set1_ps(PRB[s]/denb);
    for(int i=0;i<8;i++){__m512 vv=_mm512_loadu_ps(v+i*16);
      o[i]=_mm512_add_ps(o[i],_mm512_mul_ps(vv,pa));w[i]=_mm512_add_ps(w[i],_mm512_mul_ps(vv,pb));}}
  for(int i=0;i<8;i++){_mm512_storeu_ps(out+ja*D+i*16,o[i]);_mm512_storeu_ps(out+jb*D+i*16,w[i]);}
}
static void run_perhead(){for(int j=0;j<NKV*GROUP;j++)head(j,O1+j*D);}
static void run_pair(){for(int kv=0;kv<NKV;kv++)for(int p=0;p<GROUP;p+=2){
  int ja=kv*GROUP+p, jb=p+1<GROUP?ja+1:ja; pair(ja,jb,O2);}}
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
int main(int argc,char**argv){
  GROUP=atoi(argv[1]);CTX=atoi(argv[2]);NKV=8;
  int nq=NKV*GROUP; size_t kvn=(size_t)NKV*CTX*D;
  Q=malloc(nq*D*4);K=malloc(kvn*4);V=malloc(kvn*4);O1=malloc(nq*D*4);O2=malloc(nq*D*4);
  SC=malloc(CTX*4);PR=malloc(CTX*4);SCB=malloc(CTX*4);PRB=malloc(CTX*4);
  srand(784); for(size_t i=0;i<kvn;i++){K[i]=(rand()%2000-1000)*0.001f;V[i]=(rand()%2000-1000)*0.001f;}
  for(int i=0;i<nq*D;i++)Q[i]=(rand()%2000-1000)*0.01f;
  run_perhead();run_pair();
  if(memcmp(O1,O2,nq*D*4)){printf("BITWISE MISMATCH\n");return 1;}
  int iters=CTX>=2048?60:CTX>=512?240:1500;
  double ratios[9];
  for(int rd=0;rd<9;rd++){double t[2];
    for(int arm=0;arm<2;arm++){int which=(rd%2)?1-arm:arm;double s=now();
      for(int i=0;i<iters;i++) which?run_pair():run_perhead();
      t[which]=now()-s;}
    ratios[rd]=t[0]/t[1];printf("round %d perhead %.4fs pair %.4fs ratio %.4f\n",rd,t[0],t[1],ratios[rd]);}
  qsort(ratios,9,8,cmp);
  printf("RESULT group%d ctx%d nkv8 bitwise=exact median_ratio=%.4f min=%.4f max=%.4f\n",GROUP,CTX,ratios[4],ratios[0],ratios[8]);
  return 0;}
