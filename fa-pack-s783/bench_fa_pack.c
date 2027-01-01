// s783 FA pack/reorder spike: A rat pair decode vs B tile-packed
// chunk-major KV + block-interleaved loops vs C same reorder unpacked.
// nq16/nkv8/d128/group2, AVX-512, 4-acc dot, 8-acc V, mul/add (no FMA),
// expf softmax, probs pre-normalized. Per-head arithmetic order identical
// in all arms => outputs asserted bitwise equal.
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define D 128
#define NKV 8
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static float *Q,*K,*V,*PK,*PV,*O[3],*SC,*PR,*SCB,*PRB;
static int CTX;
#define LD(p) _mm512_loadu_ps(p)
static void softmax(float*sc,float*pr){float mx=-1e6f;for(int s=0;s<CTX;s++)if(sc[s]>mx)mx=sc[s];
  float den=0;for(int s=0;s<CTX;s++){pr[s]=expf(sc[s]-mx);den+=pr[s];}
  for(int s=0;s<CTX;s++)pr[s]/=den;}
static void store(float*out,int ja,__m512*o,__m512*w){
  for(int i=0;i<8;i++){_mm512_storeu_ps(out+ja*D+i*16,o[i]);_mm512_storeu_ps(out+(ja+1)*D+i*16,w[i]);}}
// A: rat pair, [kv][tok][d], tok-inner
static void pair_a(int kv,float*out){
  int ja=2*kv; const float*kb=K+(size_t)kv*CTX*D,*vb=V+(size_t)kv*CTX*D;
  __m512 q[8],r[8];for(int i=0;i<8;i++){q[i]=LD(Q+ja*D+i*16);r[i]=LD(Q+(ja+1)*D+i*16);}
  for(int s=0;s<CTX;s++){const float*k=kb+(size_t)s*D;__m512 a[4],b[4];
    for(int i=0;i<4;i++){__m512 k0=LD(k+i*32),k1=LD(k+i*32+16);
      a[i]=_mm512_add_ps(_mm512_mul_ps(k0,q[2*i]),_mm512_mul_ps(k1,q[2*i+1]));
      b[i]=_mm512_add_ps(_mm512_mul_ps(k0,r[2*i]),_mm512_mul_ps(k1,r[2*i+1]));}
    SC[s]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0],a[1]),_mm512_add_ps(a[2],a[3])))*0.08838835f;
    SCB[s]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(b[0],b[1]),_mm512_add_ps(b[2],b[3])))*0.08838835f;}
  softmax(SC,PR);softmax(SCB,PRB);
  __m512 o[8],w[8];for(int i=0;i<8;i++)o[i]=w[i]=_mm512_setzero_ps();
  for(int s=0;s<CTX;s++){const float*v=vb+(size_t)s*D;
    __m512 pa=_mm512_set1_ps(PR[s]),pb=_mm512_set1_ps(PRB[s]);
    for(int i=0;i<8;i++){__m512 vv=LD(v+i*16);
      o[i]=_mm512_add_ps(o[i],_mm512_mul_ps(vv,pa));w[i]=_mm512_add_ps(w[i],_mm512_mul_ps(vv,pb));}}
  store(out,ja,o,w);}
// B/C shared reorder; packed=1: [kv][block][chunk][tok4][16]; packed=0: rat layout
static const float* kptr(int kv,int s,int chunk,int packed){
  if(packed)return PK+(size_t)kv*CTX*D+(((size_t)(s/4)*8+chunk)*4+(s%4))*16;
  return K+(size_t)kv*CTX*D+(size_t)s*D+chunk*16;}
static const float* vptr(int kv,int s,int chunk,int packed){
  if(packed)return PV+(size_t)kv*CTX*D+(((size_t)(s/4)*8+chunk)*4+(s%4))*16;
  return V+(size_t)kv*CTX*D+(size_t)s*D+chunk*16;}
static void pair_bc(int kv,float*out,int packed){
  int ja=2*kv;__m512 q[8],r[8];
  for(int i=0;i<8;i++){q[i]=LD(Q+ja*D+i*16);r[i]=LD(Q+(ja+1)*D+i*16);}
  for(int s0=0;s0<CTX;s0+=2){__m512 a[2][4],b[2][4];
    for(int i=0;i<4;i++)for(int t=0;t<2;t++){
      __m512 k0=LD(kptr(kv,s0+t,2*i,packed)),k1=LD(kptr(kv,s0+t,2*i+1,packed));
      a[t][i]=_mm512_add_ps(_mm512_mul_ps(k0,q[2*i]),_mm512_mul_ps(k1,q[2*i+1]));
      b[t][i]=_mm512_add_ps(_mm512_mul_ps(k0,r[2*i]),_mm512_mul_ps(k1,r[2*i+1]));}
    for(int t=0;t<2;t++){
      SC[s0+t]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[t][0],a[t][1]),_mm512_add_ps(a[t][2],a[t][3])))*0.08838835f;
      SCB[s0+t]=_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(b[t][0],b[t][1]),_mm512_add_ps(b[t][2],b[t][3])))*0.08838835f;}}
  softmax(SC,PR);softmax(SCB,PRB);
  __m512 o[8],w[8];for(int i=0;i<8;i++)o[i]=w[i]=_mm512_setzero_ps();
  for(int s0=0;s0<CTX;s0+=4){__m512 pa[4],pb[4];
    for(int t=0;t<4;t++){pa[t]=_mm512_set1_ps(PR[s0+t]);pb[t]=_mm512_set1_ps(PRB[s0+t]);}
    for(int i=0;i<8;i++)for(int t=0;t<4;t++){__m512 vv=LD(vptr(kv,s0+t,i,packed));
      o[i]=_mm512_add_ps(o[i],_mm512_mul_ps(vv,pa[t]));
      w[i]=_mm512_add_ps(w[i],_mm512_mul_ps(vv,pb[t]));}}
  store(out,ja,o,w);}
static void run(int arm){for(int kv=0;kv<NKV;kv++){
  if(arm==0)pair_a(kv,O[0]);else pair_bc(kv,O[arm],arm==1);}}
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
int main(int argc,char**argv){
  CTX=atoi(argv[1]);size_t kvn=(size_t)NKV*CTX*D;
  Q=malloc(16*D*4);K=malloc(kvn*4);V=malloc(kvn*4);PK=malloc(kvn*4);PV=malloc(kvn*4);
  for(int i=0;i<3;i++)O[i]=malloc(16*D*4);
  SC=malloc(CTX*4);PR=malloc(CTX*4);SCB=malloc(CTX*4);PRB=malloc(CTX*4);
  srand(783);for(size_t i=0;i<kvn;i++){K[i]=(rand()%2000-1000)*0.001f;V[i]=(rand()%2000-1000)*0.001f;}
  for(int i=0;i<16*D;i++)Q[i]=(rand()%2000-1000)*0.01f;
  for(int kv=0;kv<NKV;kv++)for(int s=0;s<CTX;s++)for(int c=0;c<8;c++){
    memcpy((float*)kptr(kv,s,c,1),K+(size_t)kv*CTX*D+(size_t)s*D+c*16,64);
    memcpy((float*)vptr(kv,s,c,1),V+(size_t)kv*CTX*D+(size_t)s*D+c*16,64);}
  for(int a=0;a<3;a++)run(a);
  if(memcmp(O[0],O[1],16*D*4)||memcmp(O[0],O[2],16*D*4)){printf("BITWISE MISMATCH\n");return 1;}
  printf("bitwise=exact ctx%d\n",CTX);
  int iters=CTX>=2048?120:480;double rb[7],rc[7];
  const int ord[6][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{1,0,2},{0,2,1}};
  for(int rd=0;rd<7;rd++){double t[3]={0,0,0};int chunk=iters/20;
    for(int ch=0;ch<20;ch++)for(int k=0;k<3;k++){int arm=ord[(rd+ch)%6][k];double s=now();
      for(int i=0;i<chunk;i++)run(arm);t[arm]+=now()-s;}
    rb[rd]=t[0]/t[1];rc[rd]=t[0]/t[2];
    printf("round %d A %.4fs B %.4fs C %.4fs B/A %.4f C/A %.4f\n",rd,t[0],t[1],t[2],rb[rd],rc[rd]);}
  qsort(rb,7,8,cmp);qsort(rc,7,8,cmp);
  printf("RESULT ctx%d bitwise=exact B/A median=%.4f min=%.4f max=%.4f C/A median=%.4f min=%.4f max=%.4f\n",
    CTX,rb[3],rb[0],rb[6],rc[3],rc[0],rc[6]);
  return 0;}
