/* s871: pad vs exact-all T=n vs rung (exact except n%32==31 pad),
   shipped TU, one Qwen3-0.6B layer matmat set, n near block tops. */
#define _GNU_SOURCE
#include "../engine-v20-residue/vnni_prefill.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static uint64_t rng=0x867;
static uint32_t rnd(void){rng=rng*6364136223846793005ULL+1;return rng>>33;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
typedef struct{int rows,cols;VnniPfMat*m;float*out;}Sh;
static Sh sh[]={{2048,1024},{1024,1024},{1024,1024},{1024,2048},{3072,1024},{3072,1024},{1024,3072}};
#define NSH 7
static int8_t *qs_c[3]; static float *ad_c[3]; static int16_t *bs_c[3];
static void run(int T){
  for(int s=0;s<NSH;s++){int ci=sh[s].cols/1024-1;
    int rc=vnni_prefill_matmat_bs(sh[s].m,qs_c[ci],ad_c[ci],bs_c[ci],T,sh[s].out);
    if(rc){fprintf(stderr,"rc %d T %d\n",rc,T);exit(1);}}}
static double timed(int T,int reps){double t0=now();for(int i=0;i<reps;i++)run(T);return now()-t0;}
static int cmpd(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
int main(void){
  if(!vnni_prefill_supported()){puts("unsupported");return 1;}
  for(int s=0;s<NSH;s++){int r=sh[s].rows,c=sh[s].cols,b=c/256;
    uint8_t*u=malloc((size_t)r*c),*sc=malloc((size_t)r*b*16),*mn=malloc((size_t)r*b*8);
    float*d=malloc((size_t)r*b*4),*dm=malloc((size_t)r*b*4);
    for(size_t i=0;i<(size_t)r*c;i++)u[i]=rnd()&15;
    for(size_t i=0;i<(size_t)r*b*16;i++)sc[i]=rnd()&63;
    for(size_t i=0;i<(size_t)r*b*8;i++)mn[i]=rnd()&63;
    for(size_t i=0;i<(size_t)r*b;i++){d[i]=0.001f*(1+rnd()%100);dm[i]=0.0005f*(rnd()%100);}
    sh[s].m=vnni_prefill_create(4,r,c,u,sc,mn,d,dm);
    if(!sh[s].m){puts("create fail");return 1;}
    sh[s].out=malloc((size_t)r*128*4);}
  for(int ci=0;ci<3;ci++){int c=(ci+1)*1024,b=c/256;
    qs_c[ci]=calloc(128,c);ad_c[ci]=calloc(128*b,4);bs_c[ci]=calloc(128*b*16,2);
    for(int t=0;t<128;t++){for(int i=0;i<c;i++)qs_c[ci][t*c+i]=(int)(rnd()%255)-127;
      for(int blk=0;blk<b;blk++){ad_c[ci][t*b+blk]=0.01f*(1+rnd()%50);
        for(int j=0;j<16;j++){int sm=0;for(int k=0;k<16;k++)sm+=qs_c[ci][t*c+blk*256+j*16+k];
          bs_c[ci][(t*b+blk)*16+j]=sm;}}}}
  printf("n exact ratio_rung_med ratio_rung_min ratio_rung_max pad_ms rung_ms ratio_exact_med exact_ms\n");
  int ns[]={29,30,31,32,33,48,61,62,63,64,65,93,94,95,96,100,125,126,127,128};
  for(int ni=0;ni<20;ni++){int n=ns[ni];
    int pad=((n+31)/32)*32, flag=(n%32==31)?pad:n;
    /* exactness: pad cols 0..n vs exact-all T=n, snapshot pad out */
    static float *snap[NSH];
    run(pad);
    for(int s=0;s<NSH;s++){if(!snap[s])snap[s]=malloc((size_t)sh[s].rows*128*4);
      memcpy(snap[s],sh[s].out,(size_t)sh[s].rows*pad*4);}
    run(n); int exact=1;
    for(int s=0;s<NSH;s++)for(int r=0;r<sh[s].rows;r++)
      if(memcmp(snap[s]+(size_t)r*pad,sh[s].out+(size_t)r*n,(size_t)n*4))exact=0;
    int reps=3,pairs=9;double rf[9],re[9],tp=0,tf=0,te=0;
    for(int p=0;p<pairs;p++){double a,b,c;
      if(p%2==0){a=timed(pad,reps);b=timed(flag,reps);c=timed(n,reps);}
      else{c=timed(n,reps);b=timed(flag,reps);a=timed(pad,reps);}
      rf[p]=a/b;re[p]=a/c;tp+=a;tf+=b;te+=c;}
    qsort(rf,pairs,8,cmpd);qsort(re,pairs,8,cmpd);
    printf("%d %d %.3f %.3f %.3f %.3f %.3f %.3f %.3f\n",n,exact,rf[4],rf[0],rf[8],
      tp/pairs/reps*1e3,tf/pairs/reps*1e3,re[4],te/pairs/reps*1e3);fflush(stdout);}
  return 0;}
