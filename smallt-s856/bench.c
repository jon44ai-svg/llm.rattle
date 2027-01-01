/* s856: shipped T=32 (32-pad) vs candidate exact T=n, shipped TU. */
#define _GNU_SOURCE
#include "../engine-v20-residue/vnni_prefill.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static uint64_t rng=0x856;
static uint32_t rnd(void){rng=rng*6364136223846793005ULL+1;return rng>>33;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
typedef struct{int rows,cols;VnniPfMat*m;float*out32,*outn;}Sh;
static Sh sh[]={{2048,1024},{1024,1024},{1024,1024},{1024,2048},{3072,1024},{3072,1024},{1024,3072}};
#define NSH 7
static int8_t *qs; static float *ad; static int16_t *bs; /* [32][3072] max */
static int force32; static void run(int T,int n){
  /* zero pad rows n..31 already zeroed once; qs rows are token-major */
  for(int s=0;s<NSH;s++){
    int cols=sh[s].cols,blocks=cols/256;
    /* acts are per-cols: use stride 3072 buffer, need contiguous [T][cols]:
       prebuilt per-cols buffers below via offsets */
    extern int8_t *qs_c[4]; extern float *ad_c[4]; extern int16_t *bs_c[4];
    int ci=cols/1024-1; /*1024,2048,3072 ->0,1,2*/
    int rc=vnni_prefill_matmat_bs(sh[s].m,qs_c[ci],ad_c[ci],bs_c[ci],T,
                                  force32?sh[s].out32:sh[s].outn);
    if(rc){fprintf(stderr,"rc %d\n",rc);exit(1);}
    (void)n;(void)blocks;
  }
}
int8_t *qs_c[4]; float *ad_c[4]; int16_t *bs_c[4];
int main(int argc,char**argv){int only=argc>1?atoi(argv[1]):0;
  if(!vnni_prefill_supported()){puts("unsupported");return 1;}
  for(int s=0;s<NSH;s++){
    int r=sh[s].rows,c=sh[s].cols,b=c/256;
    uint8_t*u=malloc((size_t)r*c),*sc=malloc((size_t)r*b*16),*mn=malloc((size_t)r*b*8);
    float*d=malloc((size_t)r*b*4),*dm=malloc((size_t)r*b*4);
    for(size_t i=0;i<(size_t)r*c;i++)u[i]=rnd()&15;
    for(size_t i=0;i<(size_t)r*b*16;i++)sc[i]=rnd()&63;
    for(size_t i=0;i<(size_t)r*b*8;i++)mn[i]=rnd()&63;
    for(size_t i=0;i<(size_t)r*b;i++){d[i]=0.001f*(1+rnd()%100);dm[i]=0.0005f*(rnd()%100);}
    sh[s].m=vnni_prefill_create(4,r,c,u,sc,mn,d,dm);
    if(!sh[s].m){puts("create fail");return 1;}
    sh[s].out32=malloc((size_t)r*32*4); sh[s].outn=malloc((size_t)r*32*4);
  }
  for(int ci=0;ci<3;ci++){
    int c=(ci+1)*1024,b=c/256;
    qs_c[ci]=calloc(32,c); ad_c[ci]=calloc(32*b,4); bs_c[ci]=calloc(32*b*16,2);
    for(int t=0;t<32;t++){
      for(int i=0;i<c;i++)qs_c[ci][t*c+i]=(int)(rnd()%255)-127;
      for(int blk=0;blk<b;blk++){
        ad_c[ci][t*b+blk]=0.01f*(1+rnd()%50);
        for(int j=0;j<16;j++){int sm=0;for(int k=0;k<16;k++)sm+=qs_c[ci][t*c+blk*256+j*16+k];
          bs_c[ci][(t*b+blk)*16+j]=sm;}
      }
    }
  }
  printf("n exact ratio_med ratio_min ratio_max shipped_ms cand_ms\n");
  for(int n=1;n<=32;n++){if(only&&n!=only)continue;
    /* zero pad rows for shipped exactly as engine quantize does */
    for(int ci=0;ci<3;ci++){int c=(ci+1)*1024,b=c/256;
      /* save real rows, zero n..31, restore after exact check via regen flag:
         simpler: keep full acts; shipped pad lanes then are nonzero but
         cols 0..n unaffected (per-token independence) -> exactness valid,
         timing identical (same kernels). Note in README. */
      (void)c;(void)b;}
    force32=1;run(32,n);force32=0;run(n,n);
    int exact=1;
    for(int s=0;s<NSH;s++)for(int r=0;r<sh[s].rows;r++)
      if(memcmp(sh[s].out32+(size_t)r*32,sh[s].outn+(size_t)r*n,(size_t)n*4))exact=0;
    int reps=30,pairs=9; double ratios[9],ts=0,tc=0;
    for(int p=0;p<pairs;p++){
      double a,b;
      if(p%2==0){double t0=now();for(int i=0;i<reps;i++){force32=1;run(32,n);}a=now()-t0;
                 t0=now();for(int i=0;i<reps;i++){force32=0;run(n,n);}b=now()-t0;}
      else{double t0=now();for(int i=0;i<reps;i++){force32=0;run(n,n);}b=now()-t0;
           t0=now();for(int i=0;i<reps;i++){force32=1;run(32,n);}a=now()-t0;}
      ratios[p]=a/b; ts+=a; tc+=b;
    }
    /* sort ratios */
    for(int i=0;i<pairs;i++)for(int j=i+1;j<pairs;j++)
      if(ratios[j]<ratios[i]){double x=ratios[i];ratios[i]=ratios[j];ratios[j]=x;}
    printf("%d %d %.3f %.3f %.3f %.3f %.3f\n",n,exact,ratios[pairs/2],
      ratios[0],ratios[pairs-1],ts/pairs/reps*1e3,tc/pairs/reps*1e3);
    fflush(stdout);
  }
  return 0;
}
