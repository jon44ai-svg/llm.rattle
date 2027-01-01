/* s858 shape-cliff census: probe shipped TU eligibility rungs
 * (rows%16, cols%256, blocks<=64) + timed ns/elem at ragged vs
 * aligned rows. No engine change; links shipped TUs as-is. */
#define _GNU_SOURCE
#include "../engine-v20-residue/vnni_decode.h"
#include "../engine-v20-residue/vnni_prefill.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static uint64_t rng=0x858;
static uint32_t rnd(void){rng=rng*6364136223846793005ULL+1;return rng>>33;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
  return t.tv_sec+t.tv_nsec*1e-9;}
typedef struct{int type,rows,cols;VnniMat*m;VnniQ8k*acts;int8_t*qs;
  float*ad;int16_t*bs;float*out;double dec[9],pre[9];}Sh;
static Sh*mk(int type,int rows,int cols){
  Sh*s=calloc(1,sizeof*s);s->type=type;s->rows=rows;s->cols=cols;
  int b=(cols+255)/256;
  uint8_t*u=malloc((size_t)rows*cols),*sc=malloc((size_t)rows*b*16),
         *mn=malloc((size_t)rows*b*8);
  float*d=malloc((size_t)rows*b*4),*dm=malloc((size_t)rows*b*4);
  for(size_t i=0;i<(size_t)rows*cols;i++)u[i]=rnd()&(type==4?15:63);
  for(size_t i=0;i<(size_t)rows*b*16;i++)sc[i]=type==4?rnd()&63:rnd()&31;
  for(size_t i=0;i<(size_t)rows*b*8;i++)mn[i]=rnd()&63;
  for(size_t i=0;i<(size_t)rows*b;i++){d[i]=0.001f*(1+rnd()%100);
    dm[i]=0.0005f*(rnd()%100);}
  s->m=vnni_mat_create(type,rows,cols,u,sc,mn,d,dm);
  free(u);free(sc);free(mn);free(d);free(dm);
  s->acts=malloc(sizeof(VnniQ8k)*b);
  for(int i=0;i<b;i++){s->acts[i].d=0.01f;
    for(int k=0;k<256;k++)s->acts[i].qs[k]=(int)(rnd()%255)-127;
    for(int j=0;j<16;j++){int sm=0;
      for(int k=0;k<16;k++)sm+=s->acts[i].qs[j*16+k];
      s->acts[i].bsums[j]=sm;}}
  s->qs=malloc((size_t)32*cols);s->ad=malloc(32*b*4);
  s->bs=malloc((size_t)32*b*16*2);
  for(int t=0;t<32;t++){for(int i=0;i<cols;i++)
      s->qs[(size_t)t*cols+i]=(int)(rnd()%255)-127;
    for(int i=0;i<b;i++){s->ad[t*b+i]=0.01f;
      for(int j=0;j<16;j++){int sm=0;
        for(int k=0;k<16;k++)sm+=s->qs[(size_t)t*cols+i*256+j*16+k];
        s->bs[((size_t)t*b+i)*16+j]=sm;}}}
  s->out=malloc((size_t)rows*32*4);return s;}
static const char*rung(Sh*s){ /* portable repack rung, code-read */
  if(s->cols%256)return "fallback(cols%256)";
  if(s->type==4)return s->rows%64?"fallback(Q4 rows%64)":"nib64";
  return s->rows%32?"fallback(Q6 rows%32)":"r32";}
static void probe(int type,int rows,int cols){
  Sh*s=mk(type,rows,cols);
  int drc=s->m?vnni_matvec_q8k(s->m,s->acts,s->out):-99;
  int prc=s->m?vnni_prefill_matmat_bs((VnniPfMat*)s->m,s->qs,s->ad,
                                      s->bs,32,s->out):-99;
  printf("probe Q%d rows=%d cols=%d blocks=%d rows%%64=%d %%32=%d %%16=%d"
         " create=%s dec_rc=%d pre_rc=%d portable=%s r4_elig=%d\n",
    type,rows,cols,cols/256,rows%64,rows%32,rows%16,
    s->m?"ok":"NULL",drc,prc,rung(s),
    rows%64==0&&cols%256==0);
  if(s->m)vnni_mat_free(s->m);free(s->acts);free(s->qs);free(s->ad);
  free(s->bs);free(s->out);free(s);}
static int cmpd(const void*a,const void*b){
  double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
int main(void){
  printf("supported=%d RATTLE_R4=%s RATTLE_VNNI_TIER=%s\n",
    vnni_decode_supported(),getenv("RATTLE_R4")?:"(unset)",
    getenv("RATTLE_VNNI_TIER")?:"(unset)");
  /* eligibility: rows rungs, cols rungs, blocks cliff, plausible */
  probe(4,1024,1024);probe(4,1008,1024);probe(4,1000,1024);
  probe(6,1008,1024);probe(6,1024,1024);probe(4,1024,1000);
  probe(4,1024,16384);probe(4,1024,16640);probe(6,1024,16640);
  probe(4,5120,17408);probe(4,5120,25600);probe(4,17408,5120);
  probe(4,25600,5120);probe(4,9728,2560);probe(4,2560,9728);
  probe(6,151936,256);probe(4,248320,256);probe(4,512,1024);
  /* timed round-robin: ragged-but-eligible vs aligned */
  struct{int t,r,c;}def[]={{4,1024,1024},{4,1008,1024},
    {4,2048,1024},{4,2032,1024},{4,1024,3072},{4,1008,3072},
    {4,3072,1024},{4,3056,1024},{6,1024,1024},{6,1008,1024},
    {4,1024,16384},{4,5120,5120},{4,5104,5120}};
  int n=sizeof def/sizeof*def;Sh**sh=malloc(n*sizeof*sh);
  for(int i=0;i<n;i++){sh[i]=mk(def[i].t,def[i].r,def[i].c);
    if(!sh[i]->m){printf("create fail %d\n",i);return 1;}}
  for(int rd=0;rd<9;rd++)for(int i=0;i<n;i++){Sh*s=sh[i];
    double el=(double)s->rows*s->cols;
    int reps=el>4e6?60:400;double t0=now();
    for(int k=0;k<reps;k++)vnni_matvec_q8k(s->m,s->acts,s->out);
    s->dec[rd]=(now()-t0)/reps/el*1e9;
    reps=el>4e6?3:20;t0=now();
    for(int k=0;k<reps;k++)vnni_prefill_matmat_bs(
      (VnniPfMat*)s->m,s->qs,s->ad,s->bs,32,s->out);
    s->pre[rd]=(now()-t0)/reps/(el*32)*1e9;}
  printf("timed Q rows cols dec_ns/elem_med [min..max] "
         "preT32_ns/elem_med [min..max] sink=%g\n",sh[0]->out[0]);
  for(int i=0;i<n;i++){Sh*s=sh[i];
    qsort(s->dec,9,8,cmpd);qsort(s->pre,9,8,cmpd);
    printf("timed Q%d %d %d %.4f [%.4f..%.4f] %.4f [%.4f..%.4f]\n",
      s->type,s->rows,s->cols,s->dec[4],s->dec[0],s->dec[8],
      s->pre[4],s->pre[0],s->pre[8]);}
  return 0;}
