/* s859 synthetic cols=16640 (65 blocks) decode test vs scalar
 * oracle replicating TU epilogue order exactly (bitwise). */
#include "../engine-v20-residue/vnni_decode.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned s = 859;
static unsigned rnd(void){ s = s*1664525u + 1013904223u; return s >> 8; }
#define ROWS 64
#define COLS 16640
#define BLK (COLS/256)
static int fails;
static void gate(const char*n,int ok){ printf("%s %s\n",ok?"PASS":"FAIL",n); if(!ok)fails++; }
int main(void){
 if(!vnni_decode_supported()){ printf("SKIP no VNNI tier\n"); return 0; }
 for(int type=4; type<=6; type+=2){
  int J = type==4?8:16;
  uint8_t *u=malloc(ROWS*COLS), *sc=malloc(ROWS*BLK*16), *mn=malloc(ROWS*BLK*8);
  float *d=malloc(ROWS*BLK*4), *dmin=malloc(ROWS*BLK*4);
  for(size_t i=0;i<(size_t)ROWS*COLS;i++) u[i]=rnd()%(type==4?16:64);
  for(size_t i=0;i<(size_t)ROWS*BLK*16;i++) sc[i]= type==4? rnd()%64 : (uint8_t)(rnd()%17)-8;
  for(size_t i=0;i<(size_t)ROWS*BLK*8;i++) mn[i]=rnd()%64;
  for(size_t i=0;i<(size_t)ROWS*BLK;i++){ d[i]=0.001f*(1+rnd()%100); dmin[i]=0.001f*(1+rnd()%50); }
  VnniMat*m=vnni_mat_create(type,ROWS,COLS,u,sc,mn,d,dmin);
  char name[64]; snprintf(name,sizeof name,"q%d create cols16640",type); gate(name,m!=NULL);
  if(!m) continue;
  VnniQ8k *acts=malloc(BLK*sizeof *acts);
  int8_t *qs=malloc(COLS); float *ad=malloc(BLK*4);
  for(int b=0;b<BLK;b++){ acts[b].d=ad[b]=0.01f*(1+rnd()%20);
    for(int j=0;j<16;j++) acts[b].bsums[j]=0;
    for(int i=0;i<256;i++){ int8_t q=(int8_t)(rnd()%255)-127;
      acts[b].qs[i]=qs[b*256+i]=q; acts[b].bsums[i/16]+=q; } }
  /* scalar oracle, sequential blocks, TU epilogue association */
  float want[ROWS], bias[ROWS];
  for(int r=0;r<ROWS;r++){ float out=0; bias[r]=0.01f*(r%7)-0.03f;
   for(int b=0;b<BLK;b++){ long S=0,M=0;
    for(int j=0;j<J;j++){ long acc=0; int per=256/J;
      for(int i=0;i<per;i++) acc+=(long)u[(size_t)r*COLS+b*256+j*per+i]*qs[b*256+j*per+i];
      int scale= type==4? sc[((size_t)r*BLK+b)*16+j] : (int8_t)sc[((size_t)r*BLK+b)*16+j];
      if(type==4){ S+=scale*acc; M+=(long)mn[((size_t)r*BLK+b)*8+j]*
                     (acts[b].bsums[2*j]+acts[b].bsums[2*j+1]); }
      else S+=scale*(acc-32L*acts[b].bsums[j]); }
    float term= type==4? ad[b]*(d[r*BLK+b]*(float)S - dmin[r*BLK+b]*(float)M)
                       : (ad[b]*d[r*BLK+b])*(float)S;
    out+=term; }
   want[r]=out; }
  float got[ROWS]; int rc;
  memset(got,0,sizeof got); rc=vnni_matvec(m,qs,ad,got);
  snprintf(name,sizeof name,"q%d matvec rc0+bitwise",type);
  gate(name, rc==0 && !memcmp(got,want,sizeof want));
  memset(got,0,sizeof got); rc=vnni_matvec_q8k(m,acts,got);
  snprintf(name,sizeof name,"q%d matvec_q8k rc0+bitwise",type);
  gate(name, rc==0 && !memcmp(got,want,sizeof want));
  int best=0; float bv=-1000000.0f;
  for(int r=0;r<ROWS;r++) if(want[r]+bias[r]>bv){bv=want[r]+bias[r];best=r;}
  int bid=vnni_argmax_q8k(m,acts,bias);
  snprintf(name,sizeof name,"q%d argmax=%d",type,best); gate(name,bid==best);
  vnni_mat_free(m); free(u);free(sc);free(mn);free(d);free(dmin);free(acts);free(qs);free(ad);
 }
 printf(fails?"FAILURES %d\n":"ALL PASS\n",fails); return fails!=0;
}
