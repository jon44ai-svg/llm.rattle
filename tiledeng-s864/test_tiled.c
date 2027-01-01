/* s864: tiled TU vs shipped repack TU bitwise, Q4/Q6, T tails. */
#include "../engine-v20-residue/vnni_prefill.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint64_t rs=0x864864ULL;
static uint32_t rnd(void){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return rs>>32;}
static float f16f(uint16_t h){uint32_t s=(h&0x8000u)<<16;int e=(h>>10)&31,f=h&1023;
 uint32_t b=e==0?s|((uint32_t)f<<13):s|((uint32_t)(e+112)<<23)|((uint32_t)f<<13);
 float x;memcpy(&x,&b,4);return x;}
static void sm(const uint8_t*p,int j,int*a,int*m){
 if(j<4){*a=p[j]&63;*m=p[j+4]&63;}
 else{*a=(p[j+4]&15)|((p[j-4]>>6)<<4);*m=(p[j+4]>>4)|((p[j]>>6)<<4);}}
int main(void){
 if(!tiled_prefill_supported()){printf("SKIP no zmm\n");return 0;}
 int shapes[][3]={{4,2048,1024},{4,1024,2048},{6,1024,3072},{6,512,1024}};
 int Ts[]={1,16,32,37,128};
 for(int si=0;si<4;si++){int type=shapes[si][0],R=shapes[si][1],C=shapes[si][2],B=C/256,bpb=type==4?144:210;
  uint8_t*pk=malloc((size_t)R*B*bpb);
  for(size_t i=0;i<(size_t)R*B*bpb;i++)pk[i]=rnd();
  for(int r=0;r<R;r++)for(int b=0;b<B;b++){uint8_t*blk=pk+((size_t)r*B+b)*bpb;
   uint16_t d=0x2800+(rnd()&0x3ff);
   if(type==4){memcpy(blk,&d,2);uint16_t dm=0x2400+(rnd()&0x3ff);memcpy(blk+2,&dm,2);}
   else memcpy(blk+208,&d,2);}
  /* decode -> repack create inputs (as s855) */
  uint8_t*u=malloc((size_t)R*C),*sc=calloc((size_t)R*B*16,1),*mn=calloc((size_t)R*B*8,1);
  float*d=malloc((size_t)R*B*4),*dm=malloc((size_t)R*B*4);
  for(int r=0;r<R;r++)for(int b=0;b<B;b++){const uint8_t*blk=pk+((size_t)r*B+b)*bpb;
   uint8_t*ur=u+(size_t)r*C+b*256;
   if(type==4){uint16_t h;memcpy(&h,blk,2);d[r*B+b]=f16f(h);memcpy(&h,blk+2,2);dm[r*B+b]=f16f(h);
    for(int j=0;j<8;j++){int a,m;sm(blk+4,j,&a,&m);sc[((size_t)r*B+b)*16+j]=a;mn[((size_t)r*B+b)*8+j]=m;
     for(int k=0;k<32;k++){uint8_t by=blk[16+32*(j/2)+k];ur[j*32+k]=(j%2)?by>>4:by&15;}}}
   else{uint16_t h;memcpy(&h,blk+208,2);d[r*B+b]=f16f(h);
    memcpy(sc+((size_t)r*B+b)*16,blk+192,16);
    for(int i=0;i<256;i++){int half=i/128,lane=i%32,q=(i%128)/32;
     uint8_t q0=blk[64*half+lane],q1=blk[64*half+32+lane],qh=blk[128+32*half+lane];
     int low=q==0?q0&15:q==1?q1&15:q==2?q0>>4:q1>>4;
     ur[i]=low|(((qh>>(2*q))&3)<<4);}}}
  VnniPfMat*rep=vnni_prefill_create(type,R,C,u,sc,type==4?mn:NULL,d,type==4?dm:NULL);
  if(!rep){printf("create fail\n");return 1;}
  for(int ti=0;ti<5;ti++){int T=Ts[ti];
   int8_t*qs=malloc((size_t)T*C);float*ad=malloc((size_t)T*B*4);
   int16_t*bs=malloc((size_t)T*B*16*2);float*o1=malloc((size_t)R*T*4),*o2=malloc((size_t)R*T*4);
   for(int i=0;i<T*C;i++)qs[i]=(int)(rnd()%255)-127;
   for(int i=0;i<T*B;i++)ad[i]=0.001f*(1+(rnd()%100)/100.0f);
   for(int t=0;t<T;t++)for(int b=0;b<B;b++)for(int j=0;j<16;j++){int s=0;
    for(int k=0;k<16;k++)s+=qs[(size_t)t*C+b*256+j*16+k];
    bs[((size_t)t*B+b)*16+j]=s;}
   int rc1=vnni_prefill_matmat_bs(rep,qs,ad,bs,T,o1);
   int rc2=tiled_prefill_matmat_bs(type,R,C,pk,qs,ad,bs,T,o2);
   int eq=rc1==0&&rc2==0&&!memcmp(o1,o2,(size_t)R*T*4);
   printf("type%d %dx%d T=%d %s\n",type,R,C,T,eq?"BITWISE":"MISMATCH");
   if(!eq)return 1;
   free(qs);free(ad);free(bs);free(o1);free(o2);}
  vnni_prefill_free(rep);free(pk);free(u);free(sc);free(mn);free(d);free(dm);}
 printf("ALL BITWISE\n");return 0;}
