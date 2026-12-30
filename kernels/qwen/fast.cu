// V100 test specialization for Qwen4 Gyro-L-fast. Other shapes use the original engine.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#define GGML_COMMON_DECL_CUDA
#include "ggml-common.h"
#include "tq_lut_i8.cuh"
using namespace strata::kernels;
using U=unsigned;
using Ptr=unsigned long long;
#define D __device__ __forceinline__
#define PARAMS const NativeExpertLayout& L, const Ptr* gp,const int* start,const int* ng,const int* dst,const int* tok,int64_t groups,int64_t entries,const void* x,void* scratch,float* out,void* stream,int64_t grid
#define INPUTS L,gp,start,ng,dst,tok,groups,entries,x,scratch,out,stream,grid
extern "C" void stock(PARAMS) asm("__real_" EXP_SYMBOL);
extern "C" void gyro(PARAMS) asm("__wrap_" EXP_SYMBOL);

template<int K,int N> D void dot(const unsigned char* row,const block_q8_1* x,const int* ids,
                               int e,int t,const uint16_t* lut,float (&s)[N]){
 constexpr int STR=K==6?64:16;
 int l=t&7;
 auto b=(const uint16_t*)(row+(t>>3)*(8*K+2));
 float scale=__half2float(__ushort_as_half(*b++));
 int pos=(7-l)*K;
 int j=pos>>1;
 U a=__ldg(b+j), v=__ldg(b+j+1), w=__ldg(b+j+2);
 U z=__ldg(b+(j+3<4*K?j+3:0));
 U lo=a|(v<<16), hi=w|(z<<16);
 if constexpr(K==7){
    U u=__ldg(b+(j+4<28?j+4:0));
    if(pos&1){lo=__funnelshift_r(lo,hi,8);hi=__funnelshift_r(hi,u,8);}
 }
 U p[8];
 #pragma unroll
 for(int r=0;r<8;r++){
    const int sh=(7-r)*K;
    U bits=sh>=32 ? hi>>(sh-32) : __funnelshift_r(lo,hi,sh);
    p[r]=lut[((bits&32767u)*0x9e3779b1u)>>21];
 }
 #pragma unroll
 for(int c=0;c<N;c++){
    auto h=x+(K==6?ids[e+c]:e+c)*STR+(t>>1);
    auto q=(const int*)h->qs+4*(t&1);
    int val=0;
    #pragma unroll
    for(int k=0;k<4;k++)val=__dp4a((int)(p[2*k]|(p[2*k+1]<<16)),q[k],val);
    s[c]+=scale*(__low2float(h->ds)*TQ_LUT_I8_SCALE)*(float)val;
 }
}
template<int K,int N,int W> D void rows(const unsigned char* row,const block_q8_1* x,const int* ids,
                               int e,int t,const uint16_t* lut,float* out,int r){
 float sum[N]={};
 #pragma unroll
 for(int i=0;i<32/W;i++){
    float s[N]={};
    int j=t+(W==8?((i&1)*16+(i>>1)*8):i*W);
    #pragma unroll
    for(int k=0;k<(K==6?4:1);k++)dot<K,N>(row,x,ids,e,j+32*k,lut,s);
    #pragma unroll
    for(int c=0;c<N;c++)sum[c]+=s[c];
 }
 #pragma unroll
 for(int c=0;c<N;c++){
   float a=sum[c];
   #pragma unroll
   for(int i=W/2;i;i/=2)a+=__shfl_xor_sync(0xffffffff,a,i);
   if(t==c)out[(K==6?(e+c)*512:ids[e+c]*2048)+r]=a;
 }
}
template<int K,int W> __global__ void __launch_bounds__(256) experts(const Ptr* gp,const int* start,const int* ng,const int* ids,const block_q8_1* x,float* out,float* up){
 int g=blockIdx.y;
 if(g>=*ng)return;
 __shared__ U grid[1024];
 #pragma unroll
 for(int i=0;i<4;i++){int j=threadIdx.x+i*256;grid[j]=((const U*)tq_lut_i8)[j];}
 __syncthreads();
 const uint16_t *lut=(const uint16_t*)grid;
 int r=blockIdx.x*(256/W)+threadIdx.x/W, t=threadIdx.x%W;
 for(;g<*ng;g+=gridDim.y){
  auto row=(const unsigned char*)gp[g]+(K==6?r*800:819200+r*232);
  float* target=K==6&&r>=512?up:out;
  int off=K==6?r%512:r;
  int end=start[g+1];
  for(int e=start[g];e<end;e+=4){
   switch(end-e){
    case 1:rows<K,1,W>(row,x,ids,e,t,lut,target,off);break;
    case 2:rows<K,2,W>(row,x,ids,e,t,lut,target,off);break;
    case 3:rows<K,3,W>(row,x,ids,e,t,lut,target,off);break;
    default:rows<K,4,W>(row,x,ids,e,t,lut,target,off);
   }
  }
 }
}
__global__ void act(const float* gate,const float* up,const float* signs,block_q8_1* y){
 int t=threadIdx.x, i=blockIdx.x*128+t;
 float g=gate[i], v=(g/(1.f+__expf(-g)))*up[i];
 if(signs)v*=signs[i%512];
 #pragma unroll
 for(int j=1;j<32;j*=2){
  float w=__shfl_xor_sync(0xffffffff,v,j);
  v=(t&j)?w-v:v+w;
 }
 __shared__ float buf[128];
 buf[t]=v;__syncthreads();float w=buf[t^32];
 v=(t&32)?w-v:v+w;
 __syncthreads();buf[t]=v;__syncthreads();w=buf[t^64];
 v=((t&64)?w-v:v+w)*(1.f/sqrtf(128.f));
 float a=fabsf(v),s=v;
 #pragma unroll
 for(int j=16;j;j/=2){
   a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,j));s+=__shfl_xor_sync(0xffffffff,s,j);
 }
 float d=q8_1_finite(a/127.f);
 y[i/32].qs[i%32]=q8_1_quant(v,d,a);
 if(t%32==0)y[i/32].ds=q8_1_ds(d,s);
}
int guw=16, dnw=16;
extern "C" void gyro(PARAMS){
 if(L.gu_type!=148 || L.d_type!=149 || L.n_embd!=2048 || L.n_ff!=512 || L.up_off!=409600 || L.down_off!=819200 ||
    L.had_block!=128 || L.gu_row!=800 || L.d_row!=232 || L.gu_nib || L.tail_off || entries>256 || entries<1 || groups<1){
   stock(INPUTS);return;
 }
 static bool init=[](){
   if(auto p=getenv("GYRO_GU"))guw=atoi(p);
   if(auto p=getenv("GYRO_DN"))dnw=atoi(p);
   fprintf(stderr,"Gyro Volta fast TQP6/7 enabled, lanes %d/%d\n",guw,dnw);return true;}();
 auto s=(cudaStream_t)stream;
 auto gate=(float*)scratch,up=gate+entries*512;
 auto hq=(block_q8_1*)(gate+3*entries*512);
 int gy=(int)groups;
 #define RUN(K,W,IDS,X,Y,Z) experts<K,W><<<dim3((K==6?1024:2048)*W/256,gy),256,0,s>>>(gp,start,ng,IDS,(const block_q8_1*)X,Y,Z)
 if(guw==32){RUN(6,32,tok,x,gate,up);}
 else {RUN(6,16,tok,x,gate,up);}
 act<<<entries*4,128,0,s>>>(gate,up,L.d_signs,hq);
 if(dnw==32){RUN(7,32,dst,hq,out,nullptr);}
 else {RUN(7,16,dst,hq,out,nullptr);}
}
