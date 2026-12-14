// Actual grouped-attention shapes, cache strides, and FP32 reference arithmetic.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <stdexcept>
#define CUDA(op) do{auto e=(op);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}while(0)
#define BLAS(op) do{auto e=(op);if(e!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS failure");}while(0)
template<class T>T*alloc(size_t n){T*p;CUDA(cudaMalloc(&p,n*sizeof(T)));return p;}
__global__ void fill(half*p,size_t n,unsigned seed,float scale,bool positive){
 for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){unsigned v=unsigned(i)+seed;v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;float x=float(v>>8)*(1.0f/16777216.0f);p[i]=__float2half((positive?x:2*x-1)*scale);}
}
__global__ void pack(const half*src,half*dst,int D,int chunk,bool transposed){
 __shared__ half tile[32][33];
 const int head=blockIdx.z;
 const int d=blockIdx.x*32+threadIdx.x,kv=blockIdx.y*32+threadIdx.y;
 for(int j=0;j<32;j+=8)if(d<D&&kv+j<chunk)tile[threadIdx.y+j][threadIdx.x]=src[((kv+j)*4+head)*D+d];
 __syncthreads();
 if(transposed){
  const int k2=blockIdx.y*32+threadIdx.x,d2=blockIdx.x*32+threadIdx.y;
  for(int j=0;j<32;j+=8)if(k2<chunk&&d2+j<D)dst[(head*D+d2+j)*chunk+k2]=tile[threadIdx.x][threadIdx.y+j];
 }else{
  for(int j=0;j<32;j+=8)if(d<D&&kv+j<chunk)dst[(head*chunk+kv+j)*D+d]=tile[threadIdx.y+j][threadIdx.x];
 }
}
struct Stats{double e2,r2;unsigned maxabs,different,nonfinite;};
__global__ void compare(const half*a,const float*b,const half*base,size_t n,Stats*out){
 double e2=0,r2=0;float mx=0;unsigned diff=0,nf=0;
 for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){float av=__half2float(a[i]),bv=b[i],e=av-bv;e2+=double(e)*e;r2+=double(bv)*bv;mx=fmaxf(mx,fabsf(e));diff+=__half_as_ushort(a[i])!=__half_as_ushort(base[i]);nf+=!isfinite(av);}
 for(int d=16;d;d/=2){e2+=__shfl_down_sync(0xffffffffu,e2,d);r2+=__shfl_down_sync(0xffffffffu,r2,d);mx=fmaxf(mx,__shfl_down_sync(0xffffffffu,mx,d));diff+=__shfl_down_sync(0xffffffffu,diff,d);nf+=__shfl_down_sync(0xffffffffu,nf,d);}
 if(!(threadIdx.x&31)){atomicAdd(&out->e2,e2);atomicAdd(&out->r2,r2);atomicMax(&out->maxabs,__float_as_uint(mx));atomicAdd(&out->different,diff);atomicAdd(&out->nonfinite,nf);}
}
int main(int argc,char**argv){
 try{
  int nt=argc>1?std::atoi(argv[1]):128;if(nt<128||nt>2048)throw std::runtime_error("queries128..2048");
  int devices;CUDA(cudaGetDeviceCount(&devices));cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,0));if(devices!=1||prop.pciBusID!=4||prop.major!=6||prop.minor!=0)throw std::runtime_error("primary SM60 only");
  cublasHandle_t h;BLAS(cublasCreate(&h));BLAS(cublasSetMathMode(h,CUBLAS_TF32_TENSOR_OP_MATH));void*ws=alloc<char>(4<<20);BLAS(cublasSetWorkspace(h,ws,4<<20));
  cudaEvent_t start,stop;CUDA(cudaEventCreate(&start));CUDA(cudaEventCreate(&stop));
  constexpr int D=256,chunk=2048,heads=4,gqa=4;
  half*A=alloc<half>(size_t(D)*chunk*heads),*packed=alloc<half>(size_t(D)*chunk*heads),*trans=alloc<half>(size_t(D)*chunk*heads);
  fill<<<256,256>>>(A,size_t(D)*chunk*heads,13,1.7320508f,false);
  float pack_ms[3]={};
  for(int layout=1;layout<3;++layout){
   CUDA(cudaEventRecord(start));for(int i=0;i<20;++i)pack<<<dim3(D/32,chunk/32,heads),dim3(32,8)>>>(A,layout==1?packed:trans,D,chunk,layout==2);
   CUDA(cudaEventRecord(stop));CUDA(cudaEventSynchronize(stop));CUDA(cudaEventElapsedTime(&pack_ms[layout],start,stop));pack_ms[layout]/=20;
  }
  const half one=__float2half(1),zero=__float2half(0);const float fone=1,fzero=0;
  for(int operation=0;operation<2;++operation){
   const int m=operation?D:chunk,k=operation?chunk:D,n=nt*gqa,basealgo=operation?4:-1;
   const size_t nb=size_t(k)*n*heads,nc=size_t(m)*n*heads;
   half*B=alloc<half>(nb),*C=alloc<half>(nc),*base=alloc<half>(nc);float*reference=alloc<float>(nc);Stats*dstats=alloc<Stats>(1);
   fill<<<256,256>>>(B,nb,71,operation?0.125f:1.7320508f/64,operation);
   auto run=[&](int layout,bool batched,int algo,half*dst){
    const half*ap=layout==0?A:layout==1?packed:trans;
    const int lda=layout==0?D*heads:layout==1?D:chunk;
    const int64_t astride=layout==0?D:D*chunk;
    const cublasOperation_t op=(operation==0) != (layout==2)?CUBLAS_OP_T:CUBLAS_OP_N;
    if(batched)return cublasGemmStridedBatchedEx(h,op,CUBLAS_OP_N,m,n,k,&one,ap,CUDA_R_16F,lda,astride,
      B,CUDA_R_16F,k,int64_t(k)*n,&zero,dst,CUDA_R_16F,m,int64_t(m)*n,heads,CUBLAS_COMPUTE_16F,static_cast<cublasGemmAlgo_t>(algo));
    for(int head=0;head<heads;++head){
      auto status=cublasGemmEx(h,op,CUBLAS_OP_N,m,n,k,&one,ap+head*astride,CUDA_R_16F,lda,
        B+size_t(head)*k*n,CUDA_R_16F,k,&zero,dst+size_t(head)*m*n,CUDA_R_16F,m,CUBLAS_COMPUTE_16F,static_cast<cublasGemmAlgo_t>(algo));
      if(status!=CUBLAS_STATUS_SUCCESS)return status;
    }
    return CUBLAS_STATUS_SUCCESS;
   };
   for(int head=0;head<heads;++head)BLAS(cublasGemmEx(h,operation?CUBLAS_OP_N:CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,&fone,A+head*D,CUDA_R_16F,D*heads,
     B+size_t(head)*k*n,CUDA_R_16F,k,&fzero,reference+size_t(head)*m*n,CUDA_R_32F,m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
   for(int i=0;i<4;++i)BLAS(run(0,false,basealgo,base));
   std::vector<int>algos={-1,99};for(int i=0;i<24;++i)algos.push_back(i);
   for(int layout=0;layout<3;++layout)for(bool batched:{false,true})for(int algo:algos){
    auto status=run(layout,batched,algo,C);
    if(status!=CUBLAS_STATUS_SUCCESS){std::printf("{\"operation\":%d,\"queries\":%d,\"layout\":%d,\"batched\":%d,\"algo\":%d,\"status\":%d}\n",operation,nt,layout,batched,algo,int(status));continue;}
    CUDA(cudaMemset(dstats,0,sizeof(Stats)));compare<<<256,256>>>(C,reference,base,nc,dstats);Stats stats{};CUDA(cudaMemcpy(&stats,dstats,sizeof(stats),cudaMemcpyDeviceToHost));
    std::vector<float>ms[2];
    for(int rep=0;rep<5;++rep)for(int step=0;step<2;++step){int candidate=(rep+step)&1;CUDA(cudaEventRecord(start));
     for(int j=0;j<3;++j){if(candidate)BLAS(run(layout,batched,algo,C));else BLAS(run(0,false,basealgo,base));}
     CUDA(cudaEventRecord(stop));CUDA(cudaEventSynchronize(stop));float t;CUDA(cudaEventElapsedTime(&t,start,stop));ms[candidate].push_back(t/3);
    }
    for(auto&t:ms)std::sort(t.begin(),t.end());float maxabs;std::memcpy(&maxabs,&stats.maxabs,4);
    std::printf("{\"operation\":%d,\"queries\":%d,\"layout\":%d,\"batched\":%d,\"algo\":%d,\"status\":0,\"baseline_ms\":%.6f,\"candidate_ms\":%.6f,\"pack_ms\":%.6f,\"nrmse_fp32\":%.9g,\"max_abs_fp32\":%.9g,\"different_from_default\":%u,\"nonfinite\":%u}\n",
     operation,nt,layout,batched,algo,ms[0][2],ms[1][2],pack_ms[layout],std::sqrt(stats.e2/std::max(stats.r2,1e-100)),maxabs,stats.different,stats.nonfinite);std::fflush(stdout);
    if(stats.nonfinite)throw std::runtime_error("nonfinite output");
   }
   CUDA(cudaFree(dstats));CUDA(cudaFree(reference));CUDA(cudaFree(base));CUDA(cudaFree(C));CUDA(cudaFree(B));
  }
  CUDA(cudaFree(trans));CUDA(cudaFree(packed));CUDA(cudaFree(A));CUDA(cudaEventDestroy(stop));CUDA(cudaEventDestroy(start));BLAS(cublasDestroy(h));CUDA(cudaFree(ws));return 0;
 }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
