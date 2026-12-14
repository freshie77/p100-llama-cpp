// Current 9B shapes; same half inputs, paired timing, FP32 arithmetic reference.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <stdexcept>
#include <vector>
#define CUDA(op) do { auto e = (op); if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while (0)
#define BLAS(op) do { auto e = (op); if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS failure"); } while (0)
__global__ void fill(half * p, size_t n, unsigned seed, float scale) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x)*blockDim.x) {
        unsigned v = unsigned(i) + seed;
        v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16;
        p[i] = __float2half((float(v >> 8)*(1.0f/8388608.0f)-1.0f)*scale);
    }
}
__global__ void transpose(const half * src, half * dst, int m, int k) {
    __shared__ half tile[32][33];
    int x = blockIdx.x*32 + threadIdx.x, y = blockIdx.y*32 + threadIdx.y;
    for (int j=0; j<32; j+=8) if (x<k && y+j<m) tile[threadIdx.y+j][threadIdx.x] = src[size_t(y+j)*k+x];
    __syncthreads();
    x = blockIdx.y*32 + threadIdx.x; y = blockIdx.x*32 + threadIdx.y;
    for (int j=0; j<32; j+=8) if (x<m && y+j<k) dst[size_t(y+j)*m+x] = tile[threadIdx.x][threadIdx.y+j];
}
struct Stats { double error2, reference2; unsigned maxabs, mismatch, nonfinite; };
__global__ void compare(const half * a, const float * ref, const half * base, size_t n, Stats * stats) {
    double e2 = 0, r2 = 0;
    float mx = 0;
    unsigned mismatch = 0, nonfinite = 0;
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x)*blockDim.x) {
        const float av = __half2float(a[i]), rv = ref[i], e = av-rv;
        e2 += double(e)*e; r2 += double(rv)*rv; mx = fmaxf(mx, fabsf(e));
        mismatch += __half_as_ushort(a[i]) != __half_as_ushort(base[i]);
        nonfinite += !isfinite(av);
    }
    for (int d=16; d>0; d/=2) {
        e2 += __shfl_down_sync(0xffffffffu,e2,d);
        r2 += __shfl_down_sync(0xffffffffu,r2,d);
        mx = fmaxf(mx,__shfl_down_sync(0xffffffffu,mx,d));
        mismatch += __shfl_down_sync(0xffffffffu,mismatch,d);
        nonfinite += __shfl_down_sync(0xffffffffu,nonfinite,d);
    }
    if ((threadIdx.x&31)==0) {
        atomicAdd(&stats->error2,e2); atomicAdd(&stats->reference2,r2);
        atomicMax(&stats->maxabs,__float_as_uint(mx));
        atomicAdd(&stats->mismatch,mismatch); atomicAdd(&stats->nonfinite,nonfinite);
    }
}
struct Shape { int m,k; };
int main(int argc, char ** argv) {
    try {
        const int n = argc>1 ? std::atoi(argv[1]) : 2048;
        const bool main_only = argc>2 && std::atoi(argv[2]) != 0;
        if (n < 1 || n > 8192) throw std::runtime_error("invalid batch");
        int count; CUDA(cudaGetDeviceCount(&count));
        cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop,0));
        if (count!=1 || prop.pciBusID!=4 || prop.major!=6 || prop.minor!=0) throw std::runtime_error("primary SM60 only");
        cudaStream_t stream; CUDA(cudaStreamCreate(&stream));
        cublasHandle_t h; BLAS(cublasCreate(&h)); BLAS(cublasSetStream(h,stream));
        BLAS(cublasSetMathMode(h,CUBLAS_TF32_TENSOR_OP_MATH));
        void * workspace; CUDA(cudaMalloc(&workspace,4<<20)); BLAS(cublasSetWorkspace(h,workspace,4<<20));
        cudaEvent_t start,stop; CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
        const half one=__float2half(1), zero=__float2half(0); const float fone=1, fzero=0;
        std::vector<int> algos = {99,-1};
        for(int a=0;a<24;++a) algos.push_back(a);
        std::vector<Shape> shapes = {{12288,4096},{4096,12288}};
        if (!main_only) { shapes.push_back({8192,4096}); shapes.push_back({4096,4096}); shapes.push_back({1024,4096}); shapes.push_back({32,4096}); }
        for (Shape s : shapes) {
            const size_t na=size_t(s.m)*s.k, nb=size_t(s.k)*n, nc=size_t(s.m)*n;
            half * a,*at,*b,*c,*base; float * ref; Stats * dstat;
            CUDA(cudaMalloc(&a,na*2)); CUDA(cudaMalloc(&at,na*2)); CUDA(cudaMalloc(&b,nb*2));
            CUDA(cudaMalloc(&c,nc*2)); CUDA(cudaMalloc(&base,nc*2)); CUDA(cudaMalloc(&ref,nc*4));
            CUDA(cudaMalloc(&dstat,sizeof(Stats)));
            fill<<<256,256,0,stream>>>(a,na,13,0.05f); fill<<<256,256,0,stream>>>(b,nb,71,1.0f);
            const dim3 tg((s.k+31)/32,(s.m+31)/32),tb(32,8);
            transpose<<<tg,tb,0,stream>>>(a,at,s.m,s.k);
            BLAS(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,s.m,n,s.k,&fone,
                a,CUDA_R_16F,s.k,b,CUDA_R_16F,s.k,&fzero,ref,CUDA_R_32F,s.m,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            auto gemm = [&](int algo,bool nn,bool fp32,half * dst) {
                return cublasGemmEx(h,nn?CUBLAS_OP_N:CUBLAS_OP_T,CUBLAS_OP_N,s.m,n,s.k,
                    fp32?static_cast<const void *>(&fone):static_cast<const void *>(&one),
                    nn?at:a,CUDA_R_16F,nn?s.m:s.k,b,CUDA_R_16F,s.k,
                    fp32?static_cast<const void *>(&fzero):static_cast<const void *>(&zero),dst,CUDA_R_16F,s.m,
                    fp32?CUBLAS_COMPUTE_32F:CUBLAS_COMPUTE_16F,static_cast<cublasGemmAlgo_t>(algo));
            };
            for(int j=0;j<5;++j) BLAS(gemm(99,false,false,base));
            CUDA(cudaEventRecord(start,stream));
            for(int j=0;j<10;++j) transpose<<<tg,tb,0,stream>>>(a,at,s.m,s.k);
            CUDA(cudaEventRecord(stop,stream)); CUDA(cudaEventSynchronize(stop));
            float transpose_ms; CUDA(cudaEventElapsedTime(&transpose_ms,start,stop)); transpose_ms/=10;
            for (int layout=0;layout<3;++layout) {
                const bool nn=layout==1, fp32=layout==2;
                for (int algo : algos) {
                    if(fp32 && algo!=99 && algo!=-1) continue;
                    const auto status=gemm(algo,nn,fp32,c);
                    if(status!=CUBLAS_STATUS_SUCCESS) {
                        std::printf("{\"m\":%d,\"n\":%d,\"k\":%d,\"layout\":%d,\"algo\":%d,\"status\":%d}\n",s.m,n,s.k,layout,algo,int(status));
                        continue;
                    }
                    CUDA(cudaMemsetAsync(dstat,0,sizeof(Stats),stream));
                    compare<<<256,256,0,stream>>>(c,ref,base,nc,dstat);
                    Stats stat{}; CUDA(cudaMemcpyAsync(&stat,dstat,sizeof(stat),cudaMemcpyDeviceToHost,stream)); CUDA(cudaStreamSynchronize(stream));
                    std::vector<float> timings[2];
                    for(int rep=0;rep<7;++rep) {
                        for(int step=0;step<2;++step) {
                            const int candidate=(rep+step)&1;
                            CUDA(cudaEventRecord(start,stream));
                            for(int j=0;j<3;++j) {
                                if(candidate) BLAS(gemm(algo,nn,fp32,c));
                                else BLAS(gemm(99,false,false,base));
                            }
                            CUDA(cudaEventRecord(stop,stream)); CUDA(cudaEventSynchronize(stop));
                            float ms; CUDA(cudaEventElapsedTime(&ms,start,stop)); timings[candidate].push_back(ms/3);
                        }
                    }
                    for(auto & t:timings) std::sort(t.begin(),t.end());
                    float maxabs; std::memcpy(&maxabs,&stat.maxabs,sizeof(float));
                    std::printf("{\"m\":%d,\"n\":%d,\"k\":%d,\"layout\":%d,\"algo\":%d,\"status\":0,\"baseline_ms\":%.6f,\"candidate_ms\":%.6f,\"transpose_ms\":%.6f,\"nrmse_fp32\":%.9g,\"max_abs_fp32\":%.9g,\"different_from_default\":%u,\"nonfinite\":%u}\n",
                        s.m,n,s.k,layout,algo,timings[0][3],timings[1][3],transpose_ms,
                        std::sqrt(stat.error2/std::max(stat.reference2,1e-100)),maxabs,stat.mismatch,stat.nonfinite);
                    std::fflush(stdout);
                    if(stat.nonfinite) throw std::runtime_error("nonfinite candidate");
                }
            }
            CUDA(cudaFree(dstat)); CUDA(cudaFree(ref)); CUDA(cudaFree(base)); CUDA(cudaFree(c)); CUDA(cudaFree(b)); CUDA(cudaFree(at)); CUDA(cudaFree(a));
        }
        CUDA(cudaEventDestroy(stop)); CUDA(cudaEventDestroy(start)); BLAS(cublasDestroy(h)); CUDA(cudaFree(workspace)); CUDA(cudaStreamDestroy(stream));
        return 0;
    } catch(const std::exception & e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
