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

// Pair each gate row with its matching up row. The GEMM output then stores
// a gate/up half2 in each future F32 GLU destination element.
__global__ void interleave_weights(const half* src,half*dst,int m,int k) {
    const size_t count=size_t(2)*m*k;
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(gridDim.x)*blockDim.x){
        const int row=i/k,x=i%k;
        dst[i]=src[(size_t(row&1)*m+row/2)*k+x];
    }
}
__global__ void interleave_weights_nn(const half*src,half*dst,int m,int k) {
    __shared__ half tile[32][33];
    int x=blockIdx.x*32+threadIdx.x,y=blockIdx.y*32+threadIdx.y;
    for(int j=0;j<32;j+=8)if(x<k&&y+j<2*m){
        const int row=y+j;
        tile[threadIdx.y+j][threadIdx.x]=src[(size_t(row&1)*m+row/2)*k+x];
    }
    __syncthreads();
    x=blockIdx.y*32+threadIdx.x;y=blockIdx.x*32+threadIdx.y;
    for(int j=0;j<32;j+=8)if(x<2*m&&y+j<k)dst[size_t(y+j)*2*m+x]=tile[threadIdx.x][threadIdx.y+j];
}
__global__ void interleave_output(const half*src,half*dst,int m,int n) {
    const size_t count=size_t(2)*m*n;
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(gridDim.x)*blockDim.x){
        const int row=i%(2*m),col=i/(2*m);
        dst[i]=src[size_t(row&1)*m*n+size_t(col)*m+row/2];
    }
}
int main(int argc,char**argv) {
    try {
        constexpr int m=12288,k=4096;
        const int n=argc>1?std::atoi(argv[1]):128;
        if(n<1||n>8192)throw std::runtime_error("invalid batch");
        int count;CUDA(cudaGetDeviceCount(&count));cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,0));
        if(count!=1||prop.pciBusID!=4||prop.major!=6||prop.minor!=0)throw std::runtime_error("primary SM60 only");
        cudaStream_t stream;CUDA(cudaStreamCreate(&stream));
        cublasHandle_t h;BLAS(cublasCreate(&h));BLAS(cublasSetStream(h,stream));
        BLAS(cublasSetMathMode(h,CUBLAS_TF32_TENSOR_OP_MATH));
        void*workspace;CUDA(cudaMalloc(&workspace,4<<20));BLAS(cublasSetWorkspace(h,workspace,4<<20));
        const size_t na=size_t(2)*m*k,nb=size_t(k)*n,nc=size_t(2)*m*n;
        half *a,*ann,*cat,*catnn,*b,*c,*seq,*base,*original;
        float*ref;Stats*dstat;
        CUDA(cudaMalloc(&a,na*2));CUDA(cudaMalloc(&ann,na*2));CUDA(cudaMalloc(&cat,na*2));CUDA(cudaMalloc(&catnn,na*2));
        CUDA(cudaMalloc(&b,nb*2));CUDA(cudaMalloc(&c,nc*2));CUDA(cudaMalloc(&seq,nc*2));CUDA(cudaMalloc(&base,nc*2));CUDA(cudaMalloc(&original,nc*2));
        CUDA(cudaMalloc(&ref,nc*4));CUDA(cudaMalloc(&dstat,sizeof(Stats)));
        fill<<<256,256,0,stream>>>(a,na,13,0.05f);fill<<<256,256,0,stream>>>(b,nb,71,1);
        const dim3 tg((k+31)/32,(m+31)/32),cg((k+31)/32,(2*m+31)/32),tb(32,8);
        for(int group=0;group<2;++group)transpose<<<tg,tb,0,stream>>>(a+size_t(group)*m*k,ann+size_t(group)*m*k,m,k);
        interleave_weights<<<512,256,0,stream>>>(a,cat,m,k);
        interleave_weights_nn<<<cg,tb,0,stream>>>(a,catnn,m,k);
        const half one=__float2half(1),zero=__float2half(0);const float fone=1,fzero=0;
        BLAS(cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,2*m,n,k,&fone,catnn,CUDA_R_16F,2*m,b,CUDA_R_16F,k,&fzero,ref,CUDA_R_32F,2*m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        const int selected_algo=n>512&&n<2040?99:3;
        auto separate=[&](bool nn,int algo){
            for(int group=0;group<2;++group){
                const cublasStatus_t st=cublasGemmEx(h,nn?CUBLAS_OP_N:CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,
                    &one,(nn?ann:a)+size_t(group)*m*k,CUDA_R_16F,nn?m:k,b,CUDA_R_16F,k,&zero,seq+size_t(group)*m*n,CUDA_R_16F,m,CUBLAS_COMPUTE_16F,static_cast<cublasGemmAlgo_t>(algo));
                if(st!=CUBLAS_STATUS_SUCCESS)return st;
            }
            return CUBLAS_STATUS_SUCCESS;
        };
        auto candidate=[&](int mode,int algo){
            const bool nn=mode==1||mode==3;
            if(mode<=2)return cublasGemmEx(h,nn?CUBLAS_OP_N:CUBLAS_OP_T,CUBLAS_OP_N,2*m,n,k,
                &one,nn?catnn:cat,CUDA_R_16F,nn?2*m:k,b,CUDA_R_16F,k,&zero,c,CUDA_R_16F,2*m,CUBLAS_COMPUTE_16F,static_cast<cublasGemmAlgo_t>(algo));
            return cublasGemmStridedBatchedEx(h,nn?CUBLAS_OP_N:CUBLAS_OP_T,CUBLAS_OP_N,m,n,k,
                &one,nn?ann:a,CUDA_R_16F,nn?m:k,int64_t(m)*k,b,CUDA_R_16F,k,0,&zero,seq,CUDA_R_16F,m,int64_t(m)*n,2,CUBLAS_COMPUTE_16F,static_cast<cublasGemmAlgo_t>(algo));
        };
        BLAS(separate(false,99));interleave_output<<<256,256,0,stream>>>(seq,original,m,n);
        BLAS(separate(true,selected_algo));interleave_output<<<256,256,0,stream>>>(seq,base,m,n);
        cudaEvent_t start,stop;CUDA(cudaEventCreate(&start));CUDA(cudaEventCreate(&stop));
        float pack_ms[3];
        for(int mode=0;mode<3;++mode){
            CUDA(cudaEventRecord(start,stream));
            for(int rep=0;rep<10;++rep){
                if(mode==0)interleave_weights<<<512,256,0,stream>>>(a,cat,m,k);
                else if(mode==1)interleave_weights_nn<<<cg,tb,0,stream>>>(a,catnn,m,k);
                else for(int group=0;group<2;++group)transpose<<<tg,tb,0,stream>>>(a+size_t(group)*m*k,ann+size_t(group)*m*k,m,k);
            }
            CUDA(cudaEventRecord(stop,stream));CUDA(cudaEventSynchronize(stop));CUDA(cudaEventElapsedTime(&pack_ms[mode],start,stop));pack_ms[mode]/=10;
        }
        std::printf("{\"n\":%d,\"packing_tn_ms\":%.6f,\"packing_nn_ms\":%.6f,\"two_transposes_ms\":%.6f,\"selected_separate_algo\":%d}\n",n,pack_ms[0],pack_ms[1],pack_ms[2],selected_algo);
        auto stats=[&](const half*actual,const half*comparison){
            CUDA(cudaMemsetAsync(dstat,0,sizeof(Stats),stream));compare<<<256,256,0,stream>>>(actual,ref,comparison,nc,dstat);
            Stats stat{};CUDA(cudaMemcpyAsync(&stat,dstat,sizeof(stat),cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));return stat;
        };
        const Stats baseline_stat=stats(base,original);
        float base_max;std::memcpy(&base_max,&baseline_stat.maxabs,4);
        std::printf("{\"n\":%d,\"baseline_nrmse_fp32\":%.9g,\"baseline_maxabs_fp32\":%.9g,\"baseline_different_from_original\":%u}\n",n,std::sqrt(baseline_stat.error2/baseline_stat.reference2),base_max,baseline_stat.mismatch);
        for(int mode:{1,2,3,4})for(int algo:{99,-1,2,3,4,5,6}){
            const auto status=candidate(mode,algo);
            if(status!=CUBLAS_STATUS_SUCCESS){
                std::printf("{\"n\":%d,\"mode\":%d,\"algo\":%d,\"status\":%d}\n",n,mode,algo,int(status));continue;
            }
            if(mode>=3)interleave_output<<<256,256,0,stream>>>(seq,c,m,n);
            const Stats stat=stats(c,base),orig_stat=stats(c,original);
            std::vector<float> timings[2];
            for(int rep=0;rep<7;++rep)for(int step=0;step<2;++step){
                const int which=(rep+step)&1;
                CUDA(cudaEventRecord(start,stream));
                if(which)BLAS(candidate(mode,algo));else BLAS(separate(true,selected_algo));
                CUDA(cudaEventRecord(stop,stream));CUDA(cudaEventSynchronize(stop));float ms;CUDA(cudaEventElapsedTime(&ms,start,stop));timings[which].push_back(ms);
            }
            for(auto&t:timings)std::sort(t.begin(),t.end());
            float maxabs;std::memcpy(&maxabs,&stat.maxabs,4);
            std::printf("{\"n\":%d,\"mode\":%d,\"algo\":%d,\"status\":0,\"separate_nn_ms\":%.6f,\"candidate_ms\":%.6f,\"nrmse_fp32\":%.9g,\"maxabs_fp32\":%.9g,\"different_from_separate\":%u,\"different_from_original\":%u,\"nonfinite\":%u}\n",
                n,mode,algo,timings[0][3],timings[1][3],std::sqrt(stat.error2/stat.reference2),maxabs,stat.mismatch,orig_stat.mismatch,stat.nonfinite);std::fflush(stdout);
            if(stat.nonfinite)throw std::runtime_error("nonfinite candidate");
        }
        CUDA(cudaEventDestroy(stop));CUDA(cudaEventDestroy(start));
        CUDA(cudaFree(dstat));CUDA(cudaFree(ref));CUDA(cudaFree(original));CUDA(cudaFree(base));CUDA(cudaFree(seq));CUDA(cudaFree(c));CUDA(cudaFree(b));
        CUDA(cudaFree(catnn));CUDA(cudaFree(cat));CUDA(cudaFree(ann));CUDA(cudaFree(a));
        BLAS(cublasDestroy(h));CUDA(cudaFree(workspace));CUDA(cudaStreamDestroy(stream));
        return 0;
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
