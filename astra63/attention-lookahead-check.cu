// Actual attention device functions precede this independent pipeline check.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#define CUDA(op) do { auto e=(op); if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e)); } while(0)
#define BLAS(op) do { auto e=(op); if(e!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS failure"); } while(0)
template<class T> T * alloc(size_t n) { T * p; CUDA(cudaMalloc(&p,n*sizeof(T)));return p; }
template<class T> __global__ void fill_attn(T * p,size_t n,unsigned seed) {
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x) {
        unsigned v=unsigned(i)+seed;v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;
        p[i]=fattn_gemm_store<T>((float(v>>8)*(1.0f/8388608.0f)-1.0f)*1.7320508f);
    }
}
__global__ void mask_attn(half * p,int nt,int nkv,int mode) {
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<size_t(nt)*nkv;i+=size_t(gridDim.x)*blockDim.x) {
        const int j=i%nkv,t=i/nkv;
        float x=j>nkv-nt+t?-INFINITY:0;
        if(mode && j%97==0)x=-3;
        if(mode && t%31==0 && j%11==0)x=-INFINITY;
        p[i]=__float2half(x);
    }
}
__global__ void v_float(const half * a,float * b,size_t n) {
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x)b[i]=__half2float(a[i]);
}
struct Diff {double e2,r2;unsigned maxabs,different,nonfinite;};
__global__ void diff_attn(const float*a,const float*b,size_t n,Diff*o) {
    double e2=0,r2=0;float mx=0;unsigned diff=0,nf=0;
    for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=size_t(gridDim.x)*blockDim.x){
        double e=double(a[i])-b[i];e2+=e*e;r2+=double(b[i])*b[i];mx=fmaxf(mx,fabsf(a[i]-b[i]));
        diff+=__float_as_uint(a[i])!=__float_as_uint(b[i]);nf+=!isfinite(a[i]);
    }
    for(int d=16;d;d/=2){e2+=__shfl_down_sync(0xffffffffu,e2,d);r2+=__shfl_down_sync(0xffffffffu,r2,d);mx=fmaxf(mx,__shfl_down_sync(0xffffffffu,mx,d));diff+=__shfl_down_sync(0xffffffffu,diff,d);nf+=__shfl_down_sync(0xffffffffu,nf,d);}
    if((threadIdx.x&31)==0){atomicAdd(&o->e2,e2);atomicAdd(&o->r2,r2);atomicMax(&o->maxabs,__float_as_uint(mx));atomicAdd(&o->different,diff);atomicAdd(&o->nonfinite,nf);}
}
Diff compare_attn(const char*label,const float*a,const float*b,size_t count,int nt,int nkv,int mask_mode){
    Diff* d=alloc<Diff>(1);CUDA(cudaMemset(d,0,sizeof(Diff)));diff_attn<<<256,256>>>(a,b,count,d);
    Diff h{};CUDA(cudaMemcpy(&h,d,sizeof(h),cudaMemcpyDeviceToHost));CUDA(cudaFree(d));
    float mx;std::memcpy(&mx,&h.maxabs,4);
    std::printf("{\"comparison\":\"%s\",\"queries\":%d,\"context\":%d,\"mask\":%d,\"values\":%zu,\"different\":%u,\"nonfinite\":%u,\"nrmse\":%.9g,\"maxabs\":%.9g}\n",
        label,nt,nkv,mask_mode,count,h.different,h.nonfinite,std::sqrt(h.e2/std::max(h.r2,1e-100)),mx);
    if(h.nonfinite)throw std::runtime_error("nonfinite attention output");
    return h;
}
struct AttnStreams {
    cudaStream_t stream[4]{};
    cublasHandle_t blas[4]{};
    void* workspace[4]{};
    cudaEvent_t fork{},done[4]{};
    AttnStreams(){
        CUDA(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));
        for(int h=0;h<4;++h){
            CUDA(cudaStreamCreateWithFlags(&stream[h],cudaStreamNonBlocking));
            CUDA(cudaEventCreateWithFlags(&done[h],cudaEventDisableTiming));
            BLAS(cublasCreate(&blas[h]));BLAS(cublasSetMathMode(blas[h],CUBLAS_TF32_TENSOR_OP_MATH));
            BLAS(cublasSetStream(blas[h],stream[h]));
            workspace[h]=alloc<unsigned char>(4<<20);BLAS(cublasSetWorkspace(blas[h],workspace[h],4<<20));
        }
    }
    ~AttnStreams(){
        for(int h=0;h<4;++h){
            cublasDestroy(blas[h]);cudaFree(workspace[h]);cudaEventDestroy(done[h]);cudaStreamDestroy(stream[h]);
        }
        cudaEventDestroy(fork);
    }
};
float attention_run(cublasHandle_t blas,const float*Q,const half*K,const half*V,const float*V32,const half*mask,float*dst,int nt,int nkv,int mode,bool reuse=false,AttnStreams*workers=nullptr,void* main_workspace=nullptr){
    constexpr int D=256,nh=16,nhkv=4,gqa=4,chunk=2048;
    const int groups=(mode==1||mode>=3)?4:1,heads=groups*gqa;
    const bool fp32=mode==2;
    const bool lookahead=mode==5 && nt<=1024;
    // Mirror the engine's main-handle workspace reset and explicit lookahead binding.
    BLAS(cublasSetStream(blas,nullptr));
    if(lookahead){
        if(!main_workspace)throw std::runtime_error("lookahead needs independent main workspace");
        BLAS(cublasSetWorkspace(blas,main_workspace,4<<20));
    }
    half* q=alloc<half>(size_t(D)*nt*heads);
    half* S=fp32?nullptr:alloc<half>(size_t(chunk)*nt*heads);
    float* S32=fp32?alloc<float>(size_t(chunk)*nt*heads):nullptr;
    half* P=fp32?nullptr:alloc<half>(size_t(chunk)*nt*heads);
    float* P32=fp32?alloc<float>(size_t(chunk)*nt*heads):nullptr;
    float* O[2]={alloc<float>(size_t(D)*nt*heads),alloc<float>(size_t(D)*nt*heads)};
    half* tmp=fp32?nullptr:alloc<half>(size_t(D)*nt*heads);
    float* tmp32=fp32?alloc<float>(size_t(D)*nt*heads):nullptr;
    float *m=alloc<float>(nt*heads),*l=alloc<float>(nt*heads),*corr=alloc<float>(nt*heads),*first=alloc<float>(nt);
    cudaEvent_t start,stop;CUDA(cudaEventCreate(&start));CUDA(cudaEventCreate(&stop));CUDA(cudaEventRecord(start));
    fattn_gemm_mask_first_nz<256><<<nt,256>>>(mask,first,nkv,nkv);
    const half one=__float2half(1),zero=__float2half(0);const float fone=1,fzero=0;
    for(int kvh=0;kvh<nhkv;kvh+=groups){
        const dim3 grid(nt,heads,1);
        fattn_gemm_q_to_f16<<<grid,256>>>((const char*)Q,q,D,nt,nh*D*sizeof(float),D*sizeof(float),kvh*gqa,1.0f/64);
        float *cur=O[0],*next=O[1];CUDA(cudaMemsetAsync(cur,0,size_t(D)*nt*heads*4));CUDA(cudaMemsetAsync(l,0,nt*heads*4));
        fattn_gemm_fill<<<(nt*heads+255)/256,256>>>(m,-INFINITY,nt*heads);
        const auto qk_batch=[&](const half* keys,int count){
            BLAS(cublasGemmStridedBatchedEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,count,nt*gqa,D,
                &one,keys,CUDA_R_16F,D*nhkv,D,q,CUDA_R_16F,D,int64_t(D)*nt*gqa,
                &zero,S,CUDA_R_16F,count,int64_t(count)*nt*gqa,groups,CUBLAS_COMPUTE_16F,
                mode>=3?CUBLAS_GEMM_ALGO4:CUBLAS_GEMM_DEFAULT));
        };
        for(int c=0;c<nkv;c+=chunk){
            const int kc=std::min(chunk,nkv-c);
            const half *kp=K+size_t(c)*D*nhkv+kvh*D,*vp=V+size_t(c)*D*nhkv+kvh*D;
            if(mode==1||mode>=3){
                if(!lookahead||c==0)qk_batch(kp,kc);
            }else if(fp32){
                BLAS(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,kc,nt*gqa,D,
                    &fone,kp,CUDA_R_16F,D*nhkv,q,CUDA_R_16F,D,&fzero,S32,CUDA_R_32F,kc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            }else{
                BLAS(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,kc,nt*gqa,D,
                    &one,kp,CUDA_R_16F,D*nhkv,q,CUDA_R_16F,D,&zero,S,CUDA_R_16F,kc,CUBLAS_COMPUTE_16F,CUBLAS_GEMM_DEFAULT));
            }
            if(fp32)fattn_gemm_softmax<256,float><<<grid,256>>>(S32,P32,mask,first,m,l,corr,kc,c,nt,nkv,int64_t(kc)*nt);
            else if(reuse)fattn_gemm_softmax<256,half,true><<<grid,256>>>(S,P,mask,first,m,l,corr,kc,c,nt,nkv,int64_t(kc)*nt);
            else fattn_gemm_softmax<256,half><<<grid,256>>>(S,P,mask,first,m,l,corr,kc,c,nt,nkv,int64_t(kc)*nt);
            if(mode>=4){
                // All score/probability writes precede this event. Only the four
                // independent PV GEMMs fork; accumulation waits for every join.
                CUDA(cudaEventRecord(workers->fork));
                for(int h=0;h<groups;++h){
                    CUDA(cudaStreamWaitEvent(workers->stream[h],workers->fork,0));
                    BLAS(cublasGemmEx(workers->blas[h],CUBLAS_OP_N,CUBLAS_OP_N,D,nt*gqa,kc,
                        &one,vp+h*D,CUDA_R_16F,D*nhkv,P+size_t(h)*kc*nt*gqa,CUDA_R_16F,kc,
                        &zero,tmp+size_t(h)*D*nt*gqa,CUDA_R_16F,D,CUBLAS_COMPUTE_16F,CUBLAS_GEMM_ALGO4));
                    CUDA(cudaEventRecord(workers->done[h],workers->stream[h]));
                }
                if(lookahead && c+chunk<nkv){
                    const int next_c=c+chunk,next_count=std::min(chunk,nkv-next_c);
                    const half* next_keys=K+size_t(next_c)*D*nhkv+kvh*D;
                    qk_batch(next_keys,next_count);
                }
                for(int h=0;h<groups;++h)CUDA(cudaStreamWaitEvent(nullptr,workers->done[h],0));
            }else if(mode==3){
                for(int h=0;h<groups;++h){
                    BLAS(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,D,nt*gqa,kc,
                        &one,vp+h*D,CUDA_R_16F,D*nhkv,P+size_t(h)*kc*nt*gqa,CUDA_R_16F,kc,
                        &zero,tmp+size_t(h)*D*nt*gqa,CUDA_R_16F,D,CUBLAS_COMPUTE_16F,CUBLAS_GEMM_ALGO4));
                }
            }else if(mode==1){
                BLAS(cublasGemmStridedBatchedEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,D,nt*gqa,kc,
                    &one,vp,CUDA_R_16F,D*nhkv,D,P,CUDA_R_16F,kc,int64_t(kc)*nt*gqa,
                    &zero,tmp,CUDA_R_16F,D,int64_t(D)*nt*gqa,groups,CUBLAS_COMPUTE_16F,CUBLAS_GEMM_ALGO4));
            }else if(fp32){
                const float *v=V32+size_t(c)*D*nhkv+kvh*D;
                BLAS(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,D,nt*gqa,kc,
                    &fone,v,CUDA_R_32F,D*nhkv,P32,CUDA_R_32F,kc,&fzero,tmp32,CUDA_R_32F,D,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            }else{
                BLAS(cublasGemmEx(blas,CUBLAS_OP_N,CUBLAS_OP_N,D,nt*gqa,kc,
                    &one,vp,CUDA_R_16F,D*nhkv,P,CUDA_R_16F,kc,&zero,tmp,CUDA_R_16F,D,CUBLAS_COMPUTE_16F,CUBLAS_GEMM_ALGO4));
            }
            if(fp32)fattn_gemm_accum_O<float><<<grid,256>>>(cur,next,tmp32,corr,D,nt);
            else fattn_gemm_accum_O<half><<<grid,256>>>(cur,next,tmp,corr,D,nt);
            std::swap(cur,next);
        }
        fattn_gemm_finalize<<<grid,256>>>(cur,l,dst,D,nt,nh,kvh*gqa,D,D*nh);
    }
    if(lookahead)BLAS(cublasSetStream(blas,nullptr));
    CUDA(cudaEventRecord(stop));CUDA(cudaEventSynchronize(stop));float ms;CUDA(cudaEventElapsedTime(&ms,start,stop));
    CUDA(cudaEventDestroy(stop));CUDA(cudaEventDestroy(start));
    CUDA(cudaFree(first));CUDA(cudaFree(corr));CUDA(cudaFree(l));CUDA(cudaFree(m));
    CUDA(cudaFree(tmp32));CUDA(cudaFree(tmp));CUDA(cudaFree(O[1]));CUDA(cudaFree(O[0]));
    CUDA(cudaFree(P32));CUDA(cudaFree(P));CUDA(cudaFree(S32));CUDA(cudaFree(S));CUDA(cudaFree(q));
    return ms;
}
int main(int argc,char**argv){
    try{
        const int candidate_mode=argc>1?std::atoi(argv[1]):5;
        const bool reuse=argc>2?std::atoi(argv[2])!=0:true;
        if(candidate_mode!=5)throw std::runtime_error("candidate mode must be 5 (QK lookahead over streamed PV)");
        std::printf("{\"candidate_mode\":%d,\"baseline_mode\":4,\"score_reuse\":%s,\"strict_bitwise\":%s}\n",candidate_mode,reuse?"true":"false",candidate_mode>=3?"true":"false");
        int count;CUDA(cudaGetDeviceCount(&count));cudaDeviceProp prop{};CUDA(cudaGetDeviceProperties(&prop,0));
        if(count!=1||prop.pciBusID!=4||prop.major!=6||prop.minor!=0)throw std::runtime_error("primary SM60 only");
        cublasHandle_t h;BLAS(cublasCreate(&h));BLAS(cublasSetMathMode(h,CUBLAS_TF32_TENSOR_OP_MATH));
        void* workspace=alloc<unsigned char>(4<<20);BLAS(cublasSetWorkspace(h,workspace,4<<20));
        AttnStreams workers;
        for(int nt:{128,512,1024})for(int nkv:{8192,60000+nt}){
            constexpr int D=256,nh=16,nhkv=4;const size_t nq=size_t(D)*nt*nh,nk=size_t(D)*nkv*nhkv;
            float* Q=alloc<float>(nq);half*K=alloc<half>(nk),*V=alloc<half>(nk);float*V32=alloc<float>(nk);
            half*mask=alloc<half>(size_t(nt)*nkv);float*out[4]={alloc<float>(nq),alloc<float>(nq),alloc<float>(nq),alloc<float>(nq)};
            fill_attn<<<256,256>>>(Q,nq,71);fill_attn<<<256,256>>>(K,nk,13);fill_attn<<<256,256>>>(V,nk,103);
            v_float<<<256,256>>>(V,V32,nk);
            for(int mask_mode:{0,1}){
                mask_attn<<<256,256>>>(mask,nt,nkv,mask_mode);
                std::vector<float> times[2];
                for(int rep=0;rep<4;++rep)for(int step=0;step<2;++step){
                    const int mode=(rep+step)&1;
                    float ms=attention_run(h,Q,K,V,V32,mask,out[mode],nt,nkv,mode?candidate_mode:4,reuse,&workers,workspace);if(rep)times[mode].push_back(ms);
                }
                attention_run(h,Q,K,V,V32,mask,out[2],nt,nkv,2,false,&workers,workspace);
                attention_run(h,Q,K,V,V32,mask,out[3],nt,nkv,0,false,&workers,workspace);
                const Diff candidate=compare_attn("lookahead-vs-stream",out[1],out[0],nq,nt,nkv,mask_mode);
                const Diff original=compare_attn("lookahead-vs-original",out[1],out[3],nq,nt,nkv,mask_mode);
                compare_attn("stream-vs-fp32",out[0],out[2],nq,nt,nkv,mask_mode);
                compare_attn("lookahead-vs-fp32",out[1],out[2],nq,nt,nkv,mask_mode);
                for(auto&t:times)std::sort(t.begin(),t.end());
                std::printf("{\"queries\":%d,\"context\":%d,\"mask\":%d,\"stream_ms\":%.6f,\"lookahead_ms\":%.6f}\n",nt,nkv,mask_mode,times[0][1],times[1][1]);std::fflush(stdout);
                if(candidate.different || original.different)throw std::runtime_error("lookahead must match streamed and original attention bitwise");
            }
            for(auto*p:out)CUDA(cudaFree(p));CUDA(cudaFree(mask));CUDA(cudaFree(V32));CUDA(cudaFree(V));CUDA(cudaFree(K));CUDA(cudaFree(Q));
        }
        BLAS(cublasDestroy(h));CUDA(cudaFree(workspace));return 0;
    }catch(const std::exception&e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
