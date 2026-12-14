// Compile after the actual fattn-gemm.cu device functions.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <stdexcept>
#define CHECK_CUDA(op) do { auto e = (op); if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); } while (0)

template <typename T> __global__ void check_fill_scores(T * p, size_t n) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x)*blockDim.x) {
        unsigned v = unsigned(i) * 1664525u + 1013904223u;
        v ^= v >> 13;
        const float f = float(int(v % 4097) - 2048) / 512.0f;
        p[i] = fattn_gemm_store<T>(f);
    }
}
__global__ void check_fill_mask(half * p, int stride, int nt, int offset, int chunk, int mode) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < size_t(stride)*nt; i += size_t(gridDim.x)*blockDim.x) {
        const int j = i % stride, t = i / stride;
        float v = 0;
        if (mode == 0 && j > offset + t % chunk) v = -INFINITY;
        if (mode == 1) v = -INFINITY;
        if (mode == 2) {
            if (j % 17 == 0) v = -3.0f;
            if (j % 29 == 0 || t % 19 == 0) v = -INFINITY;
        }
        p[i] = __float2half(v);
    }
}
__global__ void check_fill_state(float * m, float * l, int n, int offset) {
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < n; i += gridDim.x*blockDim.x) {
        m[i] = offset == 0 ? -INFINITY : 8.0f + float(i % 31) / 8.0f;
        l[i] = offset == 0 ? 0.0f : float(1 + i % 127);
    }
}
template <typename T> __global__ void check_compare(const T * a, const T * b, size_t n, unsigned long long * result) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x)*blockDim.x) {
        const unsigned char * av = reinterpret_cast<const unsigned char *>(a + i);
        const unsigned char * bv = reinterpret_cast<const unsigned char *>(b + i);
        bool mismatch = false;
        for (int j = 0; j < sizeof(T); ++j) mismatch |= av[j] != bv[j];
        if (mismatch) atomicAdd(result, 1ULL);
        if (!isfinite(fattn_gemm_to_f(b[i]))) atomicAdd(result + 1, 1ULL);
    }
}
template <typename T> void inspect_difference(const char * label, const T * a, const T * b, size_t count, int nt, int chunk) {
    std::vector<T> av(count),bv(count);
    CHECK_CUDA(cudaMemcpy(av.data(),a,count*sizeof(T),cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(bv.data(),b,count*sizeof(T),cudaMemcpyDeviceToHost));
    size_t different=0; float maxabs=0;
    for(size_t i=0;i<count;++i) {
        if(std::memcmp(&av[i],&bv[i],sizeof(T))) {
            if(different<12) {
                unsigned ab=0,bb=0; std::memcpy(&ab,&av[i],sizeof(T)); std::memcpy(&bb,&bv[i],sizeof(T));
                std::fprintf(stderr,"%s i=%zu query=%zu head=%zu a=%.9g b=%.9g bits=%08x/%08x\n",
                    label,i,(i/chunk)%nt,(i/chunk)/nt,float(av[i]),float(bv[i]),ab,bb);
            }
            ++different;
            maxabs=std::max(maxabs,std::abs(float(av[i])-float(bv[i])));
        }
    }
    std::fprintf(stderr,"%s mismatches=%zu maxabs=%.9g\n",label,different,maxabs);
}
template <typename T> void run_case(int nt, int chunk, int offset, int mode) {
    const int nh = 4, stride = offset + chunk, states = nt*nh;
    const size_t scores = size_t(chunk)*states;
    T * S = nullptr, *P[2] = {};
    half * mask = nullptr;
    float * first = nullptr, *m[2] = {}, *l[2] = {}, *corr[2] = {};
    unsigned long long * errors = nullptr;
    CHECK_CUDA(cudaMalloc(&S, scores*sizeof(T)));
    CHECK_CUDA(cudaMalloc(&mask, size_t(stride)*nt*sizeof(half)));
    CHECK_CUDA(cudaMalloc(&first, nt*sizeof(float)));
    CHECK_CUDA(cudaMalloc(&errors, 2*sizeof(unsigned long long)));
    for (int i=0; i<2; ++i) {
        CHECK_CUDA(cudaMalloc(&P[i], scores*sizeof(T)));
        CHECK_CUDA(cudaMalloc(&m[i], states*sizeof(float)));
        CHECK_CUDA(cudaMalloc(&l[i], states*sizeof(float)));
        CHECK_CUDA(cudaMalloc(&corr[i], states*sizeof(float)));
    }
    check_fill_scores<<<256,256>>>(S, scores);
    check_fill_mask<<<256,256>>>(mask, stride, nt, offset, chunk, mode);
    fattn_gemm_mask_first_nz<256><<<nt,256>>>(mask, first, stride, stride);
    const dim3 grid(nt,nh,1);
    auto launch = [&](int i) {
        if (i) fattn_gemm_softmax<256,T,true><<<grid,256>>>(
            S,P[i],mask,first,m[i],l[i],corr[i],chunk,offset,nt,stride,int64_t(chunk)*nt);
        else fattn_gemm_softmax<256,T><<<grid,256>>>(
            S,P[i],mask,first,m[i],l[i],corr[i],chunk,offset,nt,stride,int64_t(chunk)*nt);
    };
    for (int i=0; i<2; ++i) {
        check_fill_state<<<64,256>>>(m[i],l[i],states,offset);
        launch(i);
    }
    CHECK_CUDA(cudaMemset(errors,0,2*sizeof(unsigned long long)));
    check_compare<<<256,256>>>(P[0],P[1],scores,errors);
    check_compare<<<64,256>>>(m[0],m[1],states,errors);
    check_compare<<<64,256>>>(l[0],l[1],states,errors);
    check_compare<<<64,256>>>(corr[0],corr[1],states,errors);
    unsigned long long err[2] = {};
    CHECK_CUDA(cudaMemcpy(err,errors,sizeof(err),cudaMemcpyDeviceToHost));
    if (err[0] || err[1]) {
        inspect_difference("P",P[0],P[1],scores,nt,chunk);
        inspect_difference("m",m[0],m[1],states,nt,1);
        inspect_difference("l",l[0],l[1],states,nt,1);
        inspect_difference("corr",corr[0],corr[1],states,nt,1);
        std::printf("{\"type_bytes\":%zu,\"queries\":%d,\"chunk\":%d,\"offset\":%d,\"mask\":%d,\"mismatch\":%llu,\"nonfinite\":%llu}\n",
                    sizeof(T),nt,chunk,offset,mode,err[0],err[1]);
        throw std::runtime_error("softmax parity failed");
    }
    cudaEvent_t start,stop;
    CHECK_CUDA(cudaEventCreate(&start)); CHECK_CUDA(cudaEventCreate(&stop));
    std::vector<float> ms[2];
    for (int rep=0; rep<12; ++rep) {
        for (int step=0; step<2; ++step) {
            const int i = (rep+step)&1;
            check_fill_state<<<64,256>>>(m[i],l[i],states,offset);
            CHECK_CUDA(cudaEventRecord(start));
            for (int j=0; j<10; ++j) launch(i);
            CHECK_CUDA(cudaEventRecord(stop)); CHECK_CUDA(cudaEventSynchronize(stop));
            float v; CHECK_CUDA(cudaEventElapsedTime(&v,start,stop));
            ms[i].push_back(v/10);
        }
    }
    for (auto & timings : ms) std::sort(timings.begin(),timings.end());
    std::printf("{\"type_bytes\":%zu,\"queries\":%d,\"chunk\":%d,\"offset\":%d,\"mask\":%d,\"compared_values\":%zu,\"mismatch\":%llu,\"nonfinite\":%llu,\"baseline_ms\":%.6f,\"reuse_ms\":%.6f}\n",
                sizeof(T),nt,chunk,offset,mode,scores+3*states,err[0],err[1],0.5f*(ms[0][5]+ms[0][6]),0.5f*(ms[1][5]+ms[1][6]));
    CHECK_CUDA(cudaEventDestroy(start)); CHECK_CUDA(cudaEventDestroy(stop));
    for (int i=1; i>=0; --i) {
        CHECK_CUDA(cudaFree(corr[i])); CHECK_CUDA(cudaFree(l[i])); CHECK_CUDA(cudaFree(m[i])); CHECK_CUDA(cudaFree(P[i]));
    }
    CHECK_CUDA(cudaFree(errors)); CHECK_CUDA(cudaFree(first)); CHECK_CUDA(cudaFree(mask)); CHECK_CUDA(cudaFree(S));
}
int main(int argc, char ** argv) {
    try {
        int count = 0; CHECK_CUDA(cudaGetDeviceCount(&count));
        cudaDeviceProp prop{}; CHECK_CUDA(cudaGetDeviceProperties(&prop,0));
        if (count != 1 || prop.pciBusID != 4 || prop.major != 6 || prop.minor != 0) throw std::runtime_error("primary SM60 only");
        if (argc > 1 && std::atoi(argv[1]) == 1) {
            run_case<float>(2048,2048,59392,0);
            return 0;
        }
        for (int nt : {128,512,1024,2048}) {
            for (int mode=0; mode<4; ++mode) {
                for (int offset : {0, 59392}) run_case<half>(nt,2048,offset,mode);
            }
        }
        for (int chunk : {1,127,255,257,1025,2047}) {
            for (int mode : {0,1,2,3}) {
                run_case<half>(128,chunk,8192,mode);
                run_case<float>(128,chunk,8192,mode);
            }
        }
        run_case<float>(2048,2048,59392,0);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr,"%s\n",e.what()); return 1;
    }
}
