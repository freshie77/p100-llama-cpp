// Adapted from Joshua Farrell's Foundry dense GEMM diagnostic; current single-GPU 9B shapes.
// Actual dense Qwen tensor-split GEMM shapes on GP100. Diagnostic only:
// synthetic output checks do not substitute for model correctness or TTFT.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
static void blas(cublasStatus_t s) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS setup/reference failed");
}
__global__ void fill(half * p, size_t n, unsigned seed) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x) {
        unsigned x = unsigned(i) + seed;
        x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16;
        p[i] = __float2half(float(int(x % 31) - 15) / 128.0f);
    }
}
__global__ void error_max(const half * p, const half * ref, size_t n, unsigned * out) {
    float v = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += size_t(blockDim.x) * gridDim.x)
    {
        float delta = fabsf(__half2float(p[i]) - __half2float(ref[i]));
        v = fmaxf(v, isfinite(delta) ? delta : INFINITY);
    }
    atomicMax(out, __float_as_uint(v));
}
struct Shape { int m, k; };
__global__ void transpose_weights(const half * src, half * dst, int m, int k) {
    __shared__ half tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8) {
        if (x < k && y + j < m) tile[threadIdx.y+j][threadIdx.x] = src[size_t(y+j)*k+x];
    }
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8) {
        if (x < m && y + j < k) dst[size_t(y+j)*m+x] = tile[threadIdx.x][threadIdx.y+j];
    }
}
int main(int argc, char ** argv) {
    try {
        int gpu = argc > 1 ? std::atoi(argv[1]) : 0;
        int n = argc > 2 ? std::atoi(argv[2]) : 2044;
        const bool nn = argc > 3 && std::string(argv[3]) == "nn";
        if (gpu < 0 || gpu > 1 || n < 1 || n > 8192) throw std::runtime_error("invalid GPU or token count");
        check(cudaSetDevice(gpu));
        cudaDeviceProp prop; check(cudaGetDeviceProperties(&prop, gpu));
        if (prop.major != 6 || prop.minor != 0) throw std::runtime_error("this probe targets the two P100s only");
        cudaStream_t stream; check(cudaStreamCreate(&stream));
        cublasHandle_t h; blas(cublasCreate(&h));
        blas(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
        blas(cublasSetStream(h, stream));
        void * workspace; check(cudaMalloc(&workspace, 4 << 20));
        blas(cublasSetWorkspace(h, workspace, 4 << 20));
        cudaEvent_t start, end; check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
        half one = __float2half(1), zero = __float2half(0);
        std::vector<int> algos = {99, -1};
        for (int a = 0; a < 24; ++a) algos.push_back(a);
        algos.push_back(99); // Bracket the sweep with another default measurement.
        std::printf("gpu,m,n,k,algo,status,median_ms,max_abs_vs_default\n");
        for (Shape s : {Shape{12288,4096}, {4096,12288}, {8192,4096}, {4096,4096}, {1024,4096}, {32,4096}}) {
            half *a, *b, *c, *ref, *at = nullptr; unsigned *err;
            const size_t na = size_t(s.m)*s.k, nb = size_t(n)*s.k, nc = size_t(s.m)*n;
            check(cudaMalloc(&a, na*2)); check(cudaMalloc(&b, nb*2));
            check(cudaMalloc(&c, nc*2)); check(cudaMalloc(&ref, nc*2)); check(cudaMalloc(&err, 4));
            fill<<<256,256,0,stream>>>(a,na,13); fill<<<256,256,0,stream>>>(b,nb,71);
            float transpose_ms = 0;
            if (nn) {
                check(cudaMalloc(&at, na*2));
                check(cudaEventRecord(start,stream));
                for (int i = 0; i < 20; ++i)
                    transpose_weights<<<dim3((s.k+31)/32,(s.m+31)/32),dim3(32,8),0,stream>>>(a,at,s.m,s.k);
                check(cudaEventRecord(end,stream)); check(cudaEventSynchronize(end));
                check(cudaEventElapsedTime(&transpose_ms,start,end)); transpose_ms /= 20;
                std::fprintf(stderr,"NN transpose gpu=%d m=%d k=%d ms=%.6f; reference TN algorithm3\n",gpu,s.m,s.k,transpose_ms);
            }
            auto gemm = [&](int algo, half * dst) {
                const bool reference = nn && dst == ref;
                return cublasGemmEx(h,nn && !reference ? CUBLAS_OP_N : CUBLAS_OP_T,CUBLAS_OP_N,s.m,n,s.k,
                    &one,nn && !reference ? at : a,CUDA_R_16F,nn && !reference ? s.m : s.k,
                    b,CUDA_R_16F,s.k,&zero,dst,CUDA_R_16F,s.m,
                    CUBLAS_COMPUTE_16F,static_cast<cublasGemmAlgo_t>(reference ? 3 : algo));
            };
            for (int warm = 0; warm < 50; ++warm) blas(gemm(99,ref));
            check(cudaStreamSynchronize(stream));
            auto time_reference = [&] {
                std::vector<float> timings;
                for (int r = 0; r < 7; ++r) {
                    check(cudaEventRecord(start, stream));
                    for (int i = 0; i < 5; ++i) blas(gemm(99, ref));
                    check(cudaEventRecord(end, stream));
                    check(cudaEventSynchronize(end));
                    float elapsed;
                    check(cudaEventElapsedTime(&elapsed, start, end));
                    timings.push_back(elapsed / 5);
                }
                std::sort(timings.begin(), timings.end());
                return timings[3];
            };
            if (nn) std::fprintf(stderr, "TN3 control before gpu=%d m=%d n=%d k=%d median_ms=%.6f\n",
                                 gpu, s.m, n, s.k, time_reference());
            for (int algo : algos) {
                cublasStatus_t status = gemm(algo,c);
                if (status != CUBLAS_STATUS_SUCCESS) {
                    std::printf("%d,%d,%d,%d,%d,%d,,\n",gpu,s.m,n,s.k,algo,int(status));
                    continue;
                }
                check(cudaStreamSynchronize(stream));
                check(cudaMemsetAsync(err,0,4,stream));
                error_max<<<256,256,0,stream>>>(c,ref,nc,err);
                float max_error; check(cudaMemcpyAsync(&max_error,err,4,cudaMemcpyDeviceToHost,stream));
                check(cudaStreamSynchronize(stream));
                std::vector<float> timings;
                for (int r = 0; r < 5; ++r) {
                    check(cudaEventRecord(start,stream));
                    for (int i = 0; i < 3; ++i) blas(gemm(algo,c));
                    check(cudaEventRecord(end,stream)); check(cudaEventSynchronize(end));
                    float elapsed; check(cudaEventElapsedTime(&elapsed,start,end)); timings.push_back(elapsed/3);
                }
                std::sort(timings.begin(),timings.end());
                std::printf("%d,%d,%d,%d,%d,0,%.6f,%.9g\n",gpu,s.m,n,s.k,algo,timings[2],max_error);
            }
            if (nn) std::fprintf(stderr, "TN3 control after gpu=%d m=%d n=%d k=%d median_ms=%.6f\n",
                                 gpu, s.m, n, s.k, time_reference());
            check(cudaFree(a)); check(cudaFree(b)); check(cudaFree(c)); check(cudaFree(ref)); check(cudaFree(err));
            if (at) check(cudaFree(at));
        }
        check(cudaEventDestroy(start)); check(cudaEventDestroy(end)); blas(cublasDestroy(h));
        check(cudaFree(workspace)); check(cudaStreamDestroy(stream));
    } catch (const std::exception & e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
