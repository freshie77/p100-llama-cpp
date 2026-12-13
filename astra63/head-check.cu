// Compiled with the actual production and experimental device functions in scope.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define CHECK_CUDA(op) do { auto err = (op); if (err != cudaSuccess) { fprintf(stderr, "%s\n", cudaGetErrorString(err)); return 3; } } while(0)
int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    constexpr int rows = 248320, cols = 4096;
    int devices;
    CHECK_CUDA(cudaGetDeviceCount(&devices));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    if (devices != 1 || prop.pciBusID != 4 || prop.major != 6 || prop.minor != 0) return 4;
    FILE * f = fopen(argv[1], "rb");
    if (!f || fseek(f, atol(argv[2]), SEEK_SET)) return 5;
    nv_bfloat16 * w;
    float * a;
    float * out[2];
    CHECK_CUDA(cudaMalloc(&w, size_t(rows)*cols*2));
    CHECK_CUDA(cudaMalloc(&a, cols*4));
    for (int j=0; j<2; ++j) CHECK_CUDA(cudaMalloc(&out[j], rows*4));
    std::vector<unsigned short> buf(256*cols);
    for (int i=0; i<rows; i+=256) {
        if (fread(buf.data(), 2, buf.size(), f) != buf.size()) return 6;
        CHECK_CUDA(cudaMemcpy(w+size_t(i)*cols, buf.data(), buf.size()*2, cudaMemcpyHostToDevice));
    }
    fclose(f);
    std::vector<float> y(cols), ref(rows), opt(rows);
    std::mt19937 gen(7331);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    const uint3 one=init_fastdiv_values(1);
    const ggml_cuda_mm_fusion_args_device fusion{};
    for (int rep=-4; rep<40; ++rep) {
        for (auto & value : y) value=norm(gen);
        CHECK_CUDA(cudaMemcpy(a, y.data(), cols*4, cudaMemcpyHostToDevice));
        float ms[2]={};
        for (int step=0; step<2; ++step) {
            int j=(rep+4+step)%2;
            CHECK_CUDA(cudaEventRecord(start));
            if (!j) {
                mul_mat_vec_f<nv_bfloat16,float,1,256,false,false><<<rows,256,128>>>(
                    w,a,nullptr,fusion,out[0],cols/2,make_uint3(0,0,0),cols,cols/2,rows,
                    one,rows*cols,cols,rows,one,rows*cols,cols,rows,0);
            } else {
                gp100_qwen35_head<<<rows,256>>>((const nv_bfloat162 *)w,(const float2 *)a,out[1]);
            }
            CHECK_CUDA(cudaEventRecord(stop));
            CHECK_CUDA(cudaEventSynchronize(stop));
            CHECK_CUDA(cudaEventElapsedTime(&ms[j],start,stop));
        }
        CHECK_CUDA(cudaMemcpy(ref.data(),out[0],rows*4,cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(opt.data(),out[1],rows*4,cudaMemcpyDeviceToHost));
        int mismatch=0;
        for (int i=0;i<rows;++i) {
            if (!std::isfinite(opt[i]) || memcmp(&ref[i],&opt[i],4)) ++mismatch;
        }
        printf("{\"rep\":%d,\"baseline_ms\":%.6f,\"head_ms\":%.6f,\"logits\":%d,\"mismatch\":%d}\n",
               rep,ms[0],ms[1],rows,mismatch);
        if (mismatch) return 7;
    }
    return 0;
}
