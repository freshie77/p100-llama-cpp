// Standalone hypothesis test. Original kernels are extracted unchanged from
// convert.cu by compile-dequant-swizzle-check.sh and placed before this file.
// Only shared-memory addresses differ in the Q4 variant; arithmetic is retained.
static __global__ void gp100_dequantize_q4_K_nn_swizzle(
        const block_q4_K * __restrict__ x, half * __restrict__ y, int m, int k) {
    __shared__ __align__(8) half tile[16][260];
    const int row_local = threadIdx.x / 32;
    const int tid = threadIdx.x % 32, il = tid / 8, ir = tid % 8;
    const int row = 16 * blockIdx.x + row_local;
    const int ib = row * (k / QK_K) + blockIdx.y;
    const float dall = __low2half(x[ib].dm), dmin = __high2half(x[ib].dm);
    uint8_t sc, min;
    get_scale_min_k4(2 * il, x[ib].scales, sc, min);
    const float d1 = dall * sc, m1 = dmin * min;
    get_scale_min_k4(2 * il + 1, x[ib].scales, sc, min);
    const float d2 = dall * sc, m2 = dmin * min;
    const uint32_t q = *reinterpret_cast<const uint32_t *>(x[ib].qs + 32 * il + 4 * ir);
    const int low_col = 64 * il + 4 * ir, high_col = low_col + 32;
    half * low = tile[row_local] + (low_col ^ ((low_col & 64) >> 1));
    half * high = tile[row_local] + (high_col ^ ((high_col & 64) >> 1));
    *reinterpret_cast<uint2 *>(low) = make_uint2(gp100_q4k_pair(q,0,d1,m1), gp100_q4k_pair(q,16,d1,m1));
    *reinterpret_cast<uint2 *>(high) = make_uint2(gp100_q4k_pair(q,4,d2,m2), gp100_q4k_pair(q,20,d2,m2));
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * 256 / 2; i += blockDim.x) {
        const int pair = i % 8, col = i / 8;
        const int shared_col = col ^ ((col & 64) >> 1);
        const uint32_t bits = uint32_t(__half_as_ushort(tile[2*pair][shared_col])) |
            (uint32_t(__half_as_ushort(tile[2*pair+1][shared_col])) << 16);
        *reinterpret_cast<uint32_t *>(y + (256 * blockIdx.y + col) * m + 16 * blockIdx.x + 2 * pair) = bits;
    }
}

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <array>
#include <algorithm>
#include <stdexcept>

#define CUDA_SW(op) do { auto err = (op); if (err != cudaSuccess) \
    throw std::runtime_error(cudaGetErrorString(err)); } while (0)

__global__ void check_swizzle_outputs(
        const half * ref, const half * nn, const half * alternative,
        int m, int k, unsigned long long * result) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size_t(m) * k; i += size_t(gridDim.x) * blockDim.x) {
        const size_t row = i / k, col = i % k, transposed = col * m + row;
        const unsigned short a = __half_as_ushort(ref[i]);
        const unsigned short b = __half_as_ushort(nn[transposed]);
        const unsigned short c = __half_as_ushort(alternative[transposed]);
        if (!isfinite(__half2float(ref[i]))) atomicAdd(result + 0, 1ULL);
        if (a != b) atomicAdd(result + 1, 1ULL);
        if (!isfinite(__half2float(nn[transposed]))) atomicAdd(result + 2, 1ULL);
        if (a != c) atomicAdd(result + 3, 1ULL);
        if (!isfinite(__half2float(alternative[transposed]))) atomicAdd(result + 4, 1ULL);
        if (b != c) atomicAdd(result + 5, 1ULL);
    }
}

static double median(const std::vector<float> & values) {
    std::vector<float> sorted(values);
    std::sort(sorted.begin(), sorted.end());
    return (double(sorted[sorted.size()/2 - 1]) + sorted[sorted.size()/2]) / 2;
}

int main(int argc, char ** argv) {
    try {
        if (argc != 6) throw std::runtime_error("model offset m k type required");
        const size_t offset = std::strtoull(argv[2], nullptr, 10);
        const int m = std::atoi(argv[3]), k = std::atoi(argv[4]), type = std::atoi(argv[5]);
        if ((type != 12 && type != 14) || m <= 0 || m % 16 || k <= 0 || k % 256)
            throw std::runtime_error("invalid shape/type");
        int devices = 0;
        CUDA_SW(cudaGetDeviceCount(&devices));
        if (devices != 1) throw std::runtime_error("exactly one visible device required");
        cudaDeviceProp prop{};
        CUDA_SW(cudaGetDeviceProperties(&prop, 0));
        if (prop.pciBusID != 4 || prop.major != 6 || prop.minor != 0)
            throw std::runtime_error("primary SM60 only");

        const size_t n = size_t(m) * k, nb = n / QK_K;
        const size_t input_bytes = nb * (type == 12 ? sizeof(block_q4_K) : sizeof(block_q6_K));
        FILE * f = std::fopen(argv[1], "rb");
        if (!f || fseeko(f, offset, SEEK_SET)) throw std::runtime_error("model read failed");
        std::vector<unsigned char> host(input_bytes);
        if (std::fread(host.data(), 1, input_bytes, f) != input_bytes)
            throw std::runtime_error("model tensor short read");
        std::fclose(f);

        void * src = nullptr;
        half * ref = nullptr, * nn = nullptr, * alternative = nullptr;
        unsigned long long * counts = nullptr;
        CUDA_SW(cudaMalloc(&src, input_bytes));
        CUDA_SW(cudaMalloc(&ref, n * sizeof(half)));
        CUDA_SW(cudaMalloc(&nn, n * sizeof(half)));
        CUDA_SW(cudaMalloc(&alternative, n * sizeof(half)));
        CUDA_SW(cudaMalloc(&counts, 6 * sizeof(unsigned long long)));
        CUDA_SW(cudaMemcpy(src, host.data(), input_bytes, cudaMemcpyHostToDevice));

        // Share the NN destination during timing to eliminate allocation-position
        // bias. Separate destinations above are used for exhaustive validation.
        auto run = [&](int which, bool timed) {
            half * out = (which == 2 && !timed) ? alternative : nn;
            if (type == 12) {
                if (which == 0)
                    gp100_dequantize_q4_K_vector<<<(nb + 7)/8, 256>>>(src, ref, nb);
                else if (which == 1)
                    gp100_dequantize_q4_K_nn<<<dim3(m/16, k/256), 512>>>(
                        static_cast<const block_q4_K *>(src), out, m, k);
                else
                    gp100_dequantize_q4_K_nn_swizzle<<<dim3(m/16, k/256), 512>>>(
                        static_cast<const block_q4_K *>(src), out, m, k);
            } else {
                if (which == 0)
                    dequantize_block_q6_K<half><<<nb, 64>>>(src, ref);
                else
                    gp100_dequantize_q6_K_nn<<<dim3(m/16, k/256), 1024>>>(
                        static_cast<const block_q6_K *>(src), out, m, k);
            }
            CUDA_SW(cudaGetLastError());
        };

        for (int which = 0; which < 3; ++which) run(which, false);
        CUDA_SW(cudaMemset(counts, 0, 6 * sizeof(unsigned long long)));
        check_swizzle_outputs<<<1024, 256>>>(ref, nn, alternative, m, k, counts);
        CUDA_SW(cudaGetLastError());
        unsigned long long bad[6]{};
        CUDA_SW(cudaMemcpy(bad, counts, sizeof(bad), cudaMemcpyDeviceToHost));
        bool failed = false;
        for (auto value : bad) failed = failed || value != 0;

        constexpr int reps = 24, inner = 10;
        const int order[6][3] = {
            {0,1,2}, {1,2,0}, {2,0,1}, {2,1,0}, {1,0,2}, {0,2,1}
        };
        cudaEvent_t start, stop;
        CUDA_SW(cudaEventCreate(&start));
        CUDA_SW(cudaEventCreate(&stop));
        std::vector<float> timings[3];
        if (!failed) {
            for (int warm = 0; warm < 10; ++warm)
                for (int which = 0; which < 3; ++which) run(which, true);
            CUDA_SW(cudaDeviceSynchronize());
            for (int rep = 0; rep < reps; ++rep) {
                for (int position = 0; position < 3; ++position) {
                    const int which = order[rep % 6][position];
                    CUDA_SW(cudaEventRecord(start));
                    for (int j = 0; j < inner; ++j) run(which, true);
                    CUDA_SW(cudaEventRecord(stop));
                    CUDA_SW(cudaEventSynchronize(stop));
                    float ms = 0;
                    CUDA_SW(cudaEventElapsedTime(&ms, start, stop));
                    timings[which].push_back(ms / inner);
                }
            }
        }

        std::printf("{\"kind\":\"actual_weight_dequant_swizzle\",\"type\":%d,"
                    "\"m\":%d,\"k\":%d,\"values\":%zu,\"input_bytes\":%zu,"
                    "\"output_bytes\":%zu,\"logical_input_plus_output_bytes\":%zu,"
                    "\"swizzle_applied\":%s,\"timing_nn_destination_shared\":true,"
                    "\"reference_nonfinite\":%llu,\"nn_mismatch\":%llu,"
                    "\"nn_nonfinite\":%llu,\"swizzled_nn_mismatch\":%llu,"
                    "\"swizzled_nn_nonfinite\":%llu,\"nn_vs_swizzled_mismatch\":%llu,"
                    "\"all_outputs_bitwise_equal\":%s,\"reps\":%d,\"inner\":%d",
                    type, m, k, n, input_bytes, n * sizeof(half),
                    input_bytes + n * sizeof(half), type == 12 ? "true" : "false",
                    bad[0], bad[1], bad[2], bad[3], bad[4], bad[5],
                    failed ? "false" : "true", reps, inner);
        if (!failed) {
            std::printf(",\"baseline_ms\":%.6f,\"nn_ms\":%.6f,\"swizzled_nn_ms\":%.6f,"
                        "\"nn_minus_swizzled_ms\":%.6f,\"nn_over_swizzled\":%.8f",
                        median(timings[0]), median(timings[1]), median(timings[2]),
                        median(timings[1]) - median(timings[2]),
                        median(timings[1]) / median(timings[2]));
            const char * labels[3] = {"baseline_samples_ms", "nn_samples_ms", "swizzled_nn_samples_ms"};
            for (int which = 0; which < 3; ++which) {
                std::printf(",\"%s\":[", labels[which]);
                for (size_t i = 0; i < timings[which].size(); ++i)
                    std::printf("%s%.6f", i ? "," : "", timings[which][i]);
                std::printf("]");
            }
        }
        std::printf("}\n");
        CUDA_SW(cudaEventDestroy(start));
        CUDA_SW(cudaEventDestroy(stop));
        CUDA_SW(cudaFree(counts));
        CUDA_SW(cudaFree(alternative));
        CUDA_SW(cudaFree(nn));
        CUDA_SW(cudaFree(ref));
        CUDA_SW(cudaFree(src));
        return failed ? 2 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
