// Compile with the actual GP100 RMS prep, overlap guard and generic RMS kernel.
// Occupancy-constrained launches expose the unchanged kernel's alias hazard;
// only the standalone check uses extra dynamic shared memory.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#define CUDA(op) do { auto status = (op); if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); } while (0)

struct Difference {
    size_t bits = 0;
    size_t nonfinite = 0;
    double max_abs = 0;
};
static Difference compare(const std::vector<float> & a, const std::vector<float> & b) {
    Difference result;
    for (size_t i = 0; i < a.size(); ++i) {
        result.bits += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
        result.nonfinite += !std::isfinite(a[i]) || !std::isfinite(b[i]);
        result.max_abs = std::max(result.max_abs, std::abs(double(a[i]) - b[i]));
    }
    return result;
}

int main() {
    try {
        int devices;
        CUDA(cudaGetDeviceCount(&devices));
        cudaDeviceProp prop{};
        CUDA(cudaGetDeviceProperties(&prop, 0));
        if (devices != 1 || prop.pciBusID != 4 || prop.major != 6 || prop.minor != 0) {
            throw std::runtime_error("primary SM60 only");
        }
        cudaFuncAttributes attributes{};
        CUDA(cudaFuncGetAttributes(&attributes, gp100_rms_norm_mul_prep));
        const size_t constrained_shared = prop.sharedMemPerBlock - attributes.sharedSizeBytes;
        constexpr int K = 4096, repetitions = 30;
        bool ok = true;
        for (int rows : {1, 2, 8}) {
            const size_t elements = size_t(rows)*K, bytes = elements*sizeof(float);
            std::vector<float> input(elements), weights(K), fast_ref(elements), stock_ref(elements), observed(elements);
            for (size_t i = 0; i < elements; ++i) {
                uint32_t value = uint32_t(i) + 13;
                value ^= value >> 16; value *= 0x7feb352du; value ^= value >> 15;
                value *= 0x846ca68bu; value ^= value >> 16;
                input[i] = (float(value >> 8)*(1.0f/8388608.0f) - 1.0f)*(1.0f + float(i % 17));
            }
            for (int i = 0; i < K; ++i) weights[i] = 0.65f + float(i % 97)*(0.7f/96.0f);
            float * original, * alias, * out, * weight;
            half * y; float2 * ys; float * s16;
            CUDA(cudaMalloc(&original, bytes));
            CUDA(cudaMalloc(&alias, bytes + 64));
            CUDA(cudaMalloc(&out, bytes));
            CUDA(cudaMalloc(&weight, K*sizeof(float)));
            CUDA(cudaMalloc(&y, elements*sizeof(half)));
            CUDA(cudaMalloc(&ys, elements/32*sizeof(float2)));
            CUDA(cudaMalloc(&s16, elements/16*sizeof(float)));
            CUDA(cudaMemcpy(original, input.data(), bytes, cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(weight, weights.data(), K*sizeof(float), cudaMemcpyHostToDevice));
            const dim3 grid((K/32 + 3)/4, rows);
            auto fast = [&](const float * x, float * dst, size_t shared) {
                gp100_rms_norm_mul_prep<<<grid, 128, shared>>>(x, weight, dst, y, ys, s16, K, 1e-6f, K);
                CUDA(cudaGetLastError());
            };
            auto stock = [&](const float * x, float * dst) {
                rms_norm_f32<1024, true><<<dim3(rows, 1, 1), 1024, 32*sizeof(float)>>>(
                    x, dst, K, K, elements, elements, 1e-6f, weight, 0, 0, 0,
                    init_fastdiv_values(K), init_fastdiv_values(1), init_fastdiv_values(1), init_fastdiv_values(1));
                CUDA(cudaGetLastError());
            };
            const bool disjoint = !gp100_byte_ranges_overlap(out, bytes, original, bytes);
            const bool exact_overlap = gp100_byte_ranges_overlap(alias, bytes, alias, bytes);
            const bool partial_overlap = gp100_byte_ranges_overlap(alias + 4, bytes, alias, bytes);
            const bool adjacent = gp100_byte_ranges_overlap(alias + elements, 16, alias, bytes);
            const bool weight_overlap = gp100_byte_ranges_overlap(weight, K*sizeof(float), weight, K*sizeof(float));
            if (!disjoint || !exact_overlap || !partial_overlap || adjacent || !weight_overlap) ok = false;
            fast(original, out, 0);
            CUDA(cudaMemcpy(fast_ref.data(), out, bytes, cudaMemcpyDeviceToHost));
            stock(original, out);
            CUDA(cudaMemcpy(stock_ref.data(), out, bytes, cudaMemcpyDeviceToHost));
            const auto arithmetic = compare(fast_ref, stock_ref);

            for (size_t shared : {size_t(0), constrained_shared}) {
                size_t raw_bad_runs = 0, raw_max_bits = 0, guarded_bad_runs = 0, disjoint_bad_runs = 0;
                double raw_max_abs = 0;
                for (int repetition = 0; repetition < repetitions; ++repetition) {
                    CUDA(cudaMemcpy(alias, input.data(), bytes, cudaMemcpyHostToDevice));
                    fast(alias, alias, shared);
                    CUDA(cudaMemcpy(observed.data(), alias, bytes, cudaMemcpyDeviceToHost));
                    const auto raw = compare(fast_ref, observed);
                    raw_bad_runs += raw.bits != 0 || raw.nonfinite != 0;
                    raw_max_bits = std::max(raw_max_bits, raw.bits);
                    raw_max_abs = std::max(raw_max_abs, raw.max_abs);

                    CUDA(cudaMemcpy(alias, input.data(), bytes, cudaMemcpyHostToDevice));
                    if (gp100_byte_ranges_overlap(alias, bytes, alias, bytes)) stock(alias, alias);
                    else fast(alias, alias, shared);
                    CUDA(cudaMemcpy(observed.data(), alias, bytes, cudaMemcpyDeviceToHost));
                    const auto guarded = compare(stock_ref, observed);
                    guarded_bad_runs += guarded.bits != 0 || guarded.nonfinite != 0;

                    fast(original, out, shared);
                    CUDA(cudaMemcpy(observed.data(), out, bytes, cudaMemcpyDeviceToHost));
                    const auto separate = compare(fast_ref, observed);
                    disjoint_bad_runs += separate.bits != 0 || separate.nonfinite != 0;
                }
                std::printf("{\"K\":%d,\"rows\":%d,\"repetitions\":%d,\"dynamic_shared_bytes\":%zu,"
                            "\"raw_alias_bad_runs\":%zu,\"raw_alias_max_different_bits\":%zu,\"raw_alias_max_abs\":%.9g,"
                            "\"guarded_alias_bad_runs\":%zu,\"disjoint_bad_runs\":%zu,"
                            "\"fast_vs_generic_different_bits\":%zu,\"fast_vs_generic_max_abs\":%.9g}\n",
                            K, rows, repetitions, shared, raw_bad_runs, raw_max_bits, raw_max_abs,
                            guarded_bad_runs, disjoint_bad_runs, arithmetic.bits, arithmetic.max_abs);
                std::fflush(stdout);
                if (guarded_bad_runs || disjoint_bad_runs) ok = false;
            }
            CUDA(cudaFree(s16)); CUDA(cudaFree(ys)); CUDA(cudaFree(y)); CUDA(cudaFree(weight));
            CUDA(cudaFree(out)); CUDA(cudaFree(alias)); CUDA(cudaFree(original));
        }
        return ok ? 0 : 2;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 3;
    }
}
