#include "baseline-kernel.cuh"
#include "mmvf-gp100-bf16-head.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static constexpr int HEAD_K = 4096;
static constexpr int HEAD_ROWS = 248320;
static constexpr size_t HEAD_BYTES = size_t(HEAD_K) * HEAD_ROWS * sizeof(nv_bfloat16);

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(e));
    }
}

static void launch_reference(const nv_bfloat16 * w, const float * x, float * y, cudaStream_t stream) {
    const ggml_cuda_mm_fusion_args_device fusion{};
    const uint3 one = make_uint3(1, 0, 1);
    mul_mat_vec_f<nv_bfloat16, float, 1, 256, false, false>
        <<<HEAD_ROWS, 256, 32 * sizeof(float), stream>>>(
            w, x, nullptr, fusion, y, HEAD_K / 2, make_uint3(0, 0, 0),
            HEAD_K, HEAD_K / 2, HEAD_ROWS, one, HEAD_K * HEAD_ROWS, HEAD_K, HEAD_ROWS,
            one, HEAD_K * HEAD_ROWS, HEAD_K, HEAD_ROWS, 0);
}

static void launch_candidate(const nv_bfloat16 * w, const float * x, float * y, cudaStream_t stream) {
    ggml_cuda_gp100_bf16_head_kernel<<<HEAD_ROWS, 256, 0, stream>>>(w, x, y);
}

static void print_times(const std::vector<float> & values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << values[i];
    }
    std::cout << ']';
}

int main(int argc, char ** argv) {
    try {
        if (argc < 3 || argc > 4) {
            throw std::runtime_error("usage: bf16-head-bench MODEL_GGUF OUTPUT_WEIGHT_BYTE_OFFSET [REPEATS]");
        }
        const uint64_t offset = std::stoull(argv[2]);
        const int repeats = argc == 4 ? std::stoi(argv[3]) : 21;
        if (repeats < 3 || repeats > 101) throw std::runtime_error("repeats must be 3..101");

        int devices = 0;
        check(cudaGetDeviceCount(&devices));
        if (devices != 1) throw std::runtime_error("expose only the primary P100 by CUDA_VISIBLE_DEVICES");
        cudaDeviceProp props{};
        check(cudaGetDeviceProperties(&props, 0));
        char bus[64]{};
        check(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
        if (props.major != 6 || props.minor != 0 || std::string(bus) != "0000:04:00.0") {
            throw std::runtime_error("benchmark requires the primary P100 at 0000:04:00.0");
        }

        const int fd = open(argv[1], O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open GGUF");
        struct stat st{};
        if (fstat(fd, &st) != 0 || offset > uint64_t(st.st_size) ||
            HEAD_BYTES > uint64_t(st.st_size) - offset) {
            close(fd);
            throw std::runtime_error("head range outside model file");
        }
        void * mapping = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapping == MAP_FAILED) throw std::runtime_error("cannot mmap GGUF");

        nv_bfloat16 * weights = nullptr;
        float * input = nullptr;
        float * baseline = nullptr;
        float * candidate = nullptr;
        check(cudaMalloc(&weights, HEAD_BYTES));
        check(cudaMalloc(&input, HEAD_K * sizeof(float)));
        check(cudaMalloc(&baseline, HEAD_ROWS * sizeof(float)));
        check(cudaMalloc(&candidate, HEAD_ROWS * sizeof(float)));
        check(cudaMemcpy(weights, static_cast<const char *>(mapping) + offset, HEAD_BYTES, cudaMemcpyHostToDevice));
        munmap(mapping, st.st_size);

        cudaStream_t stream{};
        cudaEvent_t begin{}, end{};
        check(cudaStreamCreate(&stream));
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        cudaFuncAttributes ref_attributes{}, candidate_attributes{};
        check(cudaFuncGetAttributes(&ref_attributes, mul_mat_vec_f<nv_bfloat16, float, 1, 256, false, false>));
        check(cudaFuncGetAttributes(&candidate_attributes, ggml_cuda_gp100_bf16_head_kernel));
        std::cout << std::setprecision(9)
                  << "{\"type\":\"configuration\",\"gpu\":\"" << props.name
                  << "\",\"pci_bus\":\"" << bus
                  << "\",\"head_offset\":" << offset << ",\"weight_bytes\":" << HEAD_BYTES
                  << ",\"repeats\":" << repeats
                  << ",\"baseline_registers\":" << ref_attributes.numRegs
                  << ",\"candidate_registers\":" << candidate_attributes.numRegs
                  << ",\"baseline_static_shared_bytes\":" << ref_attributes.sharedSizeBytes
                  << ",\"baseline_dynamic_shared_bytes\":128"
                  << ",\"candidate_static_shared_bytes\":" << candidate_attributes.sharedSizeBytes
                  << ",\"baseline_local_bytes\":" << ref_attributes.localSizeBytes
                  << ",\"candidate_local_bytes\":" << candidate_attributes.localSizeBytes << "}\n";

        std::vector<float> host_x(HEAD_K), host_ref(HEAD_ROWS), host_candidate(HEAD_ROWS);
        const std::vector<std::string> cases{"uniform", "normal", "outliers", "tiny", "zero", "alternating"};
        bool failed = false;
        for (size_t ci = 0; ci < cases.size(); ++ci) {
            const uint32_t seed = 0x13579bdfu + uint32_t(ci);
            std::mt19937 random(seed);
            std::uniform_real_distribution<float> uniform(-2.0f, 2.0f);
            std::normal_distribution<float> normal(0.0f, 1.0f);
            for (int i = 0; i < HEAD_K; ++i) {
                float value = cases[ci] == "normal" ? normal(random) : uniform(random);
                if (cases[ci] == "outliers" && i % 31 == 0) value *= 32768.0f;
                if (cases[ci] == "tiny") value *= 1.0e-30f;
                if (cases[ci] == "zero") value = 0.0f;
                if (cases[ci] == "alternating") value = (i % 2 ? -1.0f : 1.0f) * (i % 17 + 1);
                host_x[i] = value;
            }
            uint64_t activation_hash = 1469598103934665603ULL;
            for (unsigned char value : std::vector<unsigned char>(
                    reinterpret_cast<unsigned char *>(host_x.data()),
                    reinterpret_cast<unsigned char *>(host_x.data()) + host_x.size() * sizeof(float))) {
                activation_hash = (activation_hash ^ value) * 1099511628211ULL;
            }
            check(cudaMemcpyAsync(input, host_x.data(), HEAD_K * sizeof(float), cudaMemcpyHostToDevice, stream));
            auto timed = [&](bool selected) {
                check(cudaEventRecord(begin, stream));
                if (selected) launch_candidate(weights, input, candidate, stream);
                else launch_reference(weights, input, baseline, stream);
                check(cudaGetLastError());
                check(cudaEventRecord(end, stream));
                check(cudaEventSynchronize(end));
                float elapsed = 0.0f;
                check(cudaEventElapsedTime(&elapsed, begin, end));
                return elapsed;
            };
            const float first_ref = timed(false);
            const float first_candidate = timed(true);
            check(cudaMemcpy(host_ref.data(), baseline, HEAD_ROWS * sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(host_candidate.data(), candidate, HEAD_ROWS * sizeof(float), cudaMemcpyDeviceToHost));

            size_t mismatch = 0, nonfinite = 0;
            double max_abs = 0.0, max_rel = 0.0;
            for (int i = 0; i < HEAD_ROWS; ++i) {
                if (std::memcmp(&host_ref[i], &host_candidate[i], sizeof(float)) != 0) ++mismatch;
                if (!std::isfinite(host_ref[i]) || !std::isfinite(host_candidate[i])) ++nonfinite;
                const double error = std::abs(double(host_ref[i]) - host_candidate[i]);
                max_abs = std::max(max_abs, error);
                max_rel = std::max(max_rel, error / std::max(std::abs(double(host_ref[i])), 1.0e-20));
            }
            failed = failed || mismatch != 0 || nonfinite != 0;
            for (int warm = 0; warm < 3; ++warm) {
                timed(false);
                timed(true);
            }
            std::vector<float> reference_times, candidate_times;
            for (int repeat = 0; repeat < repeats; ++repeat) {
                if (repeat % 2 == 0) {
                    reference_times.push_back(timed(false));
                    candidate_times.push_back(timed(true));
                } else {
                    candidate_times.push_back(timed(true));
                    reference_times.push_back(timed(false));
                }
            }
            std::cout << "{\"type\":\"case\",\"case\":\"" << cases[ci] << "\",\"seed\":" << seed
                      << ",\"activation_fnv1a64\":\"" << activation_hash << "\""
                      << ",\"mismatched_logits\":" << mismatch << ",\"nonfinite_logits\":" << nonfinite
                      << ",\"max_abs_error\":" << max_abs << ",\"max_relative_error\":" << max_rel
                      << ",\"baseline_top1\":" << std::distance(host_ref.begin(), std::max_element(host_ref.begin(), host_ref.end()))
                      << ",\"candidate_top1\":" << std::distance(host_candidate.begin(), std::max_element(host_candidate.begin(), host_candidate.end()))
                      << ",\"first_baseline_ms\":" << first_ref << ",\"first_candidate_ms\":" << first_candidate
                      << ",\"baseline_ms\":";
            print_times(reference_times);
            std::cout << ",\"candidate_ms\":";
            print_times(candidate_times);
            std::cout << "}\n" << std::flush;
        }
        check(cudaEventDestroy(begin));
        check(cudaEventDestroy(end));
        check(cudaStreamDestroy(stream));
        check(cudaFree(candidate));
        check(cudaFree(baseline));
        check(cudaFree(input));
        check(cudaFree(weights));
        return failed ? 2 : 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
