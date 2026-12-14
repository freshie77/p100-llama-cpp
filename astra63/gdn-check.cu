#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK_CUDA(op) do { auto err = (op); if (err != cudaSuccess) { fprintf(stderr, "%s\n", cudaGetErrorString(err)); return 3; } } while (0)

template <bool KEEP, bool AB>
static void gdn_check_launch(int which, int cpw, int n, const float * x, const float * g, const float * b,
        const float * input, float * output, float * state, float * scratch, const int32_t * ids) {
    constexpr int D = 128, H = 32, Q = 16;
    const uint3 qmagic = init_fastdiv_values(Q);
    const uint3 one = init_fastdiv_values(1);
    const float scale = 1.0f / sqrtf(float(D));
    const int K = KEEP ? 4 : 1;
    const dim3 grid(H, 1, 32 / cpw), block(32, 4, 1);
    if (which == 0) {
#define REF(C) gated_delta_net_gather_cuda<D, false, KEEP, true, AB, C><<<grid, block>>>( \
        x, x + Q * D, x + 2 * Q * D, g, b, input, output, state, H, n, 1, D, 8192, 8192 * n, \
        D, 8192, 8192 * n, 1, H, H * n, qmagic, one, scale, H * D * D, K, ids, H * D * D, 1e-6f)
        if (cpw == 1) { REF(1); }
        else if (cpw == 2) { REF(2); }
        else if (cpw == 8) { REF(8); }
        else { REF(4); }
#undef REF
    } else {
        float * qp = scratch;
        float * kp = qp + n * Q * D;
        float * gp = kp + n * Q * D;
        float * bp = gp + n * H;
        gp100_gdn_prepare<AB><<<dim3(n, 4, 1), block>>>(x, x + Q * D, g, b, qp, kp, gp, bp, D, 8192, 1, H, 1e-6f);
#define OPT(C) gp100_gdn_prepared_scan<C, KEEP><<<grid, block>>>(qp, kp, x + 2 * Q * D, gp, bp, \
        input, output, state, n, D, 8192, 8192 * n, qmagic, one, scale, H * D * D, K, ids, H * D * D)
        if (cpw == 1) { OPT(1); }
        else if (cpw == 2) { OPT(2); }
        else if (cpw == 8) { OPT(8); }
        else { OPT(4); }
#undef OPT
    }
}

static double cpu_error(const std::vector<float> & x, const std::vector<float> & g, const std::vector<float> & b,
        const std::vector<float> & initial, const std::vector<float> & out, int n, bool ab) {
    double err = 0;
    for (int h : {0, 15, 16, 31}) {
        for (int col : {0, 3, 17, 127}) {
            std::array<double, 128> s;
            for (int i = 0; i < 128; ++i) s[i] = initial[(h * 128 + col) * 128 + i];
            for (int t = 0; t < n; ++t) {
                const float * q = x.data() + t * 8192 + (h % 16) * 128;
                const float * k = q + 2048;
                double qn = 0, kn = 0;
                for (int i = 0; i < 128; ++i) { qn += double(q[i]) * q[i]; kn += double(k[i]) * k[i]; }
                qn = 1 / sqrt(std::max(qn, 1e-12));
                kn = 1 / sqrt(std::max(kn, 1e-12));
                double kv = 0;
                for (int i = 0; i < 128; ++i) kv += s[i] * k[i] * kn;
                const double gate = exp(double(g[t * 32 + h]));
                const double beta = ab ? 1 / (1 + exp(-double(b[t * 32 + h]))) : b[t * 32 + h];
                const double v = x[t * 8192 + 4096 + h * 128 + col];
                const double delta = (v - gate * kv) * beta;
                double y = 0;
                for (int i = 0; i < 128; ++i) {
                    s[i] = gate * s[i] + k[i] * kn * delta;
                    y += s[i] * q[i] * qn;
                }
                y /= sqrt(128.0);
                err = std::max(err, std::abs(y - out[(t * 32 + h) * 128 + col]) / (1 + std::abs(y)));
            }
        }
    }
    return err;
}

int main(int argc, char ** argv) {
    const int cpw = argc > 1 ? atoi(argv[1]) : 4;
    const bool ab = argc > 2 ? atoi(argv[2]) != 0 : true;
    if (cpw != 1 && cpw != 2 && cpw != 4 && cpw != 8) return 2;
    int devices = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceCount(&devices));
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    if (devices != 1 || prop.pciBusID != 4 || prop.major != 6 || prop.minor != 0) return 4;
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));
    std::mt19937 rng(20261213);
    std::normal_distribution<float> normal(0, 1);
    constexpr int state_size = 32 * 128 * 128;
    int32_t * ids;
    const int32_t zero = 0;
    CHECK_CUDA(cudaMalloc(&ids, 4));
    CHECK_CUDA(cudaMemcpy(ids, &zero, 4, cudaMemcpyHostToDevice));
    for (int n : {32, 128, 512, 1024, 2048, 4096}) {
        for (int K : {1, 4}) {
            float * x;
            float * g;
            float * b;
            float * scratch;
            float * state[2];
            float * output[2];
            CHECK_CUDA(cudaMalloc(&x, size_t(n) * 8192 * 4));
            CHECK_CUDA(cudaMalloc(&g, size_t(n) * 32 * 4));
            CHECK_CUDA(cudaMalloc(&b, size_t(n) * 32 * 4));
            CHECK_CUDA(cudaMalloc(&scratch, size_t(n) * (4096 + 64) * 4));
            for (int j = 0; j < 2; ++j) {
                CHECK_CUDA(cudaMalloc(&state[j], size_t(K) * state_size * 4));
                CHECK_CUDA(cudaMalloc(&output[j], size_t(n) * 4096 * 4));
            }
            std::vector<float> hx(size_t(n) * 8192), hg(n * 32), hb(n * 32);
            std::vector<float> hs(state_size), out[2], snap[2];
            for (int j = 0; j < 2; ++j) { out[j].resize(size_t(n) * 4096); snap[j].resize(K * state_size); }
            for (int rep = -1; rep < 4; ++rep) {
                for (auto & v : hx) v = normal(rng);
                for (auto & v : hg) v = -std::exp(0.5f * normal(rng)) * 0.05f;
                for (auto & v : hb) { v = normal(rng); if (!ab) v = 1.0f / (1.0f + expf(-v)); }
                for (auto & v : hs) v = 0.1f * normal(rng);
                CHECK_CUDA(cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(g, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
                CHECK_CUDA(cudaMemcpy(b, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
                for (int j = 0; j < 2; ++j) CHECK_CUDA(cudaMemcpy(state[j], hs.data(), state_size * 4, cudaMemcpyHostToDevice));
                for (int stage = 0; stage < 2; ++stage) {
                    float ms[2] = {};
                    for (int step = 0; step < 2; ++step) {
                        const int j = (rep + 1 + step) % 2;
                        CHECK_CUDA(cudaEventRecord(start));
                        if (ab) {
                            if (K > 1) gdn_check_launch<true, true>(j, cpw, n, x, g, b, state[j], output[j], state[j], scratch, ids);
                            else gdn_check_launch<false, true>(j, cpw, n, x, g, b, state[j], output[j], state[j], scratch, ids);
                        } else {
                            if (K > 1) gdn_check_launch<true, false>(j, cpw, n, x, g, b, state[j], output[j], state[j], scratch, ids);
                            else gdn_check_launch<false, false>(j, cpw, n, x, g, b, state[j], output[j], state[j], scratch, ids);
                        }
                        CHECK_CUDA(cudaEventRecord(stop));
                        CHECK_CUDA(cudaEventSynchronize(stop));
                        CHECK_CUDA(cudaEventElapsedTime(&ms[j], start, stop));
                        CHECK_CUDA(cudaMemcpy(out[j].data(), output[j], out[j].size() * 4, cudaMemcpyDeviceToHost));
                        CHECK_CUDA(cudaMemcpy(snap[j].data(), state[j], snap[j].size() * 4, cudaMemcpyDeviceToHost));
                    }
                    size_t mismatch_out = 0, mismatch_state = 0;
                    double max_abs = 0;
                    for (size_t i = 0; i < out[0].size(); ++i) {
                        if (!std::isfinite(out[1][i]) || memcmp(&out[0][i], &out[1][i], 4)) ++mismatch_out;
                        max_abs = std::max(max_abs, double(std::abs(out[0][i] - out[1][i])));
                    }
                    for (size_t i = 0; i < snap[0].size(); ++i) {
                        if (!std::isfinite(snap[1][i]) || memcmp(&snap[0][i], &snap[1][i], 4)) ++mismatch_state;
                    }
                    const double cpu = rep == 0 && stage == 0 ? cpu_error(hx, hg, hb, hs, out[1], n, ab) : -1.0;
                    printf("{\"tokens\":%d,\"cpw\":%d,\"ab\":%d,\"snapshots\":%d,\"rep\":%d,\"stage\":%d,\"baseline_ms\":%.6f,\"prepared_ms\":%.6f,\"output_mismatches\":%zu,\"state_mismatches\":%zu,\"max_abs\":%.9g,\"cpu_scaled_error\":%.9g}\n",
                        n, cpw, ab ? 1 : 0, K, rep, stage, ms[0], ms[1], mismatch_out, mismatch_state, max_abs, cpu);
                    fflush(stdout);
                    if (mismatch_out || mismatch_state || cpu > 1e-5) return 7;
                }
            }
            CHECK_CUDA(cudaFree(x)); CHECK_CUDA(cudaFree(g)); CHECK_CUDA(cudaFree(b)); CHECK_CUDA(cudaFree(scratch));
            for (int j = 0; j < 2; ++j) { CHECK_CUDA(cudaFree(state[j])); CHECK_CUDA(cudaFree(output[j])); }
        }
    }
    CHECK_CUDA(cudaFree(ids));
    CHECK_CUDA(cudaEventDestroy(start)); CHECK_CUDA(cudaEventDestroy(stop));
    return 0;
}
