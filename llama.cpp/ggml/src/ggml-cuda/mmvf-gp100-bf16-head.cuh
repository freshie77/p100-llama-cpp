#pragma once

#include "common.cuh"

// Keep the generic 256-thread BF16 kernel's accumulation and reduction order.
static __global__ void ggml_cuda_gp100_bf16_head_kernel(
        const nv_bfloat16 * weights, const float * input, float * logits) {
#if __CUDA_ARCH__ == GGML_CUDA_CC_PASCAL
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const nv_bfloat162 * row = reinterpret_cast<const nv_bfloat162 *>(weights) + int64_t(blockIdx.x) * 2048;
    const float2 * values = reinterpret_cast<const float2 *>(input);
    __shared__ float partial[8];

    float sum = 0.0f;
#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int col = tid + step * 256;
        const nv_bfloat162 w = row[col];
        const float2 v = values[col];
        ggml_cuda_mad(sum, w.x, v.x);
        ggml_cuda_mad(sum, w.y, v.y);
    }
    sum = warp_reduce_sum<32>(sum);
    if (lane == 0) {
        partial[warp] = sum;
    }
    __syncthreads();

    if (warp == 0) {
        sum = lane < 8 ? partial[lane] : 0.0f;
        sum = warp_reduce_sum<32>(sum);
        if (lane == 0) {
            logits[blockIdx.x] = sum;
        }
    }
#else
    GGML_UNUSED_VARS(weights, input, logits);
    NO_DEVICE_CODE;
#endif
}
