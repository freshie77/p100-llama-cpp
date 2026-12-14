#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../..")
ggml="$here/../llama.cpp/ggml"
export PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:$PATH
export CUDA_VISIBLE_DEVICES=""
if [[ -z ${ANDREW_BUILD_ROOT:-} ]]; then exec /usr/local/bin/andrew-workload bash "$0"; fi
test -n "${TMPDIR:-}"
sed '/^bool ggml_cuda_flash_attn_ext_gemm_supported/,$d' "$ggml/src/ggml-cuda/fattn-gemm.cu" > "$TMPDIR/attention-lookahead-check.cu"
cat "$here/attention-lookahead-check.cu" >> "$TMPDIR/attention-lookahead-check.cu"
nvcc -ccbin /usr/bin/g++-11 -std=c++17 -arch=sm_60 -O3 -use_fast_math -extended-lambda \
    -I"$ggml/src/ggml-cuda" -I"$ggml/src" -I"$ggml/include" -DGGML_CUDA_USE_GRAPHS \
    -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128 -DGGML_SCHED_MAX_COPIES=4 -Xptxas=-v \
    "$TMPDIR/attention-lookahead-check.cu" -lcublas -o "$root/attention-lookahead-check"
