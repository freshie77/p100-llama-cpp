#!/usr/bin/env bash
set -euo pipefail
umask 077
src=$(cd "$(dirname "$0")/.." && pwd)
build=${1:?specify a private build directory}
export PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:$PATH
export CUDA_VISIBLE_DEVICES="" CUDA_CACHE_DISABLE=1 CCACHE_DISABLE=1
if [[ $(hostname -s) == rescue2 ]]; then
    /usr/local/sbin/andrew-storage check
    [[ $(realpath -m "$build") == /mnt/archive-disks/disk13/andrew-runtime-storage/engineering/qwen35-9b-astra63-20261213/* ]] || exit 2
    [[ -n ${ANDREW_BUILD_ROOT:-} ]] || exec andrew-workload bash "$0" "$build"
fi
cmake -S "$src/llama.cpp" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_C_COMPILER=/usr/bin/gcc-11 -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
    -DCMAKE_CUDA_ARCHITECTURES=60 -DGGML_CUDA=ON -DGGML_CUDA_FA=ON \
    -DGGML_CUDA_GRAPHS=ON -DGGML_CCACHE=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build "$build" --parallel "${JOBS:-16}" --target llama-server llama-resident-prompt-check llama-tokenize
