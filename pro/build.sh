#!/usr/bin/env bash
set -euo pipefail
src="$(cd "$(dirname "$0")/.." && pwd)"
experiment="$(dirname "$src")"
build="${PRO_BUILD_DIR:-$experiment/build}"
jobs="${PRO_BUILD_JOBS:-4}"
if [[ ! "$jobs" =~ ^[1-8]$ ]]; then echo "PRO_BUILD_JOBS must be 1..8" >&2; exit 2; fi
/usr/local/sbin/andrew-storage check
case "$build" in "$experiment"/*) ;; *) echo "Build must stay inside the PRO workspace" >&2; exit 2;; esac
export PATH="/usr/local/cuda-12.9/bin:$PATH"
export CUDA_VISIBLE_DEVICES=""
export CUDA_CACHE_DISABLE=1 CCACHE_DISABLE=1
mkdir -p "$build"
cmake -S "$src/llama.cpp" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
    -DCMAKE_CUDA_ARCHITECTURES=60 \
    -DCUDAToolkit_ROOT=/usr/local/cuda-12.9 \
    -DNCCL_INCLUDE_DIR=/usr/local/cuda-12.9/include \
    -DNCCL_LIBRARY=/home/j/.local/lib/foundry-p100/nccl-2.26.2/libnccl.so.2 \
    -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DGGML_CUDA_GRAPHS=ON \
    -DGGML_CUDA_NCCL=ON -DGGML_CUDA_FORCE_MMQ=OFF -DGGML_CUDA_FORCE_CUBLAS=OFF \
    -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
targets=(llama-server llama-bench llama-tokenize llama-resident-prompt-check)
if [[ "$#" -gt 0 ]]; then targets=("$@"); fi
cmake --build "$build" --parallel "$jobs" --target "${targets[@]}"
git -C "$src" rev-parse HEAD > "$build/source-head.txt"
git -C "$src" diff --binary > "$build/source-changes.patch"
sha256sum "$build/bin/llama-server" > "$build/server.sha256"
python3 "$src/pro/capture_build.py" "$build"
# Only the canonical private build receives the qualified native manifest.
# Other private build directories keep their own build-manifest-pro.json.
if [[ "$build" -ef "$experiment/build" ]]; then
    python3 "$src/pro/create_native_manifest.py"
fi
