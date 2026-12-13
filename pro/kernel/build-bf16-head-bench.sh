#!/usr/bin/env bash
set -euo pipefail
kernel_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_root="$(cd "$kernel_dir/../.." && pwd)"
build_dir="${1:-$source_root/../build/kernel}"
mkdir -p "$build_dir"
python3 - "$source_root" "$build_dir" <<'PY'
import hashlib, pathlib, subprocess, sys
root, out = map(pathlib.Path, sys.argv[1:])
baseline = subprocess.check_output(
    ["git", "show", "e9fcc42115953704eefab56485ca46c520660604:llama.cpp/ggml/src/ggml-cuda/mmvf.cu"],
    cwd=root, text=True)
start = baseline.index("template <typename T, typename type_acc, int ncols_dst, int block_size, bool has_fusion")
end = baseline.index("template<typename T, typename type_acc, int ncols_dst, int block_size", start)
text = '#include "common.cuh"\n#include "unary.cuh"\n' + baseline[start:end]
(out / "baseline-kernel.cuh").write_text(text)
(out / "baseline-kernel.sha256").write_text(hashlib.sha256(text.encode()).hexdigest() + "\n")
PY
"${CUDA_NVCC:-/usr/local/cuda-12.9/bin/nvcc}" -O3 -DNDEBUG -std=c++17 -use_fast_math \
    --generate-code=arch=compute_60,code=sm_60 -Xptxas=-v \
    -I"$build_dir" -I"$source_root/llama.cpp/ggml/src/ggml-cuda" \
    -I"$source_root/llama.cpp/ggml/src" -I"$source_root/llama.cpp/ggml/include" \
    "$kernel_dir/bf16-head-bench.cu" -o "$build_dir/bf16-head-bench"
sha256sum "$build_dir/bf16-head-bench"
