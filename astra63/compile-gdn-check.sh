#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../..")
ggml="$here/../llama.cpp/ggml"
export PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:$PATH
export CUDA_VISIBLE_DEVICES=""
if [[ -z ${ANDREW_BUILD_ROOT:-} ]]; then exec andrew-workload bash "$0"; fi
python3 - "$ggml/src/ggml-cuda/gated_delta_net.cu" "$here/gdn-check.cu" "$TMPDIR/gdn-check.cu" <<'PY'
import pathlib, sys
s = pathlib.Path(sys.argv[1]).read_text()
a = s.index("template <int S_v, bool KDA, bool keep_rs_t>\nstatic void launch_gated_delta_net_sv(")
b = s.index("// Prefill reuses these values")
c = s.index("template <bool keep_rs_t>\nstatic void launch_gp100_gdn_prepared(")
pathlib.Path(sys.argv[3]).write_text(s[:a] + s[b:c] + pathlib.Path(sys.argv[2]).read_text())
PY
nvcc -ccbin /usr/bin/g++-11 -std=c++17 -arch=sm_60 -O3 -use_fast_math -extended-lambda \
    -I"$ggml/src/ggml-cuda" -I"$ggml/src" -I"$ggml/include" -DGGML_CUDA_USE_GRAPHS \
    -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128 -DGGML_SCHED_MAX_COPIES=4 -Xptxas=-v \
    "$TMPDIR/gdn-check.cu" -o "$root/gdn-check"
