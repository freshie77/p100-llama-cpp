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
python3 - "$ggml/src/ggml-cuda/fattn-gemm.cu" "$here/attention-stream-check.cu" "$TMPDIR/attention-ragged-check.cu" <<'PY'
import sys
from pathlib import Path
device = Path(sys.argv[1]).read_text().split("\nbool ggml_cuda_flash_attn_ext_gemm_supported", 1)[0] + "\n"
driver = Path(sys.argv[2]).read_text()
before = "for(int nt:{128,512,1024,2048})for(int nkv:{8192,8192+nt,60000,60000+nt,61440,61440+nt})"
after = "for(int nt:{129,513,1025})for(int nkv:{60000+nt})"
assert driver.count(before) == 1, "expected original whole-attention shape loop"
driver = driver.replace(before, after)
Path(sys.argv[3]).write_text(device + driver)
PY
nvcc -ccbin /usr/bin/g++-11 -std=c++17 -arch=sm_60 -O3 -use_fast_math -extended-lambda \
    -I"$ggml/src/ggml-cuda" -I"$ggml/src" -I"$ggml/include" -DGGML_CUDA_USE_GRAPHS \
    -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128 -DGGML_SCHED_MAX_COPIES=4 -Xptxas=-v \
    "$TMPDIR/attention-ragged-check.cu" -lcublas -o "$root/attention-ragged-check"
