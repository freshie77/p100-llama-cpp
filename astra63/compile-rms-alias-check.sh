#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../..")
ggml="$here/../llama.cpp/ggml"
export PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:$PATH
export CUDA_VISIBLE_DEVICES=""
if [[ -z ${ANDREW_BUILD_ROOT:-} ]]; then exec andrew-workload bash "$0"; fi
test -n "${TMPDIR:-}"
python3 - "$ggml/src/ggml-cuda/mmvq-gp100.cu" "$ggml/src/ggml-cuda/norm.cu" "$here/rms-alias-check.cu" "$TMPDIR/rms-alias-check.cu" <<'PY'
import pathlib,sys
def extract(source,name,template=None):
    location=source.index(name+'(')
    start=source.rfind('\n',0,location)+1
    if template: start=source.rfind(template,0,location)
    opening=source.index('{',location)
    depth=1
    end=opening+1
    while depth:
        if source[end]=='{': depth+=1
        elif source[end]=='}': depth-=1
        end+=1
    return source[start:end]+'\n'
mmvq=pathlib.Path(sys.argv[1]).read_text()
norm=pathlib.Path(sys.argv[2]).read_text()
text='#include "common.cuh"\n'
text+=extract(mmvq,'gp100_rms_norm_mul_prep')
text+=extract(mmvq,'gp100_byte_ranges_overlap')
text+=extract(norm,'rms_norm_f32','template <int block_size, bool do_multiply')
text+=pathlib.Path(sys.argv[3]).read_text()
pathlib.Path(sys.argv[4]).write_text(text)
PY
nvcc -ccbin /usr/bin/g++-11 -std=c++17 -arch=sm_60 -O3 -use_fast_math -extended-lambda \
    -I"$ggml/src/ggml-cuda" -I"$ggml/src" -I"$ggml/include" -DGGML_CUDA_USE_GRAPHS \
    -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128 -DGGML_SCHED_MAX_COPIES=4 -Xptxas=-v \
    "$TMPDIR/rms-alias-check.cu" -o "$root/rms-alias-check"
