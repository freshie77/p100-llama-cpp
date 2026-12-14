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
python3 - "$ggml/src/ggml-cuda/convert.cu" "$TMPDIR/dequant-check.cu" "$here/dequant-check.cu" <<'PY'
import pathlib,sys
src=pathlib.Path(sys.argv[1]).read_text()
names=['gp100_q4k_pair','gp100_dequantize_q4_K_vector','gp100_dequantize_q4_K_nn','dequantize_block_q6_K','gp100_dequantize_q6_K_nn']
out='#include "common.cuh"\n#include "convert.cuh"\n#include "dequantize.cuh"\n'
for name in names:
 i=src.index(name+'(')
 start=src.rfind('\n',0,i)+1
 if name=='dequantize_block_q6_K':start=src.rfind('template<typename dst_t>',0,i)
 begin=src.index('{',i);depth=1;j=begin+1
 while depth:
  if src[j]=='{':depth+=1
  elif src[j]=='}':depth-=1
  j+=1
 out+=src[start:j]+'\n'
out+=pathlib.Path(sys.argv[3]).read_text()
pathlib.Path(sys.argv[2]).write_text(out)
PY
nvcc -ccbin /usr/bin/g++-11 -std=c++17 -arch=sm_60 -O3 -use_fast_math -extended-lambda \
    -I"$ggml/src/ggml-cuda" -I"$ggml/src" -I"$ggml/include" -DGGML_CUDA_USE_GRAPHS \
    -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128 -DGGML_SCHED_MAX_COPIES=4 -Xptxas=-v \
    "$TMPDIR/dequant-check.cu" -o "$root/dequant-check"
