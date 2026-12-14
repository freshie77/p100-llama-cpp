#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../..")
ggml="$here/../llama.cpp/ggml"
export PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:$PATH
export CUDA_VISIBLE_DEVICES=""
if [[ -z ${ANDREW_BUILD_ROOT:-} ]]; then exec andrew-workload bash "$0" "$@"; fi
variants=("$@")
if (( ${#variants[@]} == 0 )); then variants=(separate barrier); fi
for variant in "${variants[@]}"; do
python3 - "$ggml/src/ggml-cuda/fattn-gemm.cu" "$here/attention-check.cu" "$TMPDIR/safe-$variant.cu" "$variant" <<'PY'
import pathlib,sys,hashlib,json
src=pathlib.Path(sys.argv[1]).read_text().split('bool ggml_cuda_flash_attn_ext_gemm_supported')[0]
start=src.index('template <int block_size, typename T, bool reuse_scores')
end=src.index('// first[t]',start)
f=src[start:end]
# Normalize the current safe implementation to the historical shared-array body.
f=f.replace('    __shared__ float red_sum[block_size/WARP_SIZE];\n','').replace('red_sum[','red[')
if sys.argv[4]=='separate':
 f=f.replace('__shared__ float red[block_size/WARP_SIZE];','__shared__ float red[block_size/WARP_SIZE];\n    __shared__ float red_sum[block_size/WARP_SIZE];')
 p=f.index('// pass 2:')
 f=f[:p]+f[p:].replace('red[','red_sum[')
elif sys.argv[4]=='barrier':
 old='        vmax = red[0];\n    }'
 assert old in f
 f=f.replace(old,'        vmax = red[0];\n        __syncthreads();\n    }',1)
else:
 assert sys.argv[4]=='unsafe', 'variant must be separate, barrier, or unsafe'
modified=src[:start]+f+src[end:]+pathlib.Path(sys.argv[2]).read_text()
pathlib.Path(sys.argv[3]).write_text(modified)
print(json.dumps({'variant':sys.argv[4],'source_prefix_sha256':hashlib.sha256(src.encode()).hexdigest(),'generated_sha256':hashlib.sha256(modified.encode()).hexdigest()}))
PY
nvcc -ccbin /usr/bin/g++-11 -std=c++17 -arch=sm_60 -O3 -use_fast_math -extended-lambda \
    -I"$ggml/src/ggml-cuda" -I"$ggml/src" -I"$ggml/include" -DGGML_CUDA_USE_GRAPHS \
    -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128 -DGGML_SCHED_MAX_COPIES=4 -Xptxas=-v \
    "$TMPDIR/safe-$variant.cu" -o "$root/attention-check-safe-$variant"
done
