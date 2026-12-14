#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../..")
src="$here/../llama.cpp"
build="$root/build-final"
export CUDA_VISIBLE_DEVICES=""
if [[ -z ${ANDREW_BUILD_ROOT:-} ]]; then exec /usr/local/bin/andrew-workload bash "$0"; fi
/usr/bin/g++-11 -std=c++17 -O2 -I"$src/include" -I"$src/ggml/include" "$here/prefill-logits.cpp" -L"$build/bin" -lllama -lggml -lggml-cpu -lggml-cuda -lggml-base -lcrypto -pthread -ldl -o "$root/prefill-logits"
/usr/bin/g++-11 -std=c++17 -O2 -I"$src/include" -I"$src/ggml/include" -I"$src/common" "$src/tests/test-recurrent-state-rollback.cpp" -L"$build/bin" -Wl,-rpath,"$build/bin" -lllama-common -lllama -lggml -lggml-cpu -lggml-cuda -lggml-base -pthread -ldl -o "$root/test-recurrent-state-rollback"
