#!/usr/bin/env bash
set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
export CUDA_VISIBLE_DEVICES="" CUDA_CACHE_DISABLE=1
if [[ -z ${ANDREW_BUILD_ROOT:-} ]]; then exec andrew-workload bash "$0" "$@"; fi
here=$(cd "$(dirname "$0")" && pwd)
src="$here/../llama.cpp"
bin=$(realpath "$here/../../build-final/bin")
production=/mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-resident-e9fcc42/bin
work=$(realpath "$here/../..")
g++-11 -std=c++17 -O3 -I"$src/include" -I"$src/ggml/include" "$here/token-test.cpp" -L"$bin" -lllama -Wl,-rpath-link,"$bin" -o "$work/token-test"
for variant in production off on; do
    libs="$bin"
    flag=0
    if [[ $variant == production ]]; then libs="$production"; fi
    if [[ $variant == on ]]; then flag=1; fi
    LD_LIBRARY_PATH="$libs" ANDREW_QWEN_MEMO="$flag" taskset -c 12 "$work/token-test" "$1" > "$TMPDIR/$variant" 2>"$work/token-$variant.log"
    sha256sum "$TMPDIR/$variant"
    cmp "$TMPDIR/production" "$TMPDIR/$variant"
done
echo "2048 sequences, identical token IDs and counts"
