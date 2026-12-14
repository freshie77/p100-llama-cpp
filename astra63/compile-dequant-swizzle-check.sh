#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=$(realpath "$here/../..")
ggml="$here/../llama.cpp/ggml"
export PATH=/usr/local/cuda-12.9/bin:/usr/local/bin:$PATH
export CUDA_VISIBLE_DEVICES=""
if [[ ! -v ANDREW_BUILD_ROOT ]]; then exec andrew-workload bash "$0"; fi
test -n "$ANDREW_BUILD_ROOT"
test -n "$TMPDIR"
python3 - "$ggml/src/ggml-cuda/convert.cu" "$TMPDIR/dequant-swizzle-check.cu" "$here/dequant-swizzle-check.cu" "$root/dequant-swizzle-check-source.cu" <<'PY'
from pathlib import Path
import sys
source = Path(sys.argv[1]).read_text()
names = ['gp100_q4k_pair', 'gp100_dequantize_q4_K_vector',
         'gp100_dequantize_q4_K_nn', 'dequantize_block_q6_K',
         'gp100_dequantize_q6_K_nn']
out = '#include "common.cuh"\n#include "convert.cuh"\n#include "dequantize.cuh"\n'
for name in names:
    i = source.index(name + '(')
    start = source.rfind('\n', 0, i) + 1
    if name == 'dequantize_block_q6_K':
        start = source.rfind('template<typename dst_t>', 0, i)
    begin = source.index('{', i)
    depth, j = 1, begin + 1
    while depth:
        if source[j] == '{':
            depth += 1
        elif source[j] == '}':
            depth -= 1
        j += 1
    out += source[start:j] + '\n'
out += Path(sys.argv[3]).read_text()
Path(sys.argv[2]).write_text(out)
Path(sys.argv[4]).write_text(out)
# Pure-address checks of the proposed mapping, independent of any GPU result.
def swizzle(col):
    return col ^ ((col & 64) >> 1)
assert sorted(map(swizzle, range(256))) == list(range(256))
for row in range(16):
    for high in (0, 32):
        for start_lane in (0, 16):
            banks = []
            for lane in range(start_lane, start_lane + 16):
                col = swizzle(64 * (lane // 8) + 4 * (lane % 8) + high)
                assert col % 4 == 0
                banks.extend((((row * 260 + col) // 2 + word) % 32) for word in (0, 1))
            assert len(set(banks)) == 32
for col0 in range(0, 256, 4):
    for row_parity in (0, 1):
        by_bank = {}
        for lane in range(32):
            pair, col = lane % 8, col0 + lane // 8
            word = ((2 * pair + row_parity) * 260 + swizzle(col)) // 2
            by_bank.setdefault(word % 32, set()).add(word)
        assert all(len(words) == 1 for words in by_bank.values())
print("shared-address permutation and bank-count hypothesis checks passed")
PY
nvcc -ccbin /usr/bin/g++-11 -std=c++17 -arch=sm_60 -O3 -use_fast_math -extended-lambda \
    -I"$ggml/src/ggml-cuda" -I"$ggml/src" -I"$ggml/include" -DGGML_CUDA_USE_GRAPHS \
    -DGGML_CUDA_PEER_MAX_BATCH_SIZE=128 -DGGML_SCHED_MAX_COPIES=4 -Xptxas=-v \
    "$TMPDIR/dequant-swizzle-check.cu" -o "$root/dequant-swizzle-check"
python3 - "$root" "$here" "$ggml/src/ggml-cuda/convert.cu" <<'PY'
import hashlib
import json
from pathlib import Path
import subprocess
import sys
root, here, original = map(Path, sys.argv[1:])
paths = [original, here / 'dequant-swizzle-check.cu',
         here / 'dequant-swizzle-check.py',
         here / 'compile-dequant-swizzle-check.sh',
         root / 'dequant-swizzle-check-source.cu',
         root / 'dequant-swizzle-check']
manifest = {
    'purpose': 'standalone actual-weight shared-bank-swizzle hypothesis test',
    'target': 'sm_60',
    'compiler': subprocess.run(['nvcc', '--version'], capture_output=True, text=True, check=True).stdout,
    'files': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    'engine_source_modified_by_build': False,
    'original_dequant_check_overwritten': False,
}
(root / 'dequant-swizzle-check-build.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps({'binary': str(root / 'dequant-swizzle-check'),
                  'binary_sha256': manifest['files'][str(root / 'dequant-swizzle-check')],
                  'manifest': str(root / 'dequant-swizzle-check-build.json')}))
PY
