#!/usr/bin/env python3
"""Capture the actual executable, shared libraries, build settings and source state."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

SRC = Path(__file__).resolve().parents[1]
BUILD = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else SRC.parent / 'build'

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def git(*args):
    return subprocess.check_output(['git', '-C', str(SRC), *args])

paths = set()
for path in (BUILD / 'bin').iterdir():
    if path.name in ('llama-server', 'llama-bench', 'llama-tokenize', 'llama-resident-prompt-check') or '.so' in path.name:
        if path.is_file():
            paths.add(path.resolve())
changed = set(git('diff', '--name-only', 'HEAD').decode().splitlines())
changed.update(git('ls-files', '--others', '--exclude-standard').decode().splitlines())
source = {}
for name in sorted(changed):
    path = SRC / name
    if path.is_file() and (name.startswith('llama.cpp/') or name in ('pro/build.sh', 'pro/capture_build.py')):
        source[name] = sha(path)
manifest = {
    'schema': 1,
    'git_head': git('rev-parse', 'HEAD').decode().strip(),
    'branch': git('branch', '--show-current').decode().strip(),
    'status': git('status', '--porcelain').decode().splitlines(),
    'tracked_diff_sha256': hashlib.sha256(git('diff', '--binary', 'HEAD')).hexdigest(),
    'changed_source_sha256': source,
    'built_files_sha256': {str(path.relative_to(BUILD)): sha(path) for path in sorted(paths)},
    'cmake_cache_sha256': sha(BUILD / 'CMakeCache.txt'),
    'compiler': subprocess.check_output(['/usr/bin/g++-11', '--version'], text=True).splitlines()[0],
    'cuda_compiler': subprocess.check_output(['/usr/local/cuda-12.9/bin/nvcc', '--version'], text=True).splitlines(),
    'build_directory': str(BUILD),
    'note': 'A dirty source state is explicit; the executable and mapped shared-library digests identify the measured build.'
}
out = BUILD / 'build-manifest-pro.json'
out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
print(json.dumps({'manifest': str(out), 'sha256': sha(out), 'files': len(paths), 'git_head': manifest['git_head']}))
