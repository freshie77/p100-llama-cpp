#!/usr/bin/env python3
"""Create the private PRO native-backend manifest from a verified completed build.

This reads candidate files only, runs no inference binary, and makes no service or
HTTP requests. Its sole persistent output is BASE/build/native-build-manifest.json.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

EXPECTED_BASE = Path(
    "/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/"
    "qwen35-9b-pro-20261213"
)
SOURCE_COMMIT = "73d14323540f425d84cc4fecbc9673212c985a79"
SRC = Path(__file__).resolve().parents[1]
BUILD = SRC.parent / "build"
OUT = BUILD / "native-build-manifest.json"
CONTEXT = "llama.cpp/tools/server/server-context.cpp"
NATIVE_NAMES = (
    "llama-server", "llama-tokenize", "llama-resident-prompt-check",
    "libggml-base.so", "libggml-cpu.so", "libggml-cuda.so", "libggml.so",
    "libllama.so", "libllama-common.so", "libmtmd.so",
    "libllama-server-impl.so",
)
CACHE_KEYS = (
    "CMAKE_BUILD_TYPE", "CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER",
    "CMAKE_CUDA_COMPILER", "CMAKE_CUDA_HOST_COMPILER",
    "CMAKE_CUDA_ARCHITECTURES", "CMAKE_HOME_DIRECTORY",
    "GGML_CUDA", "GGML_CUDA_FA", "GGML_CUDA_GRAPHS", "GGML_CUDA_NCCL",
    "GGML_CUDA_FORCE_MMQ", "GGML_CUDA_FORCE_CUBLAS", "GGML_NATIVE",
    "GGML_OPENMP", "GGML_CCACHE", "CUDAToolkit_ROOT", "NCCL_LIBRARY",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(["git", "-C", str(SRC), *args])


def build_file(name):
    path = BUILD / name
    resolved = path.resolve(strict=True)
    require(resolved.is_relative_to(BUILD.resolve()), f"Artifact escapes build directory: {name}")
    require(resolved.is_file(), f"Artifact is not a regular file: {name}")
    return resolved


def create_manifest():
    require(SRC == EXPECTED_BASE / "src", "Run the generator from the isolated PRO workspace")
    require(BUILD.resolve() == EXPECTED_BASE / "build", "Build directory must not redirect outside PRO")
    require(not OUT.is_symlink(), "Refusing a symlink at the manifest output path")
    record_path = build_file("build-manifest-pro.json")
    record_bytes = record_path.read_bytes()
    record = json.loads(record_bytes)
    require(record.get("schema") == 1, "Unsupported build receipt schema")
    build_head = record.get("git_head")
    require(isinstance(build_head, str) and re.fullmatch(r"[0-9a-f]{40}", build_head),
            "Build receipt does not contain a full source commit")
    require(Path(record.get("build_directory", "")).resolve() == BUILD.resolve(),
            "Build receipt belongs to a different directory")
    source_head_path = build_file("source-head.txt")
    require(source_head_path.read_text().strip() == build_head, "source-head.txt does not match the completed build")
    require(git("rev-parse", SOURCE_COMMIT + "^{commit}").decode().strip() == SOURCE_COMMIT,
            "Qualified engine commit is unavailable")
    require(git("rev-parse", build_head + "^{commit}").decode().strip() == build_head,
            "Actual build source commit is unavailable")
    qualified_tree = git("rev-parse", SOURCE_COMMIT + ":llama.cpp").decode().strip()
    built_tree = git("rev-parse", build_head + ":llama.cpp").decode().strip()
    require(built_tree == qualified_tree,
            "The completed build has a different engine tree from the qualified commit")
    require(not git("diff", SOURCE_COMMIT, "--", "llama.cpp").strip(),
            "Candidate engine sources differ from the pinned commit")
    require(not git("ls-files", "--others", "--exclude-standard", "--", "llama.cpp").strip(),
            "Untracked candidate engine sources must be resolved before manifest creation")
    require(not any(name.startswith("llama.cpp/") for name in record.get("changed_source_sha256", {})),
            "Build receipt records dirty candidate engine sources")

    context_hash = sha(SRC / CONTEXT)
    committed_hash = hashlib.sha256(git("show", SOURCE_COMMIT + ":" + CONTEXT)).hexdigest()
    require(context_hash == committed_hash, "Server context is not the committed source")
    cache_path = build_file("CMakeCache.txt")
    require(sha(cache_path) == record["cmake_cache_sha256"], "CMake cache changed after the build receipt")
    cache = {}
    for line in cache_path.read_text().splitlines():
        if line and not line.startswith(("#", "//")) and ":" in line and "=" in line:
            name, value = line.split("=", 1)
            cache[name.split(":", 1)[0]] = value
    required_cache = {
        "CMAKE_HOME_DIRECTORY": str(SRC / "llama.cpp"),
        "CMAKE_BUILD_TYPE": "Release",
        "CMAKE_CUDA_ARCHITECTURES": "60",
        "GGML_CUDA": "ON",
    }
    for name, value in required_cache.items():
        require(cache.get(name) == value, f"Unexpected candidate build setting {name}={cache.get(name)!r}")
    flags_path = build_file("tools/server/CMakeFiles/server-context.dir/flags.make")
    definitions = re.findall(r"LLAMA_COGNITIVE_BACKEND_REVISION=([^\s]+)", flags_path.read_text())
    require(len(definitions) == 1 and definitions[0].strip('\\"') == context_hash,
            "CMake server revision does not match committed server-context.cpp")

    recorded_files = record.get("built_files_sha256") or {}
    require(recorded_files, "Build receipt contains no artifacts")
    actual_files = {}
    stamps = {}
    for name, expected_digest in sorted(recorded_files.items()):
        require(not Path(name).is_absolute() and ".." not in Path(name).parts,
                f"Invalid relative artifact path: {name}")
        path = build_file(name)
        stat = path.stat()
        digest = sha(path)
        after = path.stat()
        require((stat.st_ino, stat.st_size, stat.st_mtime_ns) ==
                (after.st_ino, after.st_size, after.st_mtime_ns),
                f"Artifact changed while hashing: {name}")
        require(digest == expected_digest, f"Artifact no longer matches completed build receipt: {name}")
        actual_files[name] = digest
        stamps[name] = (after.st_ino, after.st_size, after.st_mtime_ns)

    native_files = {}
    aliases = {}
    for name in NATIVE_NAMES:
        path = build_file("bin/" + name)
        relative = str(path.relative_to(BUILD))
        require(relative in actual_files, f"Native artifact is absent from build receipt: {relative}")
        native_files[relative] = actual_files[relative]
        if relative != "bin/" + name:
            aliases["bin/" + name] = relative
    impl = build_file("bin/libllama-server-impl.so")
    require(context_hash.encode("ascii") + b"\0" in impl.read_bytes(),
            "The actual server implementation does not contain the committed backend revision")
    server_receipt_path = build_file("server.sha256")
    server_fields = server_receipt_path.read_text().strip().split(maxsplit=1)
    require(len(server_fields) == 2 and
            server_fields[0] == native_files["bin/llama-server"] and
            Path(server_fields[1]).resolve() == build_file("bin/llama-server"),
            "server.sha256 is stale or identifies a different executable")
    require(record.get("compiler") and record.get("cuda_compiler"), "Build toolchain metadata is missing")

    manifest = {
        "source_commit": build_head,
        "server_context_sha256": context_hash,
        "files_sha256": dict(sorted(native_files.items())),
        "schema": 1,
        "kind": "andrew-native-backend-candidate",
        "toolchain": {
            "compiler": record["compiler"],
            "cuda_compiler": record["cuda_compiler"],
            "cmake": {name: cache[name] for name in CACHE_KEYS if name in cache},
        },
        "provenance": {
            "source_directory": str(SRC),
            "build_directory": str(BUILD),
            "source_branch_at_build": record.get("branch"),
            "working_tree_head_at_manifest": git("rev-parse", "HEAD").decode().strip(),
            "qualified_engine_commit": SOURCE_COMMIT,
            "engine_tree": qualified_tree,
            "build_engine_tree": built_tree,
            "engine_matches_source_commit": True,
            "build_receipt": {
                "path": str(record_path),
                "sha256": hashlib.sha256(record_bytes).hexdigest(),
                "git_head": record["git_head"],
                "tracked_diff_sha256": record.get("tracked_diff_sha256"),
                "changed_source_sha256": record.get("changed_source_sha256", {}),
            },
            "cmake_cache_sha256": sha(cache_path),
            "server_context_compile_flags_sha256": sha(flags_path),
            "source_head_receipt_sha256": sha(source_head_path),
            "server_binary_receipt_sha256": sha(server_receipt_path),
            "generator_sha256": sha(Path(__file__)),
            "native_aliases": aliases,
            "additional_build_artifacts_sha256": {
                name: digest for name, digest in actual_files.items() if name not in native_files
            },
            "verification": (
                "Completed build receipts, clean committed engine tree, CMake source revision, "
                "embedded server revision, and actual artifact digests agree. No server or GPU "
                "was started by this generator. Private live /props equality remains a separate "
                "qualification check. Incrementally retained helper artifacts are identified by "
                "their actual digest; this manifest does not claim each helper was recompiled."
            ),
        },
    }
    require(record_path.read_bytes() == record_bytes, "Build receipt changed during verification")
    for name, stamp in stamps.items():
        stat = build_file(name).stat()
        require((stat.st_ino, stat.st_size, stat.st_mtime_ns) == stamp,
                f"Artifact changed during verification: {name}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify and report without writing the manifest")
    args = parser.parse_args()
    try:
        manifest = create_manifest()
        data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
        action = "verified"
        if not args.check:
            require(not OUT.is_symlink(), "Refusing a symlink at the manifest output path")
            if OUT.exists() and OUT.read_bytes() == data:
                action = "unchanged"
            else:
                fd, temporary = tempfile.mkstemp(prefix=".native-build-manifest-", dir=BUILD)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(temporary, OUT)
                finally:
                    if os.path.exists(temporary):
                        os.unlink(temporary)
                action = "written"
        print(json.dumps({
            "action": action,
            "manifest": str(OUT),
            "manifest_sha256": hashlib.sha256(data).hexdigest(),
            "source_commit": manifest["source_commit"],
            "qualified_engine_commit": manifest["provenance"]["qualified_engine_commit"],
            "server_context_sha256": manifest["server_context_sha256"],
            "native_files": len(manifest["files_sha256"]),
            "llama_server_sha256": manifest["files_sha256"]["bin/llama-server"],
        }, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Native manifest verification failed: {exc}\n")


if __name__ == "__main__":
    main()
