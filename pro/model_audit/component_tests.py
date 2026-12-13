#!/usr/bin/env python3
"""Bounded component correctness tests, only inside the root-owned P100 lease.

The same unchanged test executables are linked at runtime to production or
candidate llama/ggml libraries. This is backend A/B component qualification,
not two independent historical harness builds or a serving performance result.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

PRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PRO))
import benchmark as bench

BASELINE_COMMIT = "e9fcc42115953704eefab56485ca46c520660604"
MODEL_PRIOR_AUDIT_SHA = "d33db5e583b9c9251402e876443791bc979f12af934bfb0630eadfb456279f84"
MODEL_BYTES = 6828993824
TESTS = {
    "rollback": {
        "binary": "test-recurrent-state-rollback",
        "source": "tests/test-recurrent-state-rollback.cpp",
        "args": ["-c", "2048", "-np", "1", "-b", "64", "-ub", "32", "-n", "1"],
        "timeout": 180,
        "markers": ["recurrent rollback checkpoint restored successfully",
                    "multi-seq split replay matched",
                    "seq-1-only decode independent of seq 0"],
        "scope": "Bounded hybrid rollback/full+partial checkpoint and multi-sequence replay logits. Several simultaneous contexts make 131072 unsafe; internal multi-seq fixture uses c256/np2/ub16.",
    },
    "save-load": {
        "binary": "test-save-load-state",
        "source": "tests/test-save-load-state.cpp",
        "args": ["-c", "131072", "-np", "2", "-b", "4096", "-ub", "2048", "-n", "16",
                 "-p", "The quick brown fox jumps over the lazy dog."],
        "timeout": 300,
        "markers": ["All tests passed."],
        "scope": "Sequential contexts at production total allocation; disk state replay, host/device sequence migration, and sequence-removal isolation. Short populated prefix, not full 64K utilization.",
    },
    "fragmented": {
        "binary": "test-state-restore-fragmented",
        "source": "tests/test-state-restore-fragmented.cpp",
        "args": ["-c", "256", "-np", "3", "-b", "256", "-ub", "256", "-n", "1"],
        "timeout": 180,
        "markers": ["processed prompt on seq 0, 1, 2",
                    "restored state into seq 1",
                    "SUCCESS - state restore works with fragmented KV cache"],
        "scope": "Preserves original 3-sequence c256 fragmented-allocation fixture. Checks restored bytes and subsequent decode, not expected logits or production slot count.",
    },
}

# Continue only diagnosed native comparison/state assertions. Unknown exits,
# crashes, allocation/init failures, missing placement evidence, and cleanup
# failures remain infrastructure aborts. Native sources/tolerances stay intact.
NATIVE_FAILURE_PATTERNS = {
    "rollback": (
        r"(?:full|partial) logits mismatch at position",
        r"dirty-ctx logits mismatch at position",
        r"multi-seq split replay logits mismatch",
        r"seq-1-only decode leaked seq 0 state \(ok=1,",
    ),
    "save-load": (
        r"error: generation differs from expected",
        r"sequence state is empty",
        r"sequence state length .* does not match expected length",
        r"removing sequence 0 changed sequence 1",
        r"seq (?:copy|set) data length .* does not match expected length",
    ),
    "fragmented": (
        r"FAILED to restore seq state into fragmented cache",
    ),
}

def recognized_native_failure(name, code, log):
    return code == 1 and any(re.search(pattern, log)
                            for pattern in NATIVE_FAILURE_PATTERNS[name])

def file_hash(path):
    return bench.digest(path)

def environment(library_dir, bf16_head):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("LLAMA_ARG_", "GGML_", "CUDA_", "GP100_")):
            env.pop(key)
    env.update(
        CUDA_VISIBLE_DEVICES=bench.GPU,
        CUDA_CACHE_DISABLE="1",
        GGML_CUDA_ALLREDUCE="internal",
        LD_LIBRARY_PATH=str(library_dir) + ":/home/j/.local/lib/foundry-p100/nccl-2.26.2:/usr/local/cuda-12.9/targets/x86_64-linux/lib",
    )
    if bf16_head:
        env["GGML_CUDA_GP100_BF16_HEAD"] = "1"
    return env

def source_proof(test):
    path = bench.SRC / "llama.cpp" / test["source"]
    original = subprocess.check_output(
        ["git", "show", BASELINE_COMMIT + ":llama.cpp/" + test["source"]],
        cwd=bench.SRC, timeout=10)
    current = path.read_bytes()
    if current != original:
        raise RuntimeError("Component harness source differs from the pinned baseline")
    return {"source": str(path), "sha256": hashlib.sha256(current).hexdigest(),
            "baseline_commit": BASELINE_COMMIT, "baseline_source_identical": True}

def mapped_libraries(pid):
    result = set()
    try:
        lines = Path("/proc/%d/maps" % pid).read_text().splitlines()
    except FileNotFoundError:
        return result
    for line in lines:
        fields = line.split()
        if len(fields) > 5 and fields[-1].startswith("/"):
            path = Path(fields[-1])
            if path.name.startswith(("libllama", "libggml")):
                result.add(path.resolve())
    return result

def expected_libraries(directory):
    return {p.resolve() for pattern in ("libllama*.so*", "libggml*.so*")
            for p in directory.glob(pattern) if p.is_file()}

def run_test(args, label, name):
    bench.require_guard()
    if bench.clients():
        raise RuntimeError("Primary GPU is occupied before component start")
    test = TESTS[name]
    run_dir = args.out / (label + "-" + name)
    run_dir.mkdir(mode=0o700)
    binary = bench.BASE / "build/bin" / test["binary"]
    libdir = Path(bench.PRODUCTION).parent if label == "baseline" else bench.BASE / "build/bin"
    expected = expected_libraries(libdir)
    if not expected or not any(p.name.startswith("libggml-cuda") for p in expected):
        raise RuntimeError("Expected CUDA backend libraries are missing")
    env = environment(libdir, label == "candidate" and args.bf16_head)
    proof = source_proof(test)
    command = [
        str(binary), "-m", bench.MODEL, "-ngl", "all", "--device", "CUDA0",
        "--split-mode", "none", "--fit", "off", "-fa", "on",
        "-ctk", "f16", "-ctv", "f16", "--seed", "42",
        "-t", str(args.threads), "-tb", str(args.threads),
        # llama INFO callbacks map to common TRACE (4), not default INFO (3).
        # Required full-offload evidence otherwise never reaches test.log.
        "-lv", "4",
    ] + test["args"]
    # GGML_BACKEND_DL is OFF for both builds. ldd verifies the intended
    # runtime-linked libraries; actual /proc maps provide independent evidence.
    linkage = subprocess.check_output(["ldd", str(binary)], env=env, text=True, timeout=15)
    (run_dir / "ldd.txt").write_text(linkage)
    bench.write(run_dir / "launch.json", {
        "command": command, "cwd": str(run_dir), "timeout_seconds": test["timeout"],
        "binary_sha256": file_hash(binary), "source": proof, "scope": test["scope"],
        "library_variant": label,
        "same_test_executable_for_both_library_variants": True,
        "environment": {k: env[k] for k in env if k.startswith(("CUDA_", "GGML_")) or k == "LD_LIBRARY_PATH"},
        "model_prior_audit_sha256": MODEL_PRIOR_AUDIT_SHA,
        "model_stat": {"size": Path(bench.MODEL).stat().st_size, "mtime_ns": Path(bench.MODEL).stat().st_mtime_ns},
    })
    seen, process, timeout_hit = set(), None, False
    started = time.monotonic()
    try:
        with (run_dir / "test.log").open("w") as log:
            # Keep the guard-owned process group. Guard/ExecStopPost can remove
            # this entire exact session group after interruption.
            process = subprocess.Popen(command, cwd=run_dir, env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            deadline = started + test["timeout"]
            while process.poll() is None:
                seen.update(mapped_libraries(process.pid))
                foreign = seen - expected
                if foreign:
                    raise RuntimeError("Component loaded libraries outside the selected variant")
                if time.monotonic() >= deadline:
                    timeout_hit = True
                    raise TimeoutError("Bounded component test expired")
                time.sleep(0.2)
            code = process.returncode
    finally:
        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            else:
                process.wait()
        bench.write(run_dir / "mapped-libraries.json", {str(p): file_hash(p) for p in sorted(seen)})
        bench.write(run_dir / "process-receipt.json", {
            "elapsed_seconds": time.monotonic() - started,
            "returncode": None if process is None else process.returncode,
            "timeout": timeout_hit,
        })
    log = (run_dir / "test.log").read_text(errors="replace")
    missing = [marker for marker in test["markers"] if marker not in log]
    skipped = bool(re.search(r"skipping (?:for|because)", log))
    full_offload = bool(re.search(r"offloaded\s+33/33\s+layers to GPU", log))
    mapped_cuda = any(p.name.startswith("libggml-cuda") for p in seen)
    result = {"case": name, "variant": label, "returncode": code,
              "required_markers_present": not missing, "missing_markers": missing,
              "skipped": skipped, "full_model_offload_observed": full_offload,
              "cuda_library_mapped": mapped_cuda, "scope": test["scope"],
              "recognized_native_failure": recognized_native_failure(name, code, log)}
    result["ok"] = code == 0 and not missing and not skipped and full_offload and mapped_cuda
    bench.write(run_dir / "result.json", result)
    if bench.clients():
        raise RuntimeError("Primary GPU still occupied after component exit")
    if not full_offload or not mapped_cuda:
        raise RuntimeError("Component placement evidence is missing; aborting comparison")
    if skipped:
        raise RuntimeError("Component skipped required coverage; aborting comparison")
    if code != 0 and not result["recognized_native_failure"]:
        raise RuntimeError("Unclassified component failure or crash; aborting comparison")
    if code == 0 and missing:
        raise RuntimeError("Successful component exit omitted required markers")
    # A diagnosed comparison failure is an outcome, not permission to pass.
    # Continue independent fresh-process cases so both variants get coverage.
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--variants", nargs="+", choices=("baseline", "candidate"), default=["baseline", "candidate"])
    parser.add_argument("--cases", nargs="+", choices=tuple(TESTS), default=list(TESTS))
    parser.add_argument("--bf16-head", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    bench.require_guard()
    if not 1 <= args.threads <= 32:
        raise ValueError("Use 1..32 CPU threads for bounded component work")
    if len(set(args.variants)) != len(args.variants) or len(set(args.cases)) != len(args.cases):
        raise ValueError("Duplicate variants/cases are not supported")
    args.out = args.out.absolute()
    target = args.out.resolve()
    if not target.is_relative_to(bench.BASE.resolve()) or target.is_relative_to(bench.SRC.resolve()):
        raise ValueError("Component outputs must remain in PRO storage outside git")
    if Path(bench.MODEL).stat().st_size != MODEL_BYTES:
        raise RuntimeError("Pinned model size changed")
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    (args.out / "component-tests.py").write_bytes(Path(__file__).read_bytes())
    results = []
    summary = {"complete": False, "ok": False, "results": results,
               "purpose": "component correctness, not serving performance or full-context utilization"}
    bench.write(args.out / "summary.json", summary)
    try:
        for label in args.variants:
            for name in args.cases:
                results.append(run_test(args, label, name))
                bench.write(args.out / "summary.json", summary)
    except BaseException as exc:
        summary["abort"] = {"type": type(exc).__name__, "detail": str(exc)}
        bench.write(args.out / "summary.json", summary)
        raise
    summary["complete"] = True
    summary["ok"] = all(result["ok"] for result in results)
    bench.write(args.out / "summary.json", summary)
    print(json.dumps(summary, sort_keys=True))
    if not summary["ok"]:
        raise SystemExit(1)

if __name__ == "__main__":
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt("Component test interrupted")
    signal.signal(signal.SIGTERM, interrupted)
    main()
