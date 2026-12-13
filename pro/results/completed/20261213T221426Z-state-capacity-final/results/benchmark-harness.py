#!/usr/bin/env python3
"""Run matched private-server measurements under session_guard.py."""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

BASE = Path(__file__).resolve().parents[2]
SRC = BASE / "src"
SHARED = Path("/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/qwen35-9b-shared-20261213")
GPU = "GPU-84d9e89a-352f-b30b-a38e-b82ba39c74ab"
MODEL = "/mnt/archive-disks/disk13/andrew-runtime-storage/models/qwen3.5-9b-defiant-fable-uncensored/Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-Q4_K_M.gguf"
PRODUCTION = "/mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-resident-e9fcc42/bin/llama-server"
TEMPLATE = "/mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-incremental-20/cognitive-qwen35.jinja"
MMPROJ = "/mnt/archive-disks/disk13/andrew-runtime-storage/models/qwen3.5-9b-defiant-fable-uncensored/mmproj-BF16.gguf"

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()

def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")

def get(port, route, data=None, timeout=10):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/%s" % (port, route), data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)

def clients():
    raw = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                                   "--format=csv,noheader,nounits"], text=True)
    return [line for line in raw.splitlines() if line.startswith(GPU)]

def monitor(pid, out, stop):
    with open(out, "w") as f:
        while not stop.is_set():
            row = {"monotonic_ns": time.monotonic_ns(), "pid": pid}
            try:
                fields = "uuid,utilization.gpu,utilization.memory,memory.used,clocks.current.graphics,clocks.current.memory,power.draw,temperature.gpu,pstate"
                row["gpu_csv"] = subprocess.check_output(
                    ["nvidia-smi", "--id=" + GPU, "--query-gpu=" + fields,
                     "--format=csv,noheader,nounits"], text=True, timeout=5).strip()
                row["stat"] = Path("/proc/%d/stat" % pid).read_text().strip()
                row["status"] = [line for line in Path("/proc/%d/status" % pid).read_text().splitlines()
                                 if line.startswith(("VmRSS:", "VmHWM:", "Threads:"))]
                row["loadavg"] = Path("/proc/loadavg").read_text().strip()
            except (OSError, subprocess.SubprocessError) as exc:
                row["error"] = str(exc)
            f.write(json.dumps(row) + "\n")
            f.flush()
            stop.wait(0.5)

def load_protocol(out):
    (out / "benchmark-harness.py").write_bytes(Path(__file__).read_bytes())
    (out / "session-guard.py").write_bytes((SRC / "pro/session_guard.py").read_bytes())
    manifest = BASE / "build/build-manifest-pro.json"
    if manifest.is_file():
        (out / "candidate-build-manifest.json").write_bytes(manifest.read_bytes())
    native_manifest = BASE / "build/native-build-manifest.json"
    if native_manifest.is_file():
        (out / "candidate-native-build-manifest.json").write_bytes(native_manifest.read_bytes())
    path = SHARED / "common.py"
    expected = "5dffbac97f3cb17f3d8bb1fc4092d7b0a6dabec906f64a5d6ab22a648bd36742"
    if digest(path) != expected:
        raise RuntimeError("Shared common.py no longer matches the jointly frozen protocol")
    frozen = out / "common.py"
    frozen.write_bytes(path.read_bytes())
    corpus = Path("/home/j/Andrew/Andrew-runtime/benchmarks/fixed-conversation-v1.json")
    (out / "fixed-conversation-v1.json").write_bytes(corpus.read_bytes())
    write(out / "protocol-manifest.json", {"protocol_sha256": digest(frozen),
          "corpus_sha256": digest(corpus), "shared": str(SHARED), "production": PRODUCTION,
          "production_sha256": digest(PRODUCTION), "model": MODEL, "template_sha256": digest(TEMPLATE)})
    spec = importlib.util.spec_from_file_location("common_protocol", frozen)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    qualification_path = out / "qualification-v1.py"
    qualification_path.write_bytes((SHARED / "qualification-v1.py").read_bytes())
    qualifier = importlib.util.spec_from_file_location("frozen_qualification", qualification_path)
    module = importlib.util.module_from_spec(qualifier)
    qualifier.loader.exec_module(module)
    mod.qualification = module
    write(out / "qualification-manifest.json", {"sha256": digest(qualification_path), "path": str(qualification_path)})
    return mod, digest(path), digest(corpus)

def run_one(args, protocol, label, repeat, mode, slice_ms, extra=(), extra_env=None):
    run_dir = args.out / ("%02d-%s-%s" % (repeat, label, mode))
    run_dir.mkdir()
    binary = Path(getattr(args, "reference", PRODUCTION) if label == "baseline" else args.candidate)
    if clients():
        raise RuntimeError("Primary GPU is not exclusive before private server start: " + repr(clients()))
    with socket.socket() as probe:
        # Native HTTP listener uses address reuse; TIME_WAIT is not a live server.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.port))
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("LLAMA_ARG_", "GGML_", "CUDA_", "GP100_")):
            env.pop(key)
    env.update(CUDA_VISIBLE_DEVICES=GPU, CUDA_CACHE_DISABLE="1",
               LD_LIBRARY_PATH=str(binary.parent) + ":/home/j/.local/lib/foundry-p100/nccl-2.26.2:/usr/local/cuda-12.9/targets/x86_64-linux/lib",
               GGML_CUDA_ALLREDUCE="internal", LLAMA_ARG_COGNITIVE_SCHEDULER="1",
               LLAMA_ARG_CACHE_IDLE_SLOTS="0", LLAMA_ARG_CACHE_RAM="0", LLAMA_ARG_CTX_CHECKPOINTS="0",
               LLAMA_ARG_MMPROJ=MMPROJ, LLAMA_ARG_MMPROJ_OFFLOAD="1",
               LLAMA_ARG_IMAGE_MIN_TOKENS="1024", LLAMA_ARG_IMAGE_MAX_TOKENS="2048")
    if label != "baseline" and slice_ms:
        env["LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS"] = str(slice_ms)
    if label != "baseline" and args.bf16_head:
        env["GGML_CUDA_GP100_BF16_HEAD"] = "1"
    if extra_env:
        env.update(extra_env)
    state_dir = run_dir / "states"
    state_dir.mkdir()
    command = [str(binary), "--model", MODEL, "--host", "127.0.0.1", "--port", str(args.port),
               "--alias", "andrew-pro-benchmark", "--ctx-size", "131072", "--n-gpu-layers", "all",
               "--device", "CUDA0", "--split-mode", "none", "--fit", "off", "--batch-size", "4096",
               "--ubatch-size", "2048", "--parallel", "2", "--jinja", "--metrics", "--flash-attn", "on",
               "--no-webui", "--cache-type-k", "f16", "--cache-type-v", "f16",
               "--slot-save-path", str(state_dir), "--chat-template-file", TEMPLATE] + list(extra)
    write(run_dir / "launch.json", {"command": command, "environment": {k: v for k, v in env.items()
         if k.startswith(("LLAMA_", "GGML_", "CUDA_", "GP100_")) or k == "LD_LIBRARY_PATH"},
         "binary_sha256": digest(binary), "label": label, "block": repeat, "mode": mode})
    started = time.monotonic_ns()
    stop = threading.Event()
    with open(run_dir / "server.log", "w") as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        collector = threading.Thread(target=monitor, args=(process.pid, run_dir / "resources.jsonl", stop), daemon=True)
        collector.start()
        try:
            ready = False
            for _ in range(240):
                if process.poll() is not None:
                    raise RuntimeError("Private server exited: " + str(process.returncode))
                try:
                    ready = get(args.port, "health", timeout=1).get("status") == "ok"
                except Exception:
                    pass
                if ready:
                    break
                time.sleep(0.5)
            if not ready:
                raise TimeoutError("Model did not become ready within 120 seconds")
            write(run_dir / "startup.json", {"load_to_ready_ms": (time.monotonic_ns() - started) / 1e6,
                                            "pid": process.pid, "gpu_clients": clients()})
            mapped = set()
            for line in Path("/proc/%d/maps" % process.pid).read_text().splitlines():
                fields = line.split()
                if len(fields) > 5 and fields[-1].startswith("/") and any(name in fields[-1] for name in ("libllama", "libggml", "libmtmd")):
                    mapped.add(Path(fields[-1]))
            write(run_dir / "mapped-libraries.json", {str(path): digest(path) for path in sorted(mapped)})
            props = get(args.port, "props")
            write(run_dir / "props.json", props)
            native_manifest = args.out / "candidate-native-build-manifest.json"
            if binary.resolve() == (BASE / "build/bin/llama-server").resolve() and native_manifest.is_file():
                expected = json.loads(native_manifest.read_text())["server_context_sha256"]
                actual = props.get("inference_backend_revision")
                write(run_dir / "native-build-identity.json", {"expected": expected, "actual": actual,
                      "manifest_sha256": digest(native_manifest), "ok": actual == expected})
                if actual != expected:
                    raise RuntimeError("Candidate native backend revision does not match its manifest")
            write(run_dir / "slots-before.json", get(args.port, "slots"))
            with open(run_dir / "measurements.jsonl", "w") as measurements, contextlib.redirect_stdout(measurements):
                if mode == "qualify":
                    protocol.qualification.run(args.port, protocol, near_capacity=args.near_capacity)
                    import qualification_addons
                    (run_dir / "qualification-addons.py").write_bytes((SRC / "pro/qualification_addons.py").read_bytes())
                    qualification_addons.run(args.port, protocol)
                else:
                    protocol.run(args.port, mode=mode, reps=args.reps)
            write(run_dir / "slots-after.json", get(args.port, "slots"))
            if getattr(args, "template_check", False):
                from model_audit.template_checks import check_native
                check_native(args.port, run_dir)
            write(run_dir / "complete.json", {"ok": True, "end_ns": time.monotonic_ns()})
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            stop.set()
            collector.join(timeout=8)
    if clients():
        raise RuntimeError("Primary GPU still has clients after private server exit: " + repr(clients()))

def run_kernel(args):
    binary = BASE / "build/kernel/bf16-head-bench"
    if clients():
        raise RuntimeError("Primary GPU is not exclusive for the kernel comparison")
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=GPU, CUDA_CACHE_DISABLE="1",
               LD_LIBRARY_PATH="/usr/local/cuda-12.9/targets/x86_64-linux/lib")
    command = [str(binary), MODEL, "10970400", "21"]
    write(args.out / "kernel-launch.json", {"command": command, "binary_sha256": digest(binary),
          "source_head": subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip(),
          "environment": {"CUDA_VISIBLE_DEVICES": GPU, "CUDA_CACHE_DISABLE": "1"}})
    stop = threading.Event()
    with open(args.out / "kernel-results.jsonl", "w") as output, open(args.out / "kernel-stderr.log", "w") as errors:
        process = subprocess.Popen(command, env=env, stdout=output, stderr=errors)
        collector = threading.Thread(target=monitor, args=(process.pid, args.out / "resources.jsonl", stop), daemon=True)
        collector.start()
        try:
            code = process.wait(timeout=180)
            if code:
                raise RuntimeError("Kernel correctness/performance harness exited " + str(code))
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            stop.set()
            collector.join(timeout=8)
    write(args.out / "complete.json", {"ok": True, "kind": "exact-weight BF16 head kernel comparison"})

def require_guard():
    parent = int(os.environ.get("PRO_BENCH_GUARD_PID", "0"))
    session = os.environ.get("PRO_BENCH_SESSION")
    if parent <= 1 or not session or not Path(session).is_dir():
        raise RuntimeError("Run through session_guard.py; no benchmark lease was supplied")
    os.kill(parent, 0)
    lock_stat = os.stat("/run/lock/andrew-qwen35-9b-p100-0400.lock")
    owned = False
    for line in Path("/proc/locks").read_text().splitlines():
        parts = line.split()
        if len(parts) < 6 or parts[1] != "FLOCK" or parts[4] != str(parent):
            continue
        major, minor, inode = parts[5].split(":")
        if (int(major, 16), int(minor, 16), int(inode)) == (os.major(lock_stat.st_dev), os.minor(lock_stat.st_dev), lock_stat.st_ino):
            owned = True
    if not owned:
        raise RuntimeError("The specified session guard does not own the common GPU lock")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate", default=str(BASE / "build/bin/llama-server"))
    parser.add_argument("--reference", default=PRODUCTION,
                        help="Reference executable; default is the original production binary")
    parser.add_argument("--port", type=int, default=18994)
    parser.add_argument("--mode", choices=["core", "large", "interrupt", "tune", "qualify", "kernel"], default="core")
    parser.add_argument("--near-capacity", action="store_true")
    parser.add_argument("--template-check", action="store_true",
                        help="Check synthetic native rendering/tokenization after timed workloads")
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--slice-ms", type=float, default=100)
    parser.add_argument("--bf16-head", action="store_true")
    parser.add_argument("--only", choices=["baseline", "candidate", "both"], default="both")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--ubatch", type=int)
    parser.add_argument("--threads", type=int)
    args = parser.parse_args()
    require_guard()
    if not 1024 < args.port < 65536 or args.port == 8094:
        raise ValueError("Private port required")
    args.out.mkdir(parents=True, exist_ok=False)
    protocol, protocol_sha, corpus_sha = load_protocol(args.out)
    if args.mode == "kernel":
        run_kernel(args)
        return
    extra = []
    if args.batch: extra += ["--batch-size", str(args.batch)]
    if args.ubatch: extra += ["--ubatch-size", str(args.ubatch)]
    if args.threads: extra += ["--threads", str(args.threads), "--threads-batch", str(args.threads)]
    for block in range(args.blocks):
        order = ["baseline", "candidate"] if block % 2 == 0 else ["candidate", "baseline"]
        if args.only != "both": order = [args.only]
        for label in order:
            if digest(SHARED / "common.py") != protocol_sha:
                raise RuntimeError("Shared protocol changed during the session")
            corpus = Path("/home/j/Andrew/Andrew-runtime/benchmarks/fixed-conversation-v1.json")
            if digest(corpus) != corpus_sha:
                raise RuntimeError("Shared corpus changed during the session")
            run_one(args, protocol, label, block, args.mode, args.slice_ms, extra)
    write(args.out / "complete.json", {"ok": True, "blocks": args.blocks, "reps_per_block": args.reps})

if __name__ == "__main__":
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt("Benchmark interrupted; private child cleanup follows")
    signal.signal(signal.SIGTERM, interrupted)
    main()
