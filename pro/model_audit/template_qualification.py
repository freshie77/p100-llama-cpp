#!/usr/bin/env python3
"""Bounded CPU-only template/tokenizer parity under original/candidate libraries."""
from __future__ import annotations
import argparse
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import template_checks as checks
bench = checks.bench

def cpu_environment(libdir):
    env = os.environ.copy()
    for key in list(env):
        if key.startswith(("LLAMA_ARG_", "GGML_", "CUDA_", "GP100_")):
            env.pop(key)
    env.update(CUDA_VISIBLE_DEVICES="", CUDA_CACHE_DISABLE="1", GGML_CUDA_ALLREDUCE="internal",
        LD_LIBRARY_PATH=str(libdir) + ":/home/j/.local/lib/foundry-p100/nccl-2.26.2:/usr/local/cuda-12.9/targets/x86_64-linux/lib",
        OMP_NUM_THREADS="1")
    return env

def run_bounded(command, env, out, stem, timeout=30):
    linkage = subprocess.check_output(["ldd", str(command[0])], env=env, text=True, timeout=10)
    (out / (stem + "-ldd.txt")).write_text(linkage)
    selected = Path(env["LD_LIBRARY_PATH"].split(":")[0]).resolve()
    resolved = {}
    for line in linkage.splitlines():
        if re.match(r"\s*lib(?:llama|ggml)", line):
            match = re.match(r"\s*(lib(?:llama|ggml)\S+)\s+=>\s+(/\S+)", line)
            if not match:
                raise RuntimeError("Missing or unrecognized selected engine library linkage")
            target = Path(match.group(2)).resolve()
            if not target.is_relative_to(selected):
                raise RuntimeError("CPU test resolves an engine library outside the selected variant")
            resolved[match.group(1)] = str(target)
    if not resolved:
        raise RuntimeError("No dynamic engine library was found in the CPU test linkage")
    bench.write(out / (stem + "-resolved-libraries.json"), resolved)
    process = None
    started = time.monotonic()
    try:
        with (out / (stem + "-stdout.txt")).open("w") as stdout, (out / (stem + "-stderr.txt")).open("w") as stderr:
            process = subprocess.Popen(command, cwd=out, env=env, stdout=stdout, stderr=stderr)
            code = process.wait(timeout=timeout)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        bench.write(out / (stem + "-process.json"), {
            "argv": [str(value) for value in command],
            "returncode": None if process is None else process.returncode,
            "elapsed_seconds": time.monotonic() - started,
            "timeout_seconds": timeout,
            "executable_sha256": bench.digest(command[0]),
            "environment": {k: env[k] for k in ("CUDA_VISIBLE_DEVICES", "CUDA_CACHE_DISABLE", "GGML_CUDA_ALLREDUCE", "LD_LIBRARY_PATH", "OMP_NUM_THREADS")},
        })
    if code != 0:
        raise RuntimeError("CPU qualification process failed: " + stem)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out = args.out.resolve()
    if not args.out.is_relative_to(bench.BASE.resolve()) or args.out.is_relative_to(bench.SRC.resolve()):
        raise ValueError("CPU qualification outputs must be outside git in the PRO workspace")
    if bench.digest(bench.TEMPLATE) != checks.TEMPLATE_SHA:
        raise RuntimeError("Production template fingerprint changed")
    os.umask(0o077)
    args.out.mkdir(parents=True, mode=0o700)
    (args.out / "template_qualification.py").write_bytes(Path(__file__).read_bytes())
    (args.out / "template_checks.py").write_bytes(Path(checks.__file__).read_bytes())
    (args.out / "template-fixture.json").write_bytes(checks.FIXTURE.read_bytes())
    proofs = {}
    for name in ("tests/test-chat-template.cpp", "tools/tokenize/tokenize.cpp", "src/llama-vocab.cpp", "common/chat.cpp"):
        path = bench.SRC / "llama.cpp" / name
        original = subprocess.check_output(["git", "show", "e9fcc42115953704eefab56485ca46c520660604:llama.cpp/" + name], cwd=bench.SRC, timeout=10)
        current = path.read_bytes()
        if original != current:
            raise RuntimeError("Template/tokenizer source differs from the pinned production baseline: " + name)
        proofs[name] = {"baseline_source_identical": True, "sha256": checks.sha_bytes(current)}
    bench.write(args.out / "source-proof.json", proofs)
    binaries = bench.BASE / "build/bin"
    results = {}
    for label, libdir in (("baseline", Path(bench.PRODUCTION).parent), ("candidate", binaries)):
        (args.out / label).mkdir()
        env = cpu_environment(libdir)
        results[label] = {}
        for append_tools in (True, False):
            name = "append-" + ("true" if append_tools else "false")
            case = args.out / label / name
            case.mkdir()
            bench.write(case / "fixture.json", checks.fixture_case(append_tools))
            render = [str(binaries / "test-chat-template"), "--no-common", "--json", str(case / "fixture.json"),
                      "--output", str(case / "rendered.txt"), bench.TEMPLATE]
            run_bounded(render, env, case, "render")
            prompt = (case / "rendered.txt").read_text()
            semantic_checks = checks.rendering_checks(prompt, append_tools)
            tokenize = [str(binaries / "llama-tokenize"), "-m", bench.MODEL, "-f", str(case / "rendered.txt"),
                        "--ids", "--no-bos", "--no-escape"]
            run_bounded(tokenize, env, case, "tokenize")
            ids_text = (case / "tokenize-stdout.txt").read_text()
            ids = json.loads(ids_text)
            if not isinstance(ids, list) or not ids or any(type(value) is not int for value in ids):
                raise RuntimeError("CPU tokenizer did not emit a token ID array")
            (case / "token-ids.txt").write_text(ids_text)
            result = {
                "rendering_checks": semantic_checks,
                "prompt_sha256": checks.sha_bytes(prompt.encode()),
                "prompt_bytes": len(prompt.encode()),
                "token_ids_sha256": checks.sha_bytes(checks.canonical(ids)),
                "token_count": len(ids),
                "ok": all(semantic_checks.values()),
            }
            results[label][name] = result
            bench.write(case / "result.json", result)
            if not result["ok"]:
                raise AssertionError("CPU synthetic rendering semantics failed: " + label + "/" + name)
    comparisons = {}
    for name in results["baseline"]:
        a, b = args.out / "baseline" / name, args.out / "candidate" / name
        comparisons[name] = {
            "full_rendered_bytes_equal": (a / "rendered.txt").read_bytes() == (b / "rendered.txt").read_bytes(),
            "full_token_output_bytes_equal": (a / "token-ids.txt").read_bytes() == (b / "token-ids.txt").read_bytes(),
            "full_token_id_arrays_equal": json.loads((a / "token-ids.txt").read_text()) == json.loads((b / "token-ids.txt").read_text()),
        }
    result = {
        "complete": True,
        "ok": all(all(row.values()) for row in comparisons.values()),
        "results": results,
        "comparisons": comparisons,
        "template_sha256": checks.TEMPLATE_SHA,
        "fixture_sha256": bench.digest(checks.FIXTURE),
        "scope": "Same unchanged CPU test executable with original/candidate linked libraries; vocabulary only, no GPU-visible device, no inference.",
        "native_api_parity": "Requires template_checks.check_native on the private native server.",
    }
    bench.write(args.out / "summary.json", result)
    print(json.dumps(result, sort_keys=True))
    if not result["ok"]:
        raise AssertionError("CPU template/tokenizer variants differ")

if __name__ == "__main__":
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt("CPU template qualification interrupted")
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    main()
