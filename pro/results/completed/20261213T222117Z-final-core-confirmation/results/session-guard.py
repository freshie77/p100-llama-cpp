#!/usr/bin/env python3
"""Own a bounded primary-GPU session and restore the original service."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import uuid

BASE = Path(__file__).resolve().parents[2]
SERVICE = "andrew-qwen35-9b-only.service"
LOCK = Path("/run/lock/andrew-qwen35-9b-p100-0400.lock")
GPU = "GPU-84d9e89a-352f-b30b-a38e-b82ba39c74ab"
URL = "http://127.0.0.1:8094/"
ENV_KEYS = {
    "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "OMP_NUM_THREADS",
    "GGML_CUDA_ALLREDUCE", "GGML_CUDA_DISABLE_GRAPHS",
    "GGML_CUDA_ENABLE_UNIFIED_MEMORY", "LLAMA_ARG_COGNITIVE_SCHEDULER",
    "LLAMA_ARG_CACHE_IDLE_SLOTS", "LLAMA_ARG_CACHE_RAM", "LLAMA_ARG_CTX_CHECKPOINTS",
    "LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_OFFLOAD",
    "LLAMA_ARG_IMAGE_MIN_TOKENS", "LLAMA_ARG_IMAGE_MAX_TOKENS",
}
SLOT_KEYS = ("id", "n_ctx", "is_processing", "external_paused", "inference_paused",
             "scheduler_paused", "id_task", "n_prompt_tokens",
             "n_prompt_tokens_processed", "n_prompt_tokens_cache")

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def atomic(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with open(temp, "w") as f:
        json.dump(value, f, indent=2, sort_keys=True)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def command(args, timeout=30):
    return subprocess.check_output(args, text=True, timeout=timeout).strip()

def service_command(action):
    prefix = [] if os.geteuid() == 0 else ["sudo", "-n"]
    subprocess.run(prefix + ["systemctl", action, SERVICE], check=True, timeout=90)

def service():
    keys = ["MainPID", "ActiveState", "SubState", "FragmentPath", "DropInPaths",
            "ExecStart", "User", "WorkingDirectory"]
    raw = command(["systemctl", "show", SERVICE] + [item for key in keys for item in ["-p", key]])
    return dict(line.split("=", 1) for line in raw.splitlines() if "=" in line)

def process(pid):
    pid = int(pid)
    stat = Path("/proc/%d/stat" % pid).read_text()
    tail = stat[stat.rfind(")") + 2:].split()
    return {"pid": pid, "start_ticks": int(tail[19]), "pgrp": int(tail[2]), "state": tail[0],
            "exe": str(Path("/proc/%d/exe" % pid).resolve())}

def same_process(identity):
    try:
        now = process(identity["pid"])
        return now["start_ticks"] == identity["start_ticks"] and now["exe"] == identity["exe"]
    except (OSError, ValueError):
        return False

def environ(pid):
    return dict(part.decode().split("=", 1) for part in
                Path("/proc/%d/environ" % pid).read_bytes().split(b"\0") if b"=" in part)

def gpu_clients():
    raw = command(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                   "--format=csv,noheader,nounits"], 15)
    rows = []
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            rows.append({"gpu": parts[0], "pid": int(parts[1]), "memory_mib": parts[2]})
    return rows

def http(route, data=None, timeout=15):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(URL + route, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        value = json.load(response)
    if isinstance(value, dict) and value.get("error"):
        raise RuntimeError("Native API error: " + str(value["error"]))
    return value

def slots():
    value = http("slots")
    if not isinstance(value, list) or len(value) != 2:
        raise RuntimeError("Expected exactly two native slots")
    return [{k: row[k] for k in SLOT_KEYS if k in row} for row in value]

def idle(rows):
    return all(not r.get("is_processing") and not r.get("external_paused")
               and not r.get("inference_paused") for r in rows)

def stable_idle(timeout=30):
    end = time.monotonic() + timeout
    previous = None
    stable_since = None
    while time.monotonic() < end:
        current = slots()
        if idle(current) and current == previous:
            if time.monotonic() - stable_since >= 2:
                return current
        else:
            stable_since = time.monotonic()
        previous = current
        time.sleep(0.4)
    raise RuntimeError("Production did not remain idle for two seconds")

def file_hashes(config):
    paths = [config["FragmentPath"]] + shlex.split(config.get("DropInPaths", ""))
    return {str(Path(p)): digest(p) for p in paths if p}

def live_snapshot(require_idle=True):
    config = service()
    if config.get("ActiveState") != "active" or int(config.get("MainPID", 0)) <= 0:
        raise RuntimeError("Primary service must already be active; refusing inactive service")
    pid = int(config["MainPID"])
    identity = process(pid)
    args = Path("/proc/%d/cmdline" % pid).read_bytes().decode().split("\0")
    args = [arg for arg in args if arg]
    env = {k: v for k, v in environ(pid).items() if k in ENV_KEYS}
    if env.get("CUDA_VISIBLE_DEVICES") != GPU:
        raise RuntimeError("Production is not pinned to the established primary GPU")
    maps = set()
    for line in Path("/proc/%d/maps" % pid).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[-1].startswith("/") and any(
                name in Path(parts[-1]).name for name in ("libllama", "libggml", "libmtmd")):
            maps.add(parts[-1])
    libraries = {p: digest(p) for p in sorted(maps)}
    if not libraries:
        raise RuntimeError("No actual mapped engine libraries found")
    clients = gpu_clients()
    if {c["pid"] for c in clients if c["gpu"] == GPU} != {pid}:
        raise RuntimeError("Unexpected primary GPU compute client before stop")
    protected = {}
    for row in clients:
        if row["gpu"] != GPU:
            protected[str(row["pid"])] = process(row["pid"])
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            raw = (proc / "cmdline").read_bytes()
            if len(raw) <= 8192 and any(name in raw for name in
                    (b"andrew_runtime/rcs_caption_bridge.py", b"andrew_runtime/auxiliary_audio_priority.py",
                     b"andrew_runtime/whisper", b"whisper-server")):
                protected[proc.name] = process(int(proc.name))
        except (OSError, ValueError):
            pass
    return {"service": config, "process": identity, "command": args, "environment": env,
            "config_sha256": file_hashes(config), "exe_sha256": digest(identity["exe"]),
            "mapped_engine_libraries_sha256": libraries, "gpu_clients": clients,
            "protected_processes": protected, "slots": stable_idle() if require_idle else slots()}

def protected_errors(before):
    return ["Protected process changed: " + pid for pid, p in before["protected_processes"].items()
            if not same_process(p)]

def validate_files(before):
    errors = []
    try:
        if digest(before["process"]["exe"]) != before["exe_sha256"]:
            errors.append("Original executable hash changed")
    except OSError as exc:
        errors.append("Cannot verify original executable: " + str(exc))
    try:
        current = service()
        for key in ("FragmentPath", "DropInPaths", "User", "WorkingDirectory"):
            if current.get(key) != before["service"].get(key):
                errors.append("Service configuration changed: " + key)
        original_exec = before["service"].get("ExecStart", "").split(" ; ignore_errors=", 1)[0]
        current_exec = current.get("ExecStart", "").split(" ; ignore_errors=", 1)[0]
        if current_exec != original_exec:
            errors.append("Service configuration changed: ExecStart")
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append("Cannot inspect current service configuration: " + str(exc))
    for group in ["config_sha256", "mapped_engine_libraries_sha256"]:
        for path, expected in before[group].items():
            try:
                if digest(path) != expected:
                    errors.append("File hash changed: " + path)
            except OSError as exc:
                errors.append("Cannot verify " + path + ": " + str(exc))
    return errors

def owned_members(child, session):
    if not child:
        return []
    matches = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            stat = (proc / "stat").read_text()
            tail = stat[stat.rfind(")") + 2:].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if tail[0] == "Z" or int(tail[2]) != child["pgrp"]:
            continue
        try:
            item = process(int(proc.name))
            if environ(item["pid"]).get("PRO_BENCH_SESSION") != str(session):
                raise RuntimeError("Foreign member in recorded benchmark process group")
            matches.append(item)
        except (FileNotFoundError, ProcessLookupError):
            pass
    return matches

def stop_child(child, session):
    members = owned_members(child, session)
    if not members:
        return
    os.killpg(child["pgrp"], signal.SIGTERM)
    end = time.monotonic() + 20
    while time.monotonic() < end:
        if not owned_members(child, session):
            return
        time.sleep(0.2)
    os.killpg(child["pgrp"], signal.SIGKILL)
    end = time.monotonic() + 10
    while time.monotonic() < end and owned_members(child, session):
        time.sleep(0.2)
    if owned_members(child, session):
        raise RuntimeError("Owned benchmark group did not exit")

def save_slots(session, state):
    before = state["before"]
    args = before["command"]
    if "--slot-save-path" not in args:
        raise RuntimeError("Production lacks native slot snapshot path")
    directory = Path(args[args.index("--slot-save-path") + 1])
    target = session / "opaque-snapshots"
    target.mkdir(mode=0o700)
    for row in before["slots"]:
        if slots() != before["slots"]:
            raise RuntimeError("Production progressed before snapshot; no stop performed")
        name = "pro-" + state["session_id"] + "-slot%d.bin" % row["id"]
        response = http("slots/%d?action=save" % row["id"], {"filename": name}, timeout=120)
        source = directory / name
        if source.is_symlink() or not source.is_file():
            raise RuntimeError("Expected regular native snapshot file")
        destination = target / name
        shutil.copyfile(source, destination)
        with open(destination, "rb") as f:
            os.fsync(f.fileno())
        snapshot_dir_fd = os.open(target, os.O_DIRECTORY)
        try:
            os.fsync(snapshot_dir_fd)
        finally:
            os.close(snapshot_dir_fd)
        sha = digest(destination)
        if sha != digest(source):
            raise RuntimeError("Snapshot copy checksum mismatch")
        state.setdefault("snapshots", []).append({"slot": row["id"], "live_path": str(source),
            "private_path": str(destination), "bytes": destination.stat().st_size,
            "sha256": sha, "native_receipt": response})
        atomic(session / "state.json", state)
        source.unlink()
        state["snapshots"][-1]["source_removed_after_verified_copy"] = True
        atomic(session / "state.json", state)
        if slots() != before["slots"]:
            raise RuntimeError("Production progressed during snapshot; no stop performed")

def wait_health(timeout=150):
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        try:
            if service().get("ActiveState") == "active" and http("health", timeout=2).get("status") == "ok":
                return
        except Exception as exc:
            last = str(exc)
        time.sleep(0.5)
    raise RuntimeError("Production did not become healthy: " + str(last))

def chat(messages, slot):
    payload = {"messages": messages, "id_slot": slot, "temperature": 0, "seed": 42,
               "max_tokens": 48, "cache_prompt": True, "stream": True,
               "stream_options": {"include_usage": True},
               "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(URL + "v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    started = time.monotonic_ns()
    first = None
    text = ""
    done = False
    finish = None
    timings = {}
    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            row = json.loads(raw)
            if row.get("error"):
                raise RuntimeError("Functional chat error: " + str(row["error"]))
            choices = row.get("choices") or [{}]
            delta = choices[0].get("delta", {}).get("content") or ""
            if delta:
                if first is None:
                    first = time.monotonic_ns()
                text += delta
            finish = choices[0].get("finish_reason") or finish
            timings = row.get("timings") or timings
    if not done or first is None or not finish:
        raise RuntimeError("Functional chat did not complete SSE")
    return {"content": text, "ttft_ms": (first - started) / 1e6,
            "total_ms": (time.monotonic_ns() - started) / 1e6, "timings": timings,
            "finish_reason": finish, "sse_done": done}

def functional_check(session):
    rows = stable_idle(20)
    slot = rows[-1]["id"]
    messages = [{"role": "user", "content":
                 "For this short engineering conversation, remember the phrase copper lantern. Reply with that phrase only."}]
    first = chat(messages, slot)
    messages.extend([{"role": "assistant", "content": first["content"]},
                     {"role": "user", "content":
                      "What phrase did I ask you to remember, and what is 17 plus 25? Reply with the phrase and the number."}])
    if any(r.get("is_processing") for r in slots()):
        raise RuntimeError("New production work arrived; preserve it and defer second functional turn")
    second = chat(messages, slot)
    result = {"first": first, "second": second, "slot": slot,
              "passed": "copper lantern" in first["content"].lower()
                        and "copper lantern" in second["content"].lower()
                        and re.search(r"\b42\b", second["content"]) is not None,
              "scope": "Direct native, self-contained two-turn SSE test; no Runtime history writes.",
              "cache_policy": "Native test cache remains; no racy production SLOT_RESTORE is issued."}
    atomic(session / "functional-check.json", result)
    if not result["passed"]:
        raise RuntimeError("Restored service failed self-contained phrase/arithmetic check")
    return result

def recover_locked(session, state):
    if not state.get("needs_recovery"):
        return {"skipped": True, "reason": "No pending recovery"}
    errors = []
    try:
        stop_child(state.get("child"), session)
    except Exception as exc:
        errors.append(str(exc))
    if owned_members(state.get("child"), session):
        raise RuntimeError("Refuse production start while owned benchmark group remains")
    foreign = [row for row in gpu_clients() if row["gpu"] == GPU]
    current = service()
    current_pid = int(current.get("MainPID", 0))
    if any(row["pid"] != current_pid for row in foreign):
        raise RuntimeError("Foreign primary compute client prevents safe production recovery")
    errors.extend(validate_files(state["before"]))
    service_command("start")
    wait_health()
    state["service_restored"] = True
    state["needs_recovery"] = False
    state["cache_restoration"] = "Opaque snapshots preserved. No automatic production SLOT_RESTORE: API has no atomic admission/restore guard. Existing Runtime/native-instance recovery remains responsible."
    atomic(session / "state.json", state)
    after = live_snapshot(require_idle=False)
    atomic(session / "after.json", after)
    if after["exe_sha256"] != state["before"]["exe_sha256"]:
        errors.append("Restored executable differs")
    if after["command"] != state["before"]["command"]:
        errors.append("Restored command differs")
    if after["environment"] != state["before"]["environment"]:
        errors.append("Restored whitelisted environment differs")
    if after["mapped_engine_libraries_sha256"] != state["before"]["mapped_engine_libraries_sha256"]:
        errors.append("Restored mapped engine libraries differ")
    errors.extend(protected_errors(state["before"]))
    try:
        functional_check(session)
    except Exception as exc:
        errors.append(str(exc))
    state["recovery_errors"] = errors
    state["recovery_verified"] = not errors
    state["recovered_at_unix"] = time.time()
    atomic(session / "state.json", state)
    atomic(session / "recovery.json", {"service_restored": True, "verified": not errors,
           "errors": errors, "cache_restoration": state["cache_restoration"]})
    if errors:
        raise RuntimeError("Service restarted, recovery qualification incomplete: " + repr(errors))
    return {"service_restored": True, "verified": True}

def session_path(value):
    path = Path(value).resolve()
    if not path.is_relative_to(BASE) or path.is_relative_to(BASE / "src") or path == BASE:
        raise argparse.ArgumentTypeError("Session must be private, under the PRO workspace and outside src")
    return path

def pending_recovery_state(session):
    """Inspect only this session before contending for another session's lease."""
    state_path = session / "state.json"
    if not state_path.exists():
        print("No session state; no action performed", flush=True)
        return None
    state = json.loads(state_path.read_text())
    if state.get("session") != str(session) or state.get("lock") != str(LOCK):
        raise RuntimeError("Recovery session identity mismatch")
    if not state.get("needs_recovery"):
        print(json.dumps({"skipped": True, "reason": "No pending recovery"}), flush=True)
        return None
    if state.get("guard") and same_process(state["guard"]):
        raise RuntimeError("Original guard is still alive; refuse duplicate recovery")
    return state


def stop_signal(signum, frame):
    raise InterruptedError("Guard received signal %d" % signum)

def run(args, lock):
    if args.session.exists():
        raise RuntimeError("Refuse overwriting existing session")
    args.session.mkdir(mode=0o700, parents=True)
    state = {"session_id": uuid.uuid4().hex, "guard": process(os.getpid()), "session": str(args.session),
             "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
             "lock": str(LOCK), "lock_inode": os.fstat(lock.fileno()).st_ino,
             "needs_recovery": False, "service_restored": False, "started_at_unix": time.time()}
    atomic(args.session / "state.json", state)
    error = None
    child_handle = None
    try:
        state["before"] = live_snapshot()
        atomic(args.session / "before.json", state["before"])
        atomic(args.session / "state.json", state)
        save_slots(args.session, state)
        if not same_process(state["before"]["process"]) or slots() != state["before"]["slots"]:
            raise RuntimeError("Production changed after snapshots; no stop performed")
        if validate_files(state["before"]) or protected_errors(state["before"]):
            raise RuntimeError("Pre-stop resource or source check changed")
        state["needs_recovery"] = True
        state["stop_requested_at_unix"] = time.time()
        atomic(args.session / "state.json", state)
        service_command("stop")
        if service().get("ActiveState") != "inactive":
            raise RuntimeError("Primary service did not stop")
        if any(row["gpu"] == GPU for row in gpu_clients()):
            raise RuntimeError("Primary GPU did not become exclusive")
        env = os.environ.copy()
        env.update(PRO_BENCH_GUARD_PID=str(os.getpid()), PRO_BENCH_SESSION=str(args.session))
        with open(args.session / "benchmark.log", "w") as log:
            child = subprocess.Popen(args.command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
            child_handle = child
            state["child"] = process(child.pid)
            state["benchmark_command"] = args.command
            atomic(args.session / "state.json", state)
            deadline = time.monotonic() + args.timeout
            while child.poll() is None:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Bounded benchmark time expired")
                changed = protected_errors(state["before"])
                if changed:
                    raise RuntimeError("Protected workload changed: " + repr(changed))
                time.sleep(0.5)
            state["benchmark_exit"] = child.returncode
            atomic(args.session / "state.json", state)
            if child.returncode != 0:
                raise RuntimeError("Benchmark failed with exit %d" % child.returncode)
    except BaseException as exc:
        error = repr(exc)
        state["run_error"] = error
        atomic(args.session / "state.json", state)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if state.get("needs_recovery"):
            try:
                recover_locked(args.session, state)
            except BaseException as exc:
                state["recovery_error"] = repr(exc)
                atomic(args.session / "state.json", state)
                error = error or repr(exc)
        if child_handle is not None:
            try:
                child_handle.wait(timeout=2)
            except subprocess.TimeoutExpired:
                state["child_reap_error"] = "Owned child still alive after recovery attempt"
                atomic(args.session / "state.json", state)
                error = error or state["child_reap_error"]
    print(json.dumps({"session": str(args.session), "error": error,
                      "service_restored": state.get("service_restored", False),
                      "recovery_verified": state.get("recovery_verified", False)}), flush=True)
    return 1 if error else 0

def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--session", type=session_path, required=True)
    run_parser.add_argument("--timeout", type=int, default=1200)
    run_parser.add_argument("--lock-timeout", type=int, default=0)
    run_parser.add_argument("command", nargs=argparse.REMAINDER)
    recovery = sub.add_parser("recover")
    recovery.add_argument("--session", type=session_path, required=True)
    args = parser.parse_args()
    if args.mode == "run":
        if args.command and args.command[0] == "--":
            args.command = args.command[1:]
        if not args.command or not 1 <= args.timeout <= 7200:
            parser.error("A benchmark command and bounded timeout in [1, 7200] are required")
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    # A cancelled queued MainPID may never have created a session. Its
    # ExecStopPost must not wait on, or interfere with, an unrelated lease.
    if args.mode == "recover" and pending_recovery_state(args.session) is None:
        return 0
    with open(LOCK, "a+") as lock:
        wait_seconds = args.lock_timeout if args.mode == "run" else 60
        if not 0 <= wait_seconds <= 900:
            parser.error("Lock timeout must be in [0, 900]")
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise SystemExit("Shared primary-GPU lease is held; no action performed")
                time.sleep(0.5)
        if args.mode == "run":
            return run(args, lock)
        # Re-read after acquisition: a previous recovery may have completed
        # while this process waited. Never act on the stale preflight copy.
        state = pending_recovery_state(args.session)
        if state is None:
            return 0
        print(json.dumps(recover_locked(args.session, state)), flush=True)
        return 0

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print("session_guard: " + repr(exc), file=sys.stderr, flush=True)
        sys.exit(1)
