#!/usr/bin/env python3
"""Guard the accepted combined-engine cutover; independent systemd recovery."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
from urllib.request import urlopen
import uuid

HERE = Path(__file__).resolve().parent
PYTHON = "/home/j/.local/share/uv/python/cpython-3.11.15-linux-x86_64-gnu/bin/python3"
CANDIDATE = Path("/mnt/archive-disks/disk13/andrew-runtime-storage/unified-p100-combined-35c227d")
MANIFEST = CANDIDATE / "build-manifest.json"
GLOBAL_LOCK = Path("/run/lock/andrew-qwen35-9b-p100-0400.lock")
RELEASE_LOCK = Path("/home/j/Andrew/ops/dave-continuity/polka-runtime-release.lock")
NATIVE = "andrew-qwen35-9b-only.service"
BROKER = "andrew-cognitive-inference.service"
CALLERS = ("andrew.service", "andrew-runtime-dmp.service", "andrew-conversation.service")
TARGETS = (NATIVE, BROKER, *CALLERS)
PROTECTED = (
    "andrew-qwen35-2b-delegate.service", "andrew-qwen35-9b-aux.service",
    "andrew-whisper.service", "andrew-nemotron-rcs.service",
    "andrew-audio-priority.service", "andrew-generative-audio.service",
    "andrew-generative-effects.service", "andrew-media-audio.service",
    "andrew-media-pulse.service", "andrew-memory3-ram-bank.service",
)
DROPS = {
    "combined.conf": Path("/etc/systemd/system") / (NATIVE + ".d") / "zzzzzz-combined-35c227d.conf",
    "broker.conf": Path("/etc/systemd/system") / (BROKER + ".d") / "zzzzzzz-combined-35c227d.conf",
}
PROPS_FIELDS = (
    "inference_backend_revision", "inference_state_configuration",
    "inference_state_features", "inference_state_instance",
    "total_slots", "modalities", "model_path", "build_info",
)
SAFE_ENV = (
    "CUDA_VISIBLE_DEVICES", "LLAMA_ARG_CTX_CHECKPOINTS", "LLAMA_ARG_CACHE_IDLE_SLOTS",
    "LLAMA_ARG_COGNITIVE_SCHEDULER", "LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS",
    "LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_OFFLOAD", "LD_LIBRARY_PATH",
)
REQUIRED_FEATURES = {
    "bounded_maintenance", "exact_cached_append", "full_hybrid_rewind_state",
    "numerical_readiness_validation", "deadline_weighted_batching",
    "numerically_safe_recurrent_reset", "isolated_numeric_sanitize",
    "sanitized_state_restore", "resident_prompt_protocol",
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def safe_error(error):
    value = str(error)
    return value if re.fullmatch(r"[a-z0-9_:.-]{1,160}", value) else type(error).__name__


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def exclusive_json(path, value):
    with Path(path).open("x") as stream:
        os.chmod(path, 0o600)
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def event(run, name, **fields):
    value = {"time": time.time(), "event": name, **fields}
    with (run / "events.jsonl").open("a") as stream:
        json.dump(value, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(value, sort_keys=True), flush=True)


def execute(arguments, timeout=900, privileged=False):
    command = list(map(str, arguments))
    if privileged and os.geteuid() != 0:
        command = ["sudo", "-n", *command]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        # Do not echo service logs, environment values, or raw exception payloads.
        raise RuntimeError("command_failed:" + Path(command[-len(arguments)]).name)
    return result.stdout


def systemctl(action, *units, timeout=900):
    return execute(["systemctl", action, *units], timeout=timeout, privileged=True)


def process(pid):
    if int(pid or 0) <= 0:
        return None
    proc = Path("/proc") / str(pid)
    fields = proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()
    return {
        "pid": int(pid), "start_ticks": int(fields[19]),
        "executable": str(proc.joinpath("exe").resolve()),
        "command_sha256": hashlib.sha256(proc.joinpath("cmdline").read_bytes()).hexdigest(),
    }


def same_process(identity):
    if not identity:
        return False
    try:
        current = process(identity["pid"])
        return current["start_ticks"] == identity["start_ticks"]
    except (OSError, ProcessLookupError, KeyError, ValueError):
        return False


def services(names):
    properties = ("Id", "LoadState", "ActiveState", "SubState", "UnitFileState",
                  "MainPID", "FragmentPath", "DropInPaths")
    result = execute(["systemctl", "show", *names,
                      *["--property=" + name for name in properties]], timeout=20)
    values = {}
    for block in result.strip().split("\n\n"):
        record = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        unit = record.get("Id")
        if not unit:
            continue
        record["MainPID"] = int(record.get("MainPID", 0))
        record["process"] = process(record["MainPID"])
        values[unit] = record
    require(set(names) <= set(values), "service_snapshot_incomplete")
    return values


def get(port, path="/health", timeout=10):
    with urlopen(f"http://127.0.0.1:{port}{path}", timeout=timeout) as response:
        return json.load(response)


def health(port, timeout=300):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            result = get(port, timeout=min(8, max(1, deadline-time.monotonic())))
            if result.get("ok") is True or result.get("status") == "ok":
                return result
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError("health_deadline_exceeded:" + str(port))


def native_binding():
    identity = services((NATIVE,))[NATIVE]["process"]
    require(identity is not None, "native_process_missing")
    pid = identity["pid"]
    raw = Path(f"/proc/{pid}/environ").read_bytes()
    environment = dict(item.split(b"=", 1) for item in raw.split(b"\0") if b"=" in item)
    selected = {key: environment[key.encode()].decode()
                for key in SAFE_ENV if key.encode() in environment}
    properties = get(8094, "/props")
    return {**identity, "executable_sha256": sha(identity["executable"]),
            "environment": selected,
            "properties": {key: properties.get(key) for key in PROPS_FIELDS}}


def protect(before):
    current = services(PROTECTED)
    for unit in PROTECTED:
        wanted, actual = before["protected"][unit], current[unit]
        require(wanted["ActiveState"] == actual["ActiveState"], "protected_state_changed:" + unit)
        require(wanted["process"] == actual["process"], "protected_process_changed:" + unit)
        require(wanted["FragmentPath"] == actual["FragmentPath"] and
                wanted["DropInPaths"] == actual["DropInPaths"], "protected_configuration_changed:" + unit)
    return current


def verify_candidate(expected_manifest=None):
    if expected_manifest:
        require(sha(MANIFEST) == expected_manifest, "candidate_manifest_changed")
    manifest = json.loads(MANIFEST.read_text())
    require(manifest.get("source_commit") == "35c227d", "unexpected_candidate_commit")
    require(bool(manifest.get("server_context_sha256")), "candidate_source_digest_missing")
    for name, expected in manifest["files_sha256"].items():
        path = CANDIDATE / name
        require(path.resolve().is_relative_to(CANDIDATE.resolve()), "candidate_artifact_outside_release")
        require(path.is_file() and sha(path) == expected, "candidate_artifact_mismatch")
    return manifest


def validate_native(binding, manifest, before):
    props, config = binding["properties"], binding["properties"]["inference_state_configuration"]
    require(binding["executable"] == str(CANDIDATE / "bin/llama-server"), "wrong_running_executable")
    require(binding["executable_sha256"] == manifest["files_sha256"]["bin/llama-server"], "running_binary_mismatch")
    require(props["inference_backend_revision"] == manifest["server_context_sha256"], "running_manifest_mismatch")
    require(props["total_slots"] == 2 and config["context_per_slot"] == 65536
            and config["parallel"] == 2, "native_context_capacity_changed")
    require(props["modalities"].get("vision") is True, "native_vision_missing")
    require(config["checkpoints"] == 0 and config["cognitive_scheduler"] is True, "native_state_policy_changed")
    require(config.get("background_prefill_slice_ms") == 1000, "adaptive_budget_not_active")
    require(binding["environment"].get("LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS") == "1000", "budget_environment_mismatch")
    require(binding["environment"].get("CUDA_VISIBLE_DEVICES") ==
            before["native"]["environment"].get("CUDA_VISIBLE_DEVICES"), "primary_gpu_changed")
    require(props.get("model_path") == before["native"]["properties"].get("model_path"), "model_changed")
    features = props.get("inference_state_features") or {}
    require(all(features.get(name, 0) >= 1 for name in REQUIRED_FEATURES), "native_capability_missing")
    slots = get(8094, "/slots")
    require(len(slots) == 2 and all(row["n_ctx"] == 65536 for row in slots), "native_slots_mismatch")


def wait_idle(timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        broker = get(8095)
        slots = get(8094, "/slots")
        if (broker.get("sleep", {}).get("ordinary_inflight") == 0 and
                broker.get("sleep", {}).get("native_requests_unresolved") == 0 and
                not any(slot.get("is_processing") for slot in slots)):
            return broker
        time.sleep(2)
    raise RuntimeError("no_idle_cutover_boundary")


def readiness(run, name, smoke=False, wait=360):
    target = run / (name + ".json")
    command = [PYTHON, str(run / "live_readiness.py"), "--wait-seconds", str(wait),
               "--output", str(target)]
    if smoke:
        command.append("--smoke")
    execute(command, timeout=wait + (260 if smoke else 30))
    value = json.loads(target.read_text())
    require(value.get("ready") is True, "runtime_conversation_not_ready")
    if smoke:
        require(value.get("smoke_passed") is True, "runtime_conversation_smoke_failed")
    return value


def timer_name(run):
    return "andrew-combined-guard-" + run.name


def arm_watchdog(run):
    unit = timer_name(run)
    execute(["systemd-run", "--quiet", "--unit=" + unit, "--uid=j", "--gid=j",
             "--on-active=15s", "--on-unit-inactive=15s",
             "--timer-property=AccuracySec=1s",
             "--property=Type=oneshot", "--property=TimeoutStartSec=2400",
             "--property=StandardOutput=append:" + str(run / "watchdog.log"),
             "--property=StandardError=append:" + str(run / "watchdog.log"),
             PYTHON, str(run / "guarded_cutover.py"), "watchdog", "--run-dir", str(run)],
            timeout=20, privileged=True)
    result = execute(["systemctl", "is-active", unit + ".timer"], timeout=10)
    require(result.strip() == "active", "independent_recovery_not_armed")
    event(run, "watchdog_armed", unit=unit, interval_seconds=15)


def disarm_watchdog(run):
    systemctl("stop", timer_name(run) + ".timer", timeout=20)
    event(run, "watchdog_disarmed", unit=timer_name(run))


@contextlib.contextmanager
def native_lock(wait=0, path=GLOBAL_LOCK):
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.monotonic() + wait
    try:
        while True:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("exclusive_primary_gpu_lock_busy" if path == GLOBAL_LOCK
                                       else "exclusive_runtime_release_lock_busy")
                time.sleep(1)
        yield
    finally:
        os.close(descriptor)


def stopped_phase(run, before, *, check_protected=True):
    event(run, "stopping_callers", units=list(CALLERS))
    systemctl("stop", *CALLERS, timeout=240)
    require(all(row["MainPID"] == 0 for row in services(CALLERS).values()), "caller_did_not_stop")
    if check_protected:
        protect(before)
    event(run, "stopping_broker_gracefully")
    systemctl("stop", BROKER, timeout=720)
    require(services((BROKER,))[BROKER]["MainPID"] == 0, "broker_did_not_stop")
    if check_protected:
        protect(before)


def verify_original_running(before):
    require(all(not path.exists() for path in DROPS.values()), "original_engine_overlay_not_restored")
    restored = native_binding()
    require(restored["executable"] == before["native"]["executable"] and
            restored["executable_sha256"] == before["native"]["executable_sha256"],
            "rollback_original_binary_mismatch")
    require(restored["properties"]["inference_backend_revision"] ==
            before["native"]["properties"]["inference_backend_revision"],
            "rollback_original_revision_mismatch")
    current = services(TARGETS)
    require(all(current[unit]["ActiveState"] == before["services"][unit]["ActiveState"]
                and current[unit]["MainPID"] > 0 for unit in TARGETS),
            "rollback_service_state_mismatch")
    return restored, current


def rollback_locked(run, before):
    if (run / "COMMITTED.json").exists():
        event(run, "rollback_skipped_committed")
        return
    if (run / "ROLLED_BACK.json").exists():
        return
    applied = run / "RESTORATION_APPLIED.json"
    if not applied.exists():
        event(run, "rollback_started")
        # Refuse unknown overlays before interrupting any running service.
        for name, destination in DROPS.items():
            if destination.exists():
                require(sha(destination) == before["configuration_sha256"][name],
                        "rollback_refuses_unowned_dropin")
        stopped_phase(run, before, check_protected=False)
        for name, destination in DROPS.items():
            if destination.exists():
                require(sha(destination) == before["configuration_sha256"][name],
                        "rollback_refuses_unowned_dropin")
                execute(["rm", "--", str(destination)], privileged=True, timeout=15)
        systemctl("daemon-reload", timeout=30)
        systemctl("restart", NATIVE, timeout=240)
        health(8094, 300)
        systemctl("start", BROKER, timeout=420)
        health(8095, 300)
        systemctl("start", *CALLERS, timeout=480)
        restored, restored_services = verify_original_running(before)
        exclusive_json(applied, {"applied_at": time.time(), "native": restored,
                                 "services": restored_services})
        event(run, "original_service_restoration_applied")
    else:
        # A diagnostic failure must never cause an endless native restart loop.
        event(run, "rollback_rechecking_conversation_without_restarts")
        verify_original_running(before)
    result = readiness(run, "rollback-readiness-" + uuid.uuid4().hex[:8], smoke=True)
    protected = services(PROTECTED)
    try:
        protect(before)
        protected_verified = True
    except RuntimeError as error:
        protected_verified = False
        event(run, "secondary_preservation_requires_review", error_code=safe_error(error))
    restored, restored_services = verify_original_running(before)
    exclusive_json(run / "ROLLED_BACK.json", {
        "completed_at": time.time(), "services": restored_services,
        "protected": protected, "protected_preservation_verified": protected_verified,
        "conversation_smoke": result,
    })
    event(run, "rollback_verified")
    disarm_watchdog(run)


def run_cutover(args):
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,52}", args.run_id) is not None, "invalid_run_id")
    require(args.watchdog_seconds >= 1200, "watchdog_deadline_too_short")
    os.umask(0o077)
    runs = HERE / "runs"
    runs.mkdir(mode=0o700, exist_ok=True)
    run = runs / args.run_id
    run.mkdir(mode=0o700)
    for name in ("guarded_cutover.py", "live_readiness.py", "combined.conf", "broker.conf"):
        shutil.copy2(HERE / name, run / name)
        os.chmod(run / name, 0o400)
    event(run, "preflight_started", evidence=str(run))
    with native_lock(), native_lock(path=RELEASE_LOCK):
        before = None
        armed = False
        mutated = False
        try:
            require(all(not path.exists() for path in DROPS.values()), "candidate_dropin_already_exists")
            manifest = verify_candidate()
            baseline_services = services(TARGETS)
            require(all(row["ActiveState"] == "active" and row["MainPID"] > 0
                        for row in baseline_services.values()), "all_original_services_must_be_running")
            before = {
                "schema": "andrew.combined-cutover-before.v1",
                "time": time.time(), "services": baseline_services,
                "protected": services(PROTECTED), "native": native_binding(),
                "runtime_release": str(Path("/home/j/Andrew/deploy/current").resolve()),
                "broker_release": str(Path("/home/j/Andrew/deploy/cognitive-broker/current").resolve()),
                "candidate_manifest_sha256": sha(MANIFEST),
                "candidate_manifest": manifest,
                "configuration_sha256": {name: sha(run / name) for name in DROPS},
                "controller": process(os.getpid()),
                "deadline": time.time() + args.watchdog_seconds,
            }
            require("Environment=LLAMA_ARG_COGNITIVE_PREFILL_SLICE_MS=1000\n" in
                    (run / "combined.conf").read_text(), "accepted_budget_configuration_changed")
            before["frozen_file_sha256"] = {name: sha(run / name) for name in
                ("guarded_cutover.py", "live_readiness.py", "combined.conf", "broker.conf")}
            exclusive_json(run / "before.json", before)
            os.chmod(run / "before.json", 0o400)
            readiness(run, "before-readiness", wait=120)
            exclusive_json(run / "before-broker.json", wait_idle())
            protect(before)
            arm_watchdog(run)
            armed = True
            exclusive_json(run / "MUTATIONS_STARTED.json", {"time": time.time()})
            event(run, "cutover_mutations_begin")
            mutated = True
            stopped_phase(run, before)
            for name, destination in DROPS.items():
                require(not destination.exists(), "dropin_appeared_during_preflight")
                execute(["install", "-m", "644", "--", str(run / name), str(destination)],
                        privileged=True, timeout=15)
            systemctl("daemon-reload", timeout=30)
            event(run, "starting_combined_native")
            systemctl("restart", NATIVE, timeout=240)
            health(8094, 300)
            manifest = verify_candidate(before["candidate_manifest_sha256"])
            binding = native_binding()
            validate_native(binding, manifest, before)
            exclusive_json(run / "combined-native.json", binding)
            protect(before)
            event(run, "starting_broker")
            systemctl("start", BROKER, timeout=420)
            broker_health = health(8095, 300)
            require(broker_health.get("ok") is True and broker_health.get("rolling_enabled") is True,
                    "broker_not_ready_for_rolling")
            exclusive_json(run / "after-broker.json", broker_health)
            event(run, "starting_callers", units=list(CALLERS))
            systemctl("start", *CALLERS, timeout=480)
            event(run, "waiting_for_runtime_conversation", timeout_seconds=360)
            proof = readiness(run, "after-readiness-and-smoke", smoke=True, wait=360)
            require(str(Path("/home/j/Andrew/deploy/current").resolve()) == before["runtime_release"] and
                    str(Path("/home/j/Andrew/deploy/cognitive-broker/current").resolve()) == before["broker_release"],
                    "runtime_release_changed_during_engine_cutover")
            final_native = native_binding()
            validate_native(final_native, manifest, before)
            protected = protect(before)
            final_services = services(TARGETS)
            require(all(row["ActiveState"] == "active" and row["MainPID"] > 0
                        for row in final_services.values()), "target_service_not_running")
            exclusive_json(run / "COMMITTED.json", {
                "completed_at": time.time(), "services": final_services,
                "native": final_native, "protected": protected,
                "conversation_smoke": proof,
                "integration_remaining": "native consecutive-turn cache, sister-slot and compaction qualification",
            })
            event(run, "combined_cutover_smoke_verified")
            disarm_watchdog(run)
            return 0
        except BaseException as error:
            event(run, "cutover_failed", error_type=type(error).__name__,
                  error_code=safe_error(error), mutations_started=mutated)
            if armed and mutated and before is not None and not (run / "COMMITTED.json").exists():
                # A second termination signal must not interrupt graceful recovery.
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                try:
                    rollback_locked(run, before)
                except BaseException as recovery_error:
                    event(run, "rollback_incomplete", error_type=type(recovery_error).__name__,
                          error_code=safe_error(recovery_error), watchdog_retained=True)
            elif armed:
                disarm_watchdog(run)
            return 1


def recovery(args, watchdog):
    run = args.run_dir.resolve(strict=True)
    before = json.loads((run / "before.json").read_text())
    if (run / "COMMITTED.json").exists() or (run / "ROLLED_BACK.json").exists():
        if watchdog:
            disarm_watchdog(run)
        return 0
    alive = same_process(before["controller"])
    overdue = time.time() > before["deadline"]
    if alive:
        if watchdog and overdue:
            event(run, "watchdog_deadline_signal")
            os.kill(before["controller"]["pid"], signal.SIGTERM)
        elif not watchdog:
            raise RuntimeError("controller_still_running_use_supervised_stop")
        return 0
    if not (run / "MUTATIONS_STARTED.json").exists():
        event(run, "preflight_abandoned_without_production_changes")
        disarm_watchdog(run)
        return 0
    if not watchdog:
        event(run, "manual_recovery_requested")
    else:
        event(run, "watchdog_controller_lost")
    try:
        with native_lock(wait=30), native_lock(wait=30, path=RELEASE_LOCK):
            if (run / "COMMITTED.json").exists() or (run / "ROLLED_BACK.json").exists():
                return 0
            rollback_locked(run, before)
        return 0
    except BaseException as error:
        event(run, "recovery_incomplete", error_type=type(error).__name__,
              error_code=safe_error(error), watchdog_retained=True)
        return 1



def verify_restoration(args):
    """Complete already-applied restoration using a corrected, separately frozen checker."""
    run = args.run_dir.resolve(strict=True)
    before = json.loads((run / "before.json").read_text())
    require((run / "RESTORATION_APPLIED.json").exists(), "restoration_not_already_applied")
    require(not (run / "COMMITTED.json").exists(), "cannot_verify_restoration_of_committed_run")
    require(not same_process(before["controller"]), "controller_still_running_use_supervised_stop")
    # A frozen watchdog may currently be performing its non-mutating check.
    # Hold both locks throughout this supplemental verification; it can neither
    # restart services nor issue concurrent probes while these locks are held.
    with native_lock(wait=180), native_lock(wait=180, path=RELEASE_LOCK):
        require(not same_process(before["controller"]), "controller_became_live")
        if (run / "ROLLED_BACK.json").exists():
            disarm_watchdog(run)
            return 0
        require(not (run / "COMMITTED.json").exists(), "cannot_verify_restoration_of_committed_run")
        for name, expected in before["frozen_file_sha256"].items():
            require(name in {"guarded_cutover.py", "live_readiness.py", "combined.conf", "broker.conf"},
                    "unexpected_frozen_guard_file")
            require(sha(run / name) == expected, "frozen_guard_evidence_changed")
        verify_original_running(before)
        protect(before)
        os.umask(0o077)
        evidence = run / ("supplemental-restoration-" + uuid.uuid4().hex[:12])
        evidence.mkdir(mode=0o700)
        shutil.copy2(HERE / "live_readiness.py", evidence / "live_readiness.py")
        os.chmod(evidence / "live_readiness.py", 0o400)
        exclusive_json(evidence / "provenance.json", {
            "schema": "andrew.combined-restoration-supplement.v1",
            "created_at": time.time(), "original_run": str(run),
            "original_before_sha256": sha(run / "before.json"),
            "corrected_guard_sha256": sha(Path(__file__)),
            "corrected_helper_sha256": sha(evidence / "live_readiness.py"),
            "reason": "disposable_probe_has_no_authoritative_typed_antecedents",
            "scope": "verify_applied_restoration_without_service_restarts",
        })
        event(run, "supplemental_restoration_verification_started", evidence=str(evidence))
        try:
            result = readiness(evidence, "readiness", smoke=True, wait=120)
            restored, restored_services = verify_original_running(before)
            protected = protect(before)
            exclusive_json(run / "ROLLED_BACK.json", {
                "completed_at": time.time(), "services": restored_services,
                "native": restored, "protected": protected,
                "protected_preservation_verified": True,
                "conversation_smoke": result, "supplemental_evidence": str(evidence),
                "original_guard_evidence_preserved": True,
            })
            event(run, "rollback_verified_with_canonical_participant", evidence=str(evidence))
            disarm_watchdog(run)
            return 0
        except BaseException as error:
            event(run, "supplemental_restoration_verification_incomplete",
                  evidence=str(evidence), error_type=type(error).__name__,
                  error_code=safe_error(error), watchdog_retained=True)
            return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    start = commands.add_parser("run", help="Perform one guarded cutover")
    start.add_argument("--run-id", required=True)
    start.add_argument("--watchdog-seconds", type=int, default=1800)
    for name in ("watchdog", "rollback", "verify-restoration"):
        recovery_parser = commands.add_parser(name)
        recovery_parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.operation == "run":
        def interrupted(signum, _frame):
            raise InterruptedError("cutover_supervisor_terminated")
        signal.signal(signal.SIGTERM, interrupted)
        signal.signal(signal.SIGINT, interrupted)
        return run_cutover(args)
    if args.operation == "verify-restoration":
        return verify_restoration(args)
    return recovery(args, watchdog=args.operation == "watchdog")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(json.dumps({"failure": type(error).__name__, "error_code": safe_error(error)}), flush=True)
        raise SystemExit(1)
