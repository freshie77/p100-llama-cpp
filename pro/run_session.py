#!/usr/bin/env python3
"""Launch a bounded primary-only benchmark with systemd recovery supervision."""
import argparse
import datetime
import json
from pathlib import Path
import re
import subprocess
import sys

BASE = Path(__file__).resolve().parents[2]
SRC = BASE / "src"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--timeout", type=int, default=1200)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--runner", default="pro/benchmark.py")
    p.add_argument("benchmark_args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    if not re.fullmatch("[a-z0-9-]{1,36}", a.label) or not 60 <= a.timeout <= 1800:
        raise ValueError("Use a short lowercase label and timeout 60..1800 seconds")
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    session = BASE / "sessions" / (stamp + "-" + a.label)
    unit = "andrew-pro-bench-" + a.label + "-" + stamp.lower()
    guard = SRC / "pro/session_guard.py"
    if not guard.is_file():
        raise RuntimeError("Reviewed session_guard.py is required before launch")
    trailing = a.benchmark_args
    if trailing[:1] == ["--"]:
        trailing = trailing[1:]
    runner = (SRC / a.runner).resolve()
    if not runner.is_relative_to((SRC / "pro").resolve()) or runner.suffix != ".py" or not runner.is_file():
        raise ValueError("Runner must be an existing Python harness inside this experiment's pro directory")
    # The guard must be systemd's MainPID. The workload wrapper belongs inside
    # its separately owned child group, so cancellation reaches the lock owner.
    benchmark = ["/usr/local/bin/andrew-workload", "/usr/bin/python3", str(runner),
                 "--out", str(session / "results")] + trailing
    recovery = "/usr/bin/python3 " + str(guard) + " recover --session " + str(session)
    command = ["sudo", "-n", "/usr/bin/systemd-run", "--unit=" + unit, "--service-type=exec",
               "--property=User=j", "--property=Group=j", "--property=WorkingDirectory=" + str(SRC),
               "--property=RuntimeMaxSec=" + str(a.timeout + 1500),
               "--property=TimeoutStopSec=600", "--property=KillMode=mixed",
               "--property=CPUAccounting=yes", "--property=MemoryAccounting=yes",
               "--property=Environment=PYTHONUNBUFFERED=1",
               "--property=ExecStopPost=" + recovery,
               "/usr/bin/python3", str(guard),
               "run", "--session", str(session), "--timeout", str(a.timeout), "--lock-timeout", "600", "--"] + benchmark
    description = {"unit": unit, "session": str(session), "command": command,
                   "benchmark_timeout_seconds": a.timeout, "systemd_deadline_seconds": a.timeout + 1500,
                   "recovery": recovery,
                   "supervision": {"main_pid": "session_guard.py",
                                   "workload_wrapper": "inside guard-owned benchmark child process group"}}
    print(json.dumps(description, indent=2), flush=True)
    if a.dry_run:
        return
    subprocess.run(["/usr/local/sbin/andrew-storage", "check"], check=True)
    (BASE / "sessions").mkdir(exist_ok=True)
    subprocess.run(command, check=True, timeout=30)
    (BASE / "sessions" / (session.name + "-launch.json")).write_text(json.dumps(description, indent=2) + "\n")

if __name__ == "__main__":
    main()
