#!/usr/bin/env python3
"""Bounded live DMP readiness and disposable conversation smoke; no credentials logged."""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
import uuid
from urllib.request import urlopen

RUNTIME = Path("/home/j/Andrew/deploy/current")
sys.path.insert(0, str(RUNTIME))
from andrew_runtime import dmp
from andrew_runtime.runtime_tool_intent import RuntimeToolIntentDispatcher


def safe_error(error: BaseException) -> str:
    value = str(error)
    return value if re.fullmatch(r"[A-Za-z0-9_:.-]{1,160}", value) else type(error).__name__


def get_health(port: int) -> dict:
    with urlopen(f"http://127.0.0.1:{port}/health", timeout=8) as response:
        value = json.load(response)
    if value.get("ok") is not True and value.get("status") != "ok":
        raise RuntimeError(f"health_not_ready_{port}")
    if port in (8768, 8766) and value.get("started") is not True:
        raise RuntimeError(f"runtime_not_started_{port}")
    return {"ok": True, "started": value.get("started")}


def dispatcher(timeout: float = 10) -> RuntimeToolIntentDispatcher:
    pid = subprocess.check_output(
        ["systemctl", "show", "andrew-runtime-dmp.service", "-p", "MainPID", "--value"],
        text=True, timeout=5).strip()
    if not pid.isdigit() or int(pid) <= 0:
        raise RuntimeError("runtime_dmp_process_not_started")
    # Read only the already-authorized service credential, never print/persist it.
    values = dict(item.split(b"=", 1) for item in
                  Path(f"/proc/{pid}/environ").read_bytes().split(b"\0") if b"=" in item)
    permitted = ("ANDREW_RUNTIME_TOOL_DMP_TOKEN", "ANDREW_RUNTIME_TOOL_DMP_HOST",
                 "ANDREW_RUNTIME_TOOL_DMP_PORT", "ANDREW_RUNTIME_TOOL_DMP_PATH")
    environment = {key: values[key.encode()].decode() for key in permitted if key.encode() in values}
    client = RuntimeToolIntentDispatcher.from_environment(environment)
    if client is None:
        raise RuntimeError("runtime_tool_authentication_not_configured")
    return dataclasses.replace(client, timeout_seconds=timeout)


async def command(name: str, payload: dict, timeout: float = 10) -> dict:
    request = dmp.make_command(
        name, source="runtime-tool", destination="runtime",
        request_id="combined-cutover-" + uuid.uuid4().hex, payload=payload)
    return await asyncio.wait_for(
        dispatcher(timeout)._dispatch_async(request, expected_name=name + ".result"),
        timeout=timeout + 12)


def response_payload(result: dict) -> dict:
    response = result.get("response")
    return response.get("payload", {}) if isinstance(response, dict) else {}


async def ready_once(progress: dict) -> dict:
    health = {}
    for port in (8094, 8095, 8768, 8766):
        progress["stage"] = "health_" + str(port)
        health[str(port)] = get_health(port)
        progress["health"] = dict(health)
    progress["stage"] = "dmp_registry"
    registry = await command("dmp.status", {})
    departments = registry.get("departments", {})
    if registry.get("ok") is not True or "conversation" not in departments:
        raise RuntimeError("conversation_not_registered")
    progress["registered_departments"] = sorted(departments)
    progress["stage"] = "conversation_status"
    status_result = await command("conversation.probe", {"operation": "status"})
    status = response_payload(status_result)
    if status_result.get("ok") is not True or status.get("connected") is not True:
        raise RuntimeError("conversation_transport_not_ready")
    return {
        "ready": True, "health": health,
        "registered_departments": sorted(departments),
        "conversation": {
            "connected": True,
            "active_request_count": len(status.get("active_requests", [])),
            "heartbeat_sequence": status.get("heartbeat_sequence"),
            "reconnect_attempts": status.get("reconnect_attempts"),
        },
    }


async def main_async(args: argparse.Namespace, report: dict) -> dict:
    deadline = time.monotonic() + args.wait_seconds
    attempts = 0
    last_failure = "not_attempted"
    while time.monotonic() < deadline:
        attempts += 1
        try:
            report.update(await asyncio.wait_for(ready_once(report), timeout=min(55, max(1, deadline-time.monotonic()))))
            break
        except (Exception, asyncio.TimeoutError) as error:
            # Exception messages can contain transport details; keep only the type.
            last_failure = safe_error(error)
            report["last_failure_code"] = last_failure
            await asyncio.sleep(min(2, max(0, deadline-time.monotonic())))
    else:
        raise RuntimeError("readiness_deadline_exceeded:" + last_failure)
    report["readiness_attempts"] = attempts
    report["ready_at"] = time.time()
    if args.smoke:
        cases = [
            ("Reply with exactly: cedar lantern", [], "cedar lantern"),
            ("What was the temporary phrase? Reply with only that phrase.",
             [{"role": "operator", "body": "The temporary phrase is cedar lantern."},
              {"role": "assistant", "body": "cedar lantern"}], "cedar lantern"),
            ("What is 19 plus 23? Reply with only the number.", [], "42"),
        ]
        report["disposable_smoke"] = []
        for index, (text, context, expected) in enumerate(cases):
            report["stage"] = "smoke_" + str(index + 1)
            started = time.monotonic()
            result = await command("conversation.probe", {"text": text, "context": context}, timeout=60)
            payload = response_payload(result)
            actual = str(payload.get("reply", "")).strip()
            matched = actual.casefold().strip("\"'. \n") == expected.casefold()
            row = {
                "expected": expected, "matched": matched,
                "transport_ok": result.get("ok") is True,
                "conversation_ok": payload.get("conversation_ok") is True,
                "seconds": round(time.monotonic() - started, 3),
                "status": payload.get("status"),
            }
            report["disposable_smoke"].append(row)
            if not (row["transport_ok"] and row["conversation_ok"] and matched):
                raise RuntimeError("disposable_conversation_smoke_failed")
        report["smoke_passed"] = True
    report["stage"] = "verified"
    report["completed_at"] = time.time()
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-seconds", type=float, default=360)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Use a new readiness evidence path")
    report = {"schema": "andrew.combined-cutover-readiness.v1", "started_at": time.time()}
    try:
        asyncio.run(main_async(args, report))
        code = 0
    except BaseException as error:
        report.update(ready=False, error_type=type(error).__name__,
                      error_code=safe_error(error), completed_at=time.time())
        code = 1
    with args.output.open("x") as stream:
        os.chmod(args.output, 0o600)
        json.dump(report, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({"evidence": str(args.output), "ready": report.get("ready", False),
                      "smoke_passed": report.get("smoke_passed", False)}), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
