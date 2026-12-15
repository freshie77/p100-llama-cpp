#!/usr/bin/env python3
"""Bounded DMP readiness and attributed durable participant smoke; no credentials logged."""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
import uuid
from urllib.request import Request, urlopen
from urllib.error import HTTPError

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



PARTICIPANT_CONVERSATION = "dave-engineering-latency-20261204"
PARTICIPANT_BASE = "http://127.0.0.1:8766"


def require(condition, code):
    if not condition:
        raise RuntimeError(code)


def participant_client():
    # Existing owner-authorized engineering grant; never return or persist its value.
    credential_value = Path("/home/j/.config/andrew-engineering/dave-work.token").read_text().strip()
    require(bool(credential_value), "participant_credential_unavailable")

    def request(path, body=None, timeout=10):
        data = json.dumps(body).encode() if body is not None else None
        headers = {"Authorization": "Bearer " + credential_value, "Content-Type": "application/json"}
        try:
            with urlopen(Request(PARTICIPANT_BASE + path, data=data, headers=headers),
                         timeout=timeout) as response:
                value = json.load(response)
        except HTTPError as error:
            raise RuntimeError("participant_http_" + str(error.code)) from None
        require(isinstance(value, dict) and value.get("ok") is True, "participant_api_not_ok")
        return value
    return request


def participant_reply(receipt, message_id):
    """Accept only a completed canonical reply to this attributed durable turn."""
    require(receipt.get("ok") is True, "participant_receipt_not_ok")
    message = receipt.get("message") or {}
    require(message.get("message_id") == message_id
            and message.get("sender_id") == "dave"
            and message.get("role") == "operator"
            and message.get("conversation_id") == PARTICIPANT_CONVERSATION,
            "participant_receipt_identity_mismatch")
    state = message.get("state")
    require(state not in {"failed", "cancelled", "aborted"}, "participant_turn_failed")
    if state != "completed":
        return None
    require(isinstance(message.get("turn_id"), str) and bool(message["turn_id"]),
            "participant_receipt_turn_missing")
    replies = [reply for reply in receipt.get("replies", [])
               if isinstance(reply, dict)
               and reply.get("parent_message_id") == message_id
               and reply.get("conversation_id") == PARTICIPANT_CONVERSATION
               and reply.get("turn_id") == message["turn_id"]
               and reply.get("role") == "assistant"
               and reply.get("sender_id") == "andrew"]
    require(len(replies) == 1, "participant_canonical_reply_missing_or_ambiguous")
    reply = replies[0]
    require(reply.get("state") == "completed" and not reply.get("error_category")
            and (reply.get("metadata") or {}).get("canonical") is True
            and (reply.get("routing") or {}).get("canonical") is True,
            "participant_reply_not_canonical_completed")
    require(isinstance(reply.get("body"), str) and bool(reply["body"].strip()),
            "participant_reply_empty")
    return reply


def normalized_reply(value):
    return value.casefold().strip().strip(chr(34) + chr(39) + ".").strip()


async def participant_smoke(report, timeout=240):
    # conversation.probe is deliberately disposable. Its legacy unbound context
    # is rejected by working-boundary and participant-disclosure protections.
    # Exercise actual canonical history by submitting attributed participant turns.
    request = participant_client()
    deadline = time.monotonic() + timeout

    async def call(path, body=None):
        remaining = deadline - time.monotonic()
        require(remaining > 0, "participant_smoke_deadline_exceeded")
        return await asyncio.to_thread(request, path, body, min(10, max(0.1, remaining)))

    report["stage"] = "participant_identity"
    identity = await call("/api/participants/whoami")
    require((identity.get("speaker") or {}).get("participant_id") == "dave",
            "participant_identity_not_dave")
    await call("/api/participants/conversations", {
        "conversation_id": PARTICIPANT_CONVERSATION,
        "title": "Dave engineering latency verification; not owner conversation",
    })
    nonce = uuid.uuid4().hex
    words = ("amber", "birch", "cedar", "cobalt", "coral", "dawn", "elm", "fern",
             "jade", "maple", "moss", "oak", "orchid", "pine", "river", "willow")
    phrase = " ".join(words[int(char, 16)] for char in nonce[:4])
    cases = (
        ("Reply with exactly: " + phrase, phrase),
        ("Repeat the four-word phrase you just replied with. Reply with only that phrase.", phrase),
        ("What is 19 plus 23? Reply with only the number.", "42"),
    )
    rows = report["participant_smoke"] = []
    report["participant_conversation"] = PARTICIPANT_CONVERSATION
    report["participant_id"] = "dave"
    for index, (text, expected) in enumerate(cases):
        report["stage"] = "participant_smoke_" + str(index + 1)
        started = time.monotonic()
        row = {"case": index + 1, "expected": expected, "matched": False}
        rows.append(row)
        submission = await call("/api/participants/message", {
            "conversation_id": PARTICIPANT_CONVERSATION, "body": text,
            "idempotency_key": "combined-cutover-" + nonce + "-" + str(index),
        })
        submitted = submission.get("message") or {}
        require((submission.get("speaker") or {}).get("participant_id") == "dave"
                and submitted.get("sender_id") == "dave"
                and submitted.get("conversation_id") == PARTICIPANT_CONVERSATION,
                "participant_submission_identity_mismatch")
        message_id = submitted.get("message_id")
        require(isinstance(message_id, str) and re.fullmatch(r"msg-[a-f0-9]+", message_id),
                "participant_submission_message_missing")
        row["message_id"] = message_id
        row["accepted_at"] = submitted.get("created_at")
        while True:
            receipt = await call("/api/participants/messages/" + message_id)
            row["message_state"] = (receipt.get("message") or {}).get("state")
            reply = participant_reply(receipt, message_id)
            if reply is not None:
                break
            require(time.monotonic() < deadline, "participant_smoke_deadline_exceeded")
            await asyncio.sleep(min(1, max(0, deadline - time.monotonic())))
        actual = reply["body"].strip()
        row.update(
            reply_message_id=reply.get("message_id"), turn_id=reply.get("turn_id"),
            completed_at=reply.get("created_at"), canonical=True,
            matched=normalized_reply(actual) == normalized_reply(expected),
            reply_sha256=hashlib.sha256(actual.encode()).hexdigest(),
            reply_characters=len(actual), seconds=round(time.monotonic() - started, 3),
        )
        usage = (reply.get("metadata") or {}).get("inference_usage") or {}
        row["inference_usage"] = {name: usage.get(name) for name in
                                 ("cached_input", "fresh_input", "output", "source", "unit")}
        require(row["matched"], "participant_conversation_smoke_failed")
    report["smoke_passed"] = True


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
        await participant_smoke(report)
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
