#!/usr/bin/env python3
"""Freeze exact retained production message arrays; never perform inference.

Reads production state and deployed pure projection code. Writes INPUTS only to
a new PRO-private directory outside every git checkout. Does not instantiate Runtime,
contact HTTP, modify archives/state, or emit prompt text.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import os
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

RUNTIME = Path("/home/j/Andrew/deploy/current/andrew_runtime")
STATE = Path("/mnt/archive-disks/disk13/andrew-runtime-storage/cognitive-inference/state")
CONSTITUTION = Path("/home/j/Andrew/Andrew-System/constitution.md")
FOUNDATION_SOURCES = Path("/home/j/Andrew/ops/dave-continuity/unified-cognitive-foundation-sources-v1.json")
PRIVATE = Path("/mnt/archive-disks/disk13/andrew-runtime-storage/engineering/workspaces/qwen35-9b-pro-20261213/private")

def sha(data):
    return hashlib.sha256(data).hexdigest()

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

def literal_text(node, constants):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        return constants[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return literal_text(node.left, constants) + literal_text(node.right, constants)
    raise ValueError("Unsupported foundation constant expression; review deployed code")

def pure_projection():
    # A namespace package avoids Runtime __init__ and all service construction.
    # The projection functions themselves come from the installed, hashed code.
    runtime = RUNTIME.resolve(strict=True)
    package = types.ModuleType("andrew_runtime")
    package.__path__ = [str(runtime)]
    package.__package__ = "andrew_runtime"
    sys.modules["andrew_runtime"] = package
    constants = {}
    for filename, name in [
        ("current_self_grounding.py", "EMBODIMENT_CONTRACT"),
        ("brain.py", "CONVERSATION_FRAME_CONTRACT"),
    ]:
        tree = ast.parse((runtime / filename).read_text())
        assign = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
        constants[name] = literal_text(assign.value, constants)
    constitution = CONSTITUTION.read_text(encoding="utf-8").strip()
    brain = types.ModuleType("andrew_runtime.brain")
    brain.CONVERSATION_FRAME_CONTRACT = constants["CONVERSATION_FRAME_CONTRACT"]
    brain.load_constitution = lambda: constitution
    sys.modules["andrew_runtime.brain"] = brain
    # This affects this offline process only. The deployed coordinator's
    # whitelisted environment was inspected and contains this exact path.
    os.environ["ANDREW_COGNITIVE_FOUNDATION_PATH"] = str(FOUNDATION_SOURCES)
    from andrew_runtime.inference_prompt import native_messages
    from andrew_runtime.cognitive_inference import foundation, digest
    return native_messages, foundation(), digest, runtime

def durable_new(path, data):
    with path.open("xb") as stream:
        os.chmod(path, 0o600)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=PRIVATE / "real-production-v1")
    args = parser.parse_args()
    out = args.out.absolute()
    if out.parent.resolve() != PRIVATE.resolve() or out.name != "real-production-v1":
        raise ValueError("This extractor writes only the authorized PRO-private input directory")
    if out.exists():
        raise FileExistsError("Frozen corpus exists; refusing to overwrite")
    native_messages, foundation, digest, runtime = pure_projection()
    log = STATE / "events.jsonl"
    with log.open("rb") as stream:
        snapshot_size = os.fstat(stream.fileno()).st_size
        snapshot = stream.read(snapshot_size)
    if not snapshot.endswith(b"\n"):
        snapshot = snapshot[:snapshot.rfind(b"\n") + 1]
    admissions, boundaries = {}, {}
    offset = 0
    event_count = 0
    for line_no, raw in enumerate(snapshot.splitlines(keepends=True), 1):
        offset_here = offset
        offset += len(raw)
        if b'"request_admitted"' not in raw and b'"ordered_messages_sha256"' not in raw:
            continue
        try:
            event = json.loads(raw)
        except ValueError:
            continue
        key = event.get("key", "")
        if not isinstance(key, str) or not key.startswith("production:"):
            continue
        request_key = (key, event.get("request_id"))
        if event.get("event") == "request_admitted":
            admissions[request_key] = event
            continue
        h = event.get("ordered_messages_sha256")
        if event.get("event") != "conversation_native_input_boundary" or not h:
            continue
        event_count += 1
        admission = admissions.get(request_key, {})
        boundaries.setdefault(h, []).append({
            "event": event,
            "event_line": line_no,
            "event_byte_offset": offset_here,
            "event_line_bytes": len(raw),
            "event_line_sha256": sha(raw),
            "prompt_tokens_reported": admission.get("occupied_prompt"),
        })
    matches = {}
    production_contexts = 0
    invalid_contexts = 0
    for source in sorted(STATE.glob("*.json")):
        try:
            raw = source.read_bytes()
            wrapper = json.loads(raw)
        except (OSError, ValueError):
            continue
        context = wrapper.get("context", {})
        key = context.get("key", "")
        if not isinstance(key, str) or not key.startswith("production:"):
            continue
        production_contexts += 1
        if digest(context) != wrapper.get("sha256"):
            invalid_contexts += 1
            continue
        stored = context.get("messages", [])
        for end in range(1, len(stored) + 1):
            if stored[end - 1].get("role") not in ("user", "system"):
                continue
            rows = native_messages([{"role": "system", "content": foundation["text"]}, *stored[:end]])
            if any(not isinstance(row.get("content", ""), (str, type(None))) for row in rows):
                continue
            h = digest(rows)
            event_matches = [b for b in boundaries.get(h, []) if b["event"].get("key") == key]
            if not event_matches:
                continue
            matched = max(event_matches, key=lambda b: b["event"].get("time", 0))
            event = matched["event"]
            tokens = matched["prompt_tokens_reported"]
            if not isinstance(tokens, int) or tokens <= 0:
                continue
            if event.get("private") is not False:
                continue
            if len(rows) != event.get("message_count") or digest(rows[-1].get("content")) != event.get("last_content_sha256"):
                raise ValueError("Input boundary evidence inconsistent")
            provenance = {
                "source_context_path": str(source),
                "source_context_file_sha256": sha(raw),
                "source_context_canonical_sha256": wrapper["sha256"],
                "source_generation": context.get("generation"),
                "source_last_used_unix_seconds": context.get("last_used"),
                "retained_prefix_end_exclusive": end,
                "ordered_messages_sha256": h,
                "message_count": len(rows),
                "canonical_native_messages_bytes": len(canonical(rows)),
                "prompt_tokens_reported": tokens,
                "recorded_event": event["event"],
                "event_time_utc": datetime.fromtimestamp(event["time"], timezone.utc).isoformat(),
                "event_revision": event.get("revision"),
                "event_generation": event.get("generation"),
                "event_log_path": str(log),
                "event_line": matched["event_line"],
                "event_byte_offset": matched["event_byte_offset"],
                "event_line_bytes": matched["event_line_bytes"],
                "event_line_sha256": matched["event_line_sha256"],
                "last_role": rows[-1].get("role"),
                "scope_class": "production",
                "exact_historical_ordered_messages_match": True,
                "original_full_http_envelope_available": False,
                "organic_user_interaction_proven": False,
            }
            matches[h] = {"messages": rows, "provenance": provenance}
    ranked = sorted(matches.values(), key=lambda c: (
        c["provenance"]["prompt_tokens_reported"],
        c["provenance"]["ordered_messages_sha256"]))
    if len(ranked) < 3:
        raise RuntimeError("Need at least three exact input matches with recorded prompt counts")
    indices = [0, len(ranked) // 2, len(ranked) - 1]
    selected = []
    for label, index in zip(("short", "medium", "full"), indices):
        row = ranked[index]
        selected.append({
            "id": "production-" + label + "-v1",
            "stratum": label,
            "selection_rank_zero_based": index,
            "messages": row["messages"],
            "provenance": row["provenance"],
        })
    envelope = {
        "temperature": 0,
        "seed": 42,
        "max_tokens": 64,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False, "andrew_append_tools": True},
    }
    inputs = {
        "schema": "andrew.production-replay-inputs.v1",
        "cases": selected,
        "common_chat_envelope": envelope,
    }
    input_bytes = canonical(inputs) + b"\n"
    source_files = [
        runtime / "cognitive_inference.py", runtime / "inference_prompt.py",
        runtime / "conversation_public_wire.py", runtime / "conversation_private_native.py",
        runtime / "conversation_commit_boundary.py", runtime / "cognitive_inference_service.py",
        runtime / "brain.py", runtime / "current_self_grounding.py",
        CONSTITUTION, FOUNDATION_SOURCES,
    ]
    manifest = {
        "schema": "andrew.production-replay-provenance.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "inputs_file": "inputs.json",
        "inputs_sha256": sha(input_bytes),
        "inputs_bytes": len(input_bytes),
        "foundation_version": foundation["version"],
        "foundation_text_sha256": sha(foundation["text"].encode()),
        "source_files_sha256": {str(f): sha(f.read_bytes()) for f in source_files},
        "event_log_snapshot_bytes": len(snapshot),
        "event_log_snapshot_sha256": sha(snapshot),
        "production_contexts_examined": production_contexts,
        "invalid_context_digests_skipped": invalid_contexts,
        "production_input_boundaries_examined": event_count,
        "eligible_unique_exact_matches": len(ranked),
        "selection": "Shortest, upper median, and longest recorded occupied_prompt among exact-match retained production inputs. All message arrays are complete; no truncation or padding. 'full' means longest selected real context, not 64K capacity.",
        "historical_envelope_limit": "Exact ordered native messages are proven by recorded hashes. Original tools/schema/sampling envelope and resident descriptors are not retained here. Use the explicit common envelope and make no claim of exact historical HTTP replay or Runtime end-to-end behavior.",
        "privacy": "Private source inputs outside git and outside the shared directory. Prior assistant rows are historical input context, not new experiment results. Neither inputs nor inference results are shared.",
        "cases": [{k: v for k, v in case.items() if k != "messages"} for case in selected],
        "common_chat_envelope": envelope,
        "freeze_status": "PRO-private functional qualification only; shared comparisons use the separately agreed public or synthetic corpus",
    }
    out.mkdir(mode=0o700)
    durable_new(out / "inputs.json", input_bytes)
    durable_new(out / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True).encode() + b"\n")
    dfd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    print(json.dumps({
        "inputs_path": str(out / "inputs.json"),
        "inputs_sha256": manifest["inputs_sha256"],
        "manifest_sha256": sha((out / "manifest.json").read_bytes()),
        "eligible_matches": len(ranked),
        "cases": [
            {"id": c["id"], "messages": c["provenance"]["message_count"],
             "recorded_prompt_tokens": c["provenance"]["prompt_tokens_reported"],
             "ordered_messages_sha256": c["provenance"]["ordered_messages_sha256"]}
            for c in selected
        ],
    }, indent=2))

if __name__ == "__main__":
    main()
