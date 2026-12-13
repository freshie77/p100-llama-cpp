#!/usr/bin/env python3
"""Private functional replay of exact historical ordered message arrays.

Run only via pro/run_session.py --runner pro/model_audit/replay_qualification.py.
The original HTTP envelope is unavailable: this is explicit greedy replay.
Inputs, generated content and measurements stay in the private guarded session.
Public summaries contain hashes/counts/JSON validity only. No shared ranking.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import traceback
import types

PRO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PRO))
import benchmark as bench

PRIVATE = bench.BASE / "private/real-production-v1"
INPUT_SHA = "2222df557986e825b955556b99feccf54a85efda815279761153ed0a91c98b06"
MANIFEST_SHA = "772d3d756ecaa1948170ea1b8b0b4306f47910d61722336a507cc8ec8e3c7afc"
CASE_IDS = ["production-short-v1", "production-medium-v1", "production-full-v1"]

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()

def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()

def pin_inputs(out):
    copied = {}
    for name, expected in (("inputs.json", INPUT_SHA), ("manifest.json", MANIFEST_SHA)):
        data = (PRIVATE / name).read_bytes()
        if sha_bytes(data) != expected:
            raise RuntimeError("Private replay input/provenance hash changed")
        target = out / ("private-replay-" + name)
        with target.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        copied[name] = json.loads(data)
    data, provenance = copied["inputs.json"], copied["manifest.json"]
    if provenance["inputs_sha256"] != INPUT_SHA or data["schema"] != "andrew.production-replay-inputs.v1":
        raise RuntimeError("Private replay corpus provenance is inconsistent")
    if [case["id"] for case in data["cases"]] != CASE_IDS:
        raise RuntimeError("Expected all three complete private input cases")
    for case in data["cases"]:
        proof = case["provenance"]
        if (not proof["exact_historical_ordered_messages_match"]
                or len(case["messages"]) != proof["message_count"]
                or sha_bytes(canonical(case["messages"])) != proof["ordered_messages_sha256"]):
            raise RuntimeError("Exact historical message-array hash validation failed")
        if not case["messages"] or case["messages"][0].get("role") != "system":
            raise RuntimeError("Runtime foundation row is missing")
    return data

def json_validity(content):
    def reject_constant(value):
        raise ValueError("Non-JSON numeric constant")
    try:
        parsed = json.loads(content, parse_constant=reject_constant)
    except (ValueError, TypeError):
        return {"valid_json": False, "json_type": None}
    return {"valid_json": True, "json_type": type(parsed).__name__}

class ReplayProtocol:
    def __init__(self, common, inputs, limit, label, block, records):
        self.common = common
        self.inputs = inputs
        self.limit = limit
        self.label = label
        self.block = block
        self.records = records

    def run(self, port, mode="private-replay", reps=1):
        if mode != "private-replay" or reps != 1:
            raise ValueError("Private functional replay runs one complete pass per server leg")
        common = self.common
        props = common.post(port, "props")
        cfg = props["inference_state_configuration"]
        if cfg["context_per_slot"] != 65536 or cfg["parallel"] != 2:
            raise RuntimeError("Private replay context does not match production capacity")
        common.emit(case="private-replay-metadata", input_sha256=INPUT_SHA,
                    provenance_sha256=MANIFEST_SHA, config=cfg,
                    purpose="private functional qualification; excluded from cross-experiment ranking",
                    original_http_envelope_available=False, input_truncation=False)
        original_req = common.req
        # common.chat retains its exact SSE/accounting implementation. Add the
        # explicitly recorded template keyword before dispatch and request hashing.
        def replay_request(selected_port, path, data=None, timeout=150):
            if selected_port != port or port in (8094, 8095):
                raise RuntimeError("Replay attempted to leave its private server")
            if path == "v1/chat/completions":
                if data is None:
                    raise RuntimeError("Replay request body missing")
                data["chat_template_kwargs"]["andrew_append_tools"] = True
            return original_req(selected_port, path, data, timeout=timeout)
        common.req = replay_request
        try:
            for case in self.inputs["cases"]:
                bench.require_guard()
                before = common.post(port, "slots")
                if any(slot.get("is_processing") for slot in before):
                    raise RuntimeError("Private slot was busy before isolated replay")
                row = common.chat(port, case["id"], case["messages"], self.limit,
                                  self.block, slot=0, bg=False, cache=False)
                proof = case["provenance"]
                usage = row.get("usage") or {}
                content = row["content"]
                observation = {
                    "case": case["id"],
                    "label": self.label,
                    "block": self.block,
                    "input_ordered_messages_sha256": proof["ordered_messages_sha256"],
                    "input_message_count": proof["message_count"],
                    "historical_prompt_tokens": proof["prompt_tokens_reported"],
                    "replay_prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "generated_characters": len(content),
                    "output_sha256": sha_bytes(content.encode()),
                    "common_output_digest": row["digest"],
                    "request_sha256": row["request"],
                    "finish_reason": row["finish"],
                    "output_limit": self.limit,
                    **json_validity(content),
                }
                if isinstance(usage.get("prompt_tokens"), int) and usage["prompt_tokens"] + self.limit >= 65536:
                    raise RuntimeError("Replay exceeded production per-slot capacity guard")
                self.records.append(observation)
                common.emit(record_type="private-replay-receipt", **observation)
        finally:
            common.req = original_req

def comparisons(records):
    result = []
    for case in CASE_IDS:
        rows = [r for r in records if r["case"] == case]
        base = [r for r in rows if r["label"] == "baseline"]
        candidate = [r for r in rows if r["label"] == "candidate"]
        base_hashes = sorted({r["output_sha256"] for r in base})
        candidate_hashes = sorted({r["output_sha256"] for r in candidate})
        result.append({
            "case": case,
            "baseline_samples": len(base),
            "candidate_samples": len(candidate),
            "baseline_output_hashes": base_hashes,
            "candidate_output_hashes": candidate_hashes,
            "all_outputs_identical": bool(base and candidate) and len(set(base_hashes + candidate_hashes)) == 1,
            "baseline_valid_json": [r["valid_json"] for r in base],
            "candidate_valid_json": [r["valid_json"] for r in candidate],
            "baseline_ended_at_output_limit": [r["finish_reason"] == "length" for r in base],
            "candidate_ended_at_output_limit": [r["finish_reason"] == "length" for r in candidate],
            "semantic_review_required": True,
        })
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--candidate", default=str(bench.BASE / "build/bin/llama-server"))
    parser.add_argument("--port", type=int, default=18994)
    parser.add_argument("--slice-ms", type=float, default=1000)
    parser.add_argument("--bf16-head", action="store_true")
    parser.add_argument("--blocks", type=int, choices=(1, 2), default=1)
    parser.add_argument("--limit", type=int, choices=(512, 1024), default=512)
    args = parser.parse_args()
    bench.require_guard()
    if not 1024 < args.port < 65536 or args.port in (8094, 8095):
        raise ValueError("Use a private native port")
    if not 0 <= args.slice_ms <= 1000:
        raise ValueError("Invalid candidate prefill slice")
    args.out = args.out.absolute()
    resolved = args.out.resolve()
    if not resolved.is_relative_to(bench.BASE.resolve()) or resolved.is_relative_to(bench.SRC.resolve()):
        raise ValueError("Private replay output must remain in PRO storage outside git")
    os.umask(0o077)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    inputs = pin_inputs(args.out)
    source = Path(__file__).read_bytes()
    (args.out / "replay-qualification.py").write_bytes(source)
    common, protocol_sha, ordinary_corpus_sha = bench.load_protocol(args.out)
    effective = {
        "temperature": 0, "seed": 42, "max_tokens": args.limit,
        "id_slot": 0, "cache_prompt": False, "cognitive_maintenance": False,
        "stream": True, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False, "andrew_append_tools": True},
    }
    bench.write(args.out / "replay-manifest.json", {
        "purpose": "private actual-input functional qualification",
        "excluded_from_cross_experiment_ranking": True,
        "input_sha256": INPUT_SHA, "provenance_sha256": MANIFEST_SHA,
        "runner_sha256": sha_bytes(source), "shared_sse_protocol_sha256": protocol_sha,
        "ordinary_common_corpus_sha256": ordinary_corpus_sha,
        "historical_http_envelope_available": False,
        "method": "Exact historical ordered message arrays, including foundation; explicit greedy replay. No tools/schema reconstruction, input truncation or synthetic padding.",
        "effective_envelope": effective, "blocks": args.blocks,
        "candidate_slice_ms": args.slice_ms, "candidate_bf16_head": args.bf16_head,
        "comparison_order": ["AB", "BA"][:args.blocks],
    })
    records = []
    args.reps = 1
    for block in range(args.blocks):
        order = ("baseline", "candidate") if block % 2 == 0 else ("candidate", "baseline")
        for label in order:
            bench.require_guard()
            if bench.digest(args.out / "private-replay-inputs.json") != INPUT_SHA:
                raise RuntimeError("Frozen session replay input changed")
            protocol = ReplayProtocol(common, inputs, args.limit, label, block, records)
            bench.run_one(args, protocol, label, block, "private-replay", args.slice_ms)
            bench.write(args.out / "public-summary.json", {
                "execution_complete": False,
                "purpose": "private functional qualification, excluded from ranking",
                "input_sha256": INPUT_SHA, "provenance_sha256": MANIFEST_SHA,
                "observations": records, "comparisons": comparisons(records),
            })
    summary = {
        "execution_complete": True,
        "semantic_acceptance": "requires private review; output hashes/JSON validity alone do not certify content",
        "purpose": "private functional qualification, excluded from cross-experiment ranking",
        "input_sha256": INPUT_SHA, "provenance_sha256": MANIFEST_SHA,
        "observations": records, "comparisons": comparisons(records),
    }
    bench.write(args.out / "public-summary.json", summary)
    bench.write(args.out / "complete.json", {"ok": True, "kind": "private actual-input replay", "semantic_review_required": True})
    # Deliberately omit content, prompt text and timing-based rankings.
    print(json.dumps(summary, sort_keys=True))

if __name__ == "__main__":
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt("Private replay interrupted; server cleanup follows")
    signal.signal(signal.SIGTERM, interrupted)
    try:
        main()
    except BaseException as exc:
        if isinstance(exc, SystemExit):
            raise
        # Child/server logs and measurements remain private. Journald receives
        # only the exception type, never an echoed private API error or prompt.
        print(json.dumps({"execution_complete": False, "error_type": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(1)
