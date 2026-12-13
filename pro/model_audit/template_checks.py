#!/usr/bin/env python3
"""Synthetic native template/tokenizer checks; no generation or tool execution."""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import sys

PRO = Path(__file__).resolve().parents[1]
if str(PRO) not in sys.path:
    sys.path.insert(0, str(PRO))
import benchmark as bench

FIXTURE = Path(__file__).with_name("template-fixture.json")
TEMPLATE_SHA = "d7e7061f8bf3c5bbf234a04488fb99b95980fc7165ef2bc9c906110132148c0b"

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def fixture_case(append_tools):
    fixture = json.loads(FIXTURE.read_text())
    fixture["andrew_append_tools"] = bool(append_tools)
    fixture["enable_thinking"] = False
    fixture["add_generation_prompt"] = True
    return fixture

def rendering_checks(prompt, append_tools):
    first_system = "<|im_start|>system\nThis is a synthetic template fixture. Use only facts given in this conversation."
    later_text = "This later system row must remain present in the rendered prompt."
    later_system = "<|im_start|>system\n" + later_text + "<|im_end|>"
    thought = "<think>\nRetain the supplied phrase for this fixture.\n</think>\n\nStored."
    final_query = "<|im_start|>user\nReturn the remembered phrase and the sum.<|im_end|>"
    first_text = "This is a synthetic template fixture. Use only facts given in this conversation."
    generation = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    required = {
        "first_system_content_once": prompt.count(first_text) == 1,
        "later_system_row_once": prompt.count(later_system) == 1,
        "historical_reasoning_retained": prompt.count(thought) == 1,
        "function_call_once": prompt.count("<function=fixture_add>") == 1,
        "argument_a": "<parameter=a>\n17\n</parameter>" in prompt,
        "argument_b": "<parameter=b>\n25\n</parameter>" in prompt,
        "tool_result": '<tool_response>\n{"sum":42}\n</tool_response>' in prompt,
        "final_user_query": prompt.count(final_query) == 1,
        "closed_generation_thinking_prefix": prompt.endswith(generation),
        "tools_header_count": prompt.count("<tools>") == (0 if append_tools else 1),
        "tool_definition_presence": ("Synthetic addition fixture; never execute a real action." in prompt) == (not append_tools),
    }
    markers = (first_text, thought, later_system, final_query)
    positions = [prompt.find(value) for value in markers]
    required["message_order"] = all(pos >= 0 for pos in positions) and positions == sorted(positions)
    if append_tools:
        required["original_first_system_boundary"] = first_system in prompt
    return required

def ensure_rendering(prompt, append_tools):
    checks = rendering_checks(prompt, append_tools)
    failures = [name for name, okay in checks.items() if not okay]
    if failures:
        raise AssertionError("Synthetic template rendering checks failed: " + ", ".join(failures))
    return checks

def native_payload(append_tools, string_arguments=False):
    fixture = fixture_case(append_tools)
    payload = {
        "messages": copy.deepcopy(fixture["messages"]),
        "tools": copy.deepcopy(fixture["tools"]),
        "chat_template_kwargs": {
            "enable_thinking": False,
            "andrew_append_tools": bool(append_tools),
        },
    }
    if string_arguments:
        for message in payload["messages"]:
            for call in message.get("tool_calls", []):
                arguments = call["function"]["arguments"]
                call["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    return payload

def check_native(port, run_dir, cpu_reference=None):
    """Run on an already-loaded private server, preferably after timed work."""
    bench.require_guard()
    if not 1024 < int(port) < 65536 or int(port) in (8094, 8095):
        raise ValueError("A private benchmark port is required")
    run_dir = Path(run_dir).resolve()
    if not run_dir.is_relative_to(bench.BASE.resolve()) or run_dir.is_relative_to(bench.SRC.resolve()):
        raise ValueError("Native template output must remain outside git in the PRO workspace")
    if bench.digest(bench.TEMPLATE) != TEMPLATE_SHA:
        raise RuntimeError("Production template fingerprint changed")
    out = run_dir / "template-check"
    out.mkdir(mode=0o700)
    (out / "fixture.json").write_bytes(FIXTURE.read_bytes())
    (out / "native-template-checker.py").write_bytes(Path(__file__).read_bytes())
    records = []
    for append_tools in (True, False):
        name = "append-" + ("true" if append_tools else "false")
        rendered = {}
        ids_by_form = {}
        checks_by_form = {}
        for form in ("object", "string"):
            payload = native_payload(append_tools, form == "string")
            result = bench.get(port, "apply-template", payload, timeout=20)
            prompt = result["prompt"]
            if not isinstance(prompt, str):
                raise AssertionError("Native template returned a non-string prompt")
            checks = rendering_checks(prompt, append_tools)
            rendered[form] = prompt
            checks_by_form[form] = checks
            tokenized = bench.get(port, "tokenize",
                {"content": prompt, "add_special": False, "parse_special": True}, timeout=20)
            ids = tokenized["tokens"]
            if not isinstance(ids, list) or not ids or any(type(value) is not int for value in ids):
                raise AssertionError("Native tokenizer returned invalid token IDs")
            ids_by_form[form] = ids
            (out / (name + "-" + form + ".txt")).write_text(prompt)
            bench.write(out / (name + "-" + form + "-ids.json"), ids)
        reference = None
        if cpu_reference is not None:
            ref = Path(cpu_reference) / "baseline" / name
            reference = {
                "rendered_bytes_equal": (ref / "rendered.txt").read_bytes() == rendered["object"].encode(),
                "token_ids_equal": json.loads((ref / "token-ids.txt").read_text()) == ids_by_form["object"],
            }
        record = {
            "case": name,
            "rendering_checks": checks_by_form,
            "object_string_prompt_equal": rendered["object"] == rendered["string"],
            "object_string_token_ids_equal": ids_by_form["object"] == ids_by_form["string"],
            "prompt_sha256": sha_bytes(rendered["object"].encode()),
            "prompt_bytes": len(rendered["object"].encode()),
            "token_ids_sha256": sha_bytes(canonical(ids_by_form["object"])),
            "token_count": len(ids_by_form["object"]),
            "cpu_reference": reference,
        }
        record["ok"] = (all(all(values.values()) for values in checks_by_form.values())
                        and record["object_string_prompt_equal"]
                        and record["object_string_token_ids_equal"]
                        and (reference is None or all(reference.values())))
        records.append(record)
        bench.write(out / "result.json", {"complete": False, "records": records,
                    "template_sha256": TEMPLATE_SHA, "fixture_sha256": bench.digest(FIXTURE)})
        if not record["ok"]:
            raise AssertionError("Native synthetic template/tokenizer qualification failed: " + name)
    result = {"complete": True, "ok": True, "records": records,
              "template_sha256": TEMPLATE_SHA, "fixture_sha256": bench.digest(FIXTURE),
              "checker_sha256": bench.digest(Path(__file__)),
              "scope": "Formatting and tokenization only; no inference, image processing, tool execution or Runtime writes.",
              "timing_note": "Invoke after measured requests to preserve the shared cold/warm workload definition."}
    bench.write(out / "result.json", result)
    return result
