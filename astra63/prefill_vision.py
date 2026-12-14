"""Vision correctness/VRAM probe for isolated P100 benchmark servers.

The image request replaces benchmark slot 0. Timing fields are diagnostic;
this helper makes no prompt-throughput claim. The supervised parent owns the
server, GPU lease, resource sampling and production restoration.
"""
import base64
import hashlib
import json
import re
import struct
import sys
import time
import urllib.error
import zlib
from pathlib import Path

import common
from prefill_workload import Workload

PROTOCOL = "astra-prefill-vision-v1"
WIDTH = HEIGHT = 1024
NOTE = ("The image probe replaces isolated benchmark slot 0. Slot 1 remains "
        "resident. Elapsed time and server timings are recorded for diagnosis; "
        "this is a vision correctness/VRAM check, not a throughput measurement.")


def solid_red_png():
    """Deterministic RGB8 PNG: fixed pixels, filter zero, fixed compression."""
    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data +
                struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))

    pixels = (b"\x00" + b"\xff\x00\x00" * WIDTH) * HEIGHT
    ihdr = struct.pack(">IIBBBBB", WIDTH, HEIGHT, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) +
            chunk(b"IDAT", zlib.compress(pixels, 9)) + chunk(b"IEND", b""))


def slot_one(slots):
    assert isinstance(slots, list) and len(slots) == 2, slots
    sister = slots[1]
    assert isinstance(sister.get("n_prompt_tokens"), int), sister
    return sister


def probe(port, props, png, rep, resident_base=None):
    before = common.post(port, "slots")
    sister_before = slot_one(before)
    assert not sister_before["is_processing"], sister_before
    if resident_base is not None:
        assert sister_before["n_prompt_tokens"] >= resident_base, sister_before

    payload = dict(
        messages=[dict(role="user", content=[
            dict(type="text", text="What color is this image? Reply with exactly one color word."),
            dict(type="image_url", image_url=dict(
                url="data:image/png;base64," + base64.b64encode(png).decode("ascii"))),
        ])],
        id_slot=0, cache_prompt=False, max_tokens=32, temperature=0,
        seed=42, stream=False, cognitive_maintenance=False,
        chat_template_kwargs={"enable_thinking": False},
    )
    common.emit(case="vision-probe-begin", protocol=PROTOCOL, rep=rep,
                slot=0, replaces_isolated_slot0=True, throughput_claim=False,
                slot1_n_prompt_tokens_before=sister_before["n_prompt_tokens"],
                image_sha256=hashlib.sha256(png).hexdigest(), note=NOTE)

    response = None
    request_error = None
    started = time.monotonic_ns()
    try:
        with common.req(port, "v1/chat/completions", payload, timeout=240) as stream:
            response = json.load(stream)
    except urllib.error.HTTPError as error:
        request_error = dict(type=type(error).__name__, status=error.code,
                             body=error.read().decode("utf-8", errors="replace"))
    except Exception as error:
        request_error = dict(type=type(error).__name__, message=str(error))
    ended = time.monotonic_ns()

    after = None
    sister_after = None
    slot_error = None
    try:
        after = common.post(port, "slots")
        sister_after = slot_one(after)
    except Exception as error:
        slot_error = dict(type=type(error).__name__, message=str(error))

    content = None
    finish_reason = None
    if isinstance(response, dict) and len(response.get("choices", [])) == 1:
        choice = response["choices"][0]
        content = choice.get("message", {}).get("content")
        finish_reason = choice.get("finish_reason")
    color_correct = (isinstance(content, str) and
                     re.fullmatch(r"red[.!]?", content.strip(), re.IGNORECASE) is not None)
    sister_unchanged = (sister_after is not None and
                        not sister_after["is_processing"] and
                        sister_after["n_prompt_tokens"] == sister_before["n_prompt_tokens"])
    usage = response.get("usage") if isinstance(response, dict) else None
    timings = response.get("timings") if isinstance(response, dict) else None
    passed = (request_error is None and slot_error is None and color_correct and
              finish_reason == "stop" and sister_unchanged and
              isinstance(usage, dict) and bool(usage) and
              isinstance(timings, dict) and bool(timings))
    common.emit(
        case="vision-probe", protocol=PROTOCOL, rep=rep, slot=0,
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        image_sha256=hashlib.sha256(png).hexdigest(), image_bytes=len(png),
        image_width=WIDTH, image_height=HEIGHT, image_rgb=[255, 0, 0],
        image_format="PNG RGB8", zlib_version=zlib.ZLIB_RUNTIME_VERSION,
        request_sha256=common.sha(payload), response=response,
        request_error=request_error, slot_error=slot_error,
        content=content, finish_reason=finish_reason, usage=usage, timings=timings,
        elapsed_ms=(ended - started) / 1e6, start_ns=started, end_ns=ended,
        slot1_n_prompt_tokens_before=sister_before["n_prompt_tokens"],
        slot1_n_prompt_tokens_after=None if sister_after is None else sister_after["n_prompt_tokens"],
        slot1_before=sister_before, slot1_after=sister_after,
        sister_idle_token_count_unchanged=sister_unchanged,
        color_correct=color_correct, passed=passed,
        resident_base=resident_base, replaces_isolated_slot0=True,
        throughput_claim=False, note=NOTE,
    )
    assert passed, ("vision probe failed", content, finish_reason,
                    sister_unchanged, request_error, slot_error)


def run(port, mode, reps):
    assert 1024 < port < 65536 and port != 8094
    assert 1 <= reps <= 10
    match = re.fullmatch(r"dualvision-([0-9]+)", mode)
    resident_base = None
    if match:
        resident_base = int(match.group(1))
        # The frozen dual workload appends 512+128 and generates two 32-token replies.
        assert resident_base > 0 and resident_base + 704 < 65536
        workload = Workload(port)
        workload.dual(resident_base, reps)
        props = workload.props
        probe_reps = 1
    elif mode == "vision":
        # A never-used slot omits n_prompt_tokens in /slots. Establish a real
        # small sister state so the same strict resident-state check applies.
        workload = Workload(port)
        resident_base = 128
        workload.seed("vision-sister-seed", workload.prefix(resident_base, sister=True),
                      1, maintenance=True)
        props = workload.props
        probe_reps = reps
    else:
        raise ValueError(mode)

    config = props["inference_state_configuration"]
    assert config["context_per_slot"] == 65536 and config["parallel"] == 2, config
    png = solid_red_png()
    common.emit(
        case="vision-metadata", protocol=PROTOCOL, mode=mode, reps=reps,
        image_probes=probe_reps, resident_base=resident_base,
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        parent_workload_sha256=hashlib.sha256(
            (Path(__file__).parent / "prefill_workload.py").read_bytes()).hexdigest(),
        image_sha256=hashlib.sha256(png).hexdigest(), image_bytes=len(png),
        image_width=WIDTH, image_height=HEIGHT, config=config,
        binary=props["build_info"], revision=props["inference_backend_revision"],
        template_sha256=common.sha(props["chat_template"]),
        scoring="Case-insensitive red with optional single period or exclamation mark; outer whitespace is ignored.",
        sister_check="Slot 1 stays idle and its n_prompt_tokens is unchanged; full slot records are retained.",
        replaces_isolated_slot0=True, throughput_claim=False, note=NOTE,
    )
    for rep in range(probe_reps):
        probe(port, props, png, rep, resident_base)
    common.emit(case="vision-complete", protocol=PROTOCOL, mode=mode,
                image_probes=probe_reps, passed=True, throughput_claim=False)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: prefill_vision.py PORT {vision|dualvision-N} REPS")
    run(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
