"""One deep resident pause/resume and vision qualification on a private server.

The frozen dual workload runs first. Additional control/image records are
qualification-only and must not be included in standard throughput summaries.
The supervised parent owns hardware, service control and production recovery.
"""
import concurrent.futures as cf
import hashlib
import re
import sys
import threading
import time
from pathlib import Path

import common
import prefill_vision
from prefill_workload import Workload, emit

PROTOCOL = "astra-deep-pause-vision-v1"
BACKGROUND_DELTA = 4096
FOREGROUND_DELTA = 128
GENERATION = 32


class CapturedWorkload(Workload):
    """Retain exact completed token histories without changing dual()."""
    def __init__(self, port):
        self.completed_tokens = {}
        super().__init__(port)

    def evaluate(self, case, prompt, *args, **kwargs):
        row = super().evaluate(case, prompt, *args, **kwargs)
        self.completed_tokens[row["slot"]] = list(prompt) + row["ids"]
        return row


def state_digest(workload, tag):
    """Save/hash only idle slot 1, exclusively under this experiment's runs."""
    root = Path(__file__).resolve().parents[2]
    state_dir = Path(workload.cfg["slot_save_path"]).resolve()
    assert (root / "runs") in state_dir.parents and state_dir.name == "states", state_dir
    slot = workload.slots()[1]
    assert not slot["is_processing"], slot
    started = time.monotonic_ns()
    receipt = workload.snapshot(1, tag)
    saved = time.monotonic_ns()
    filename = receipt["filename"]
    assert Path(filename).name == filename
    path = (state_dir / filename).resolve()
    assert path.parent == state_dir and path.is_file(), path
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    ended = time.monotonic_ns()
    result = dict(receipt=receipt, sha256=digest.hexdigest(), bytes=path.stat().st_size,
                  n_saved=receipt["n_saved"], filename=filename)
    emit(case="deep-control-state-hash", protocol=PROTOCOL, tag=tag, slot=1,
         qualification_only=True, throughput_claim=False, **result,
         save_wall_ms=(saved - started) / 1e6, file_hash_ms=(ended - saved) / 1e6)
    return result


def control(workload, action):
    started = time.monotonic_ns()
    receipt = common.post(workload.port, "v1/chat/completions/control",
                          dict(action=action, id_slot=1))
    elapsed_ms = (time.monotonic_ns() - started) / 1e6
    emit(case="deep-control-command", protocol=PROTOCOL, action=action, slot=1,
         receipt=receipt, elapsed_ms=elapsed_ms,
         qualification_only=True, throughput_claim=False)
    assert receipt.get("success"), receipt
    return receipt, elapsed_ms


def paused_signature(slot):
    assert slot["is_processing"] and slot["external_paused"] and slot["inference_paused"], slot
    result = {key: slot[key] for key in (
        "id_task", "n_prompt_tokens", "n_prompt_tokens_processed", "n_prompt_tokens_cache")}
    result["n_decoded"] = slot["next_token"][0]["n_decoded"]
    return result


def report_failure(phase, error):
    emit(case="deep-control-failure", protocol=PROTOCOL, phase=phase,
         error_type=type(error).__name__, error=str(error),
         qualification_only=True, throughput_claim=False, passed=False)


def pause_resume(workload, base):
    before = workload.slots()
    assert all(not slot["is_processing"] and slot["n_prompt_tokens"] >= base for slot in before), before
    histories = {slot: list(workload.completed_tokens[slot]) for slot in (0, 1)}
    cached = {slot: before[slot]["n_prompt_tokens"] for slot in (0, 1)}
    pending = {slot: len(histories[slot]) - cached[slot] for slot in (0, 1)}
    assert all(0 <= count <= 1 for count in pending.values()), pending
    background_prompt = histories[1] + workload.tail(BACKGROUND_DELTA, 6)
    foreground_prompt = histories[0] + workload.tail(FOREGROUND_DELTA, 7)
    assert len(background_prompt) == len(histories[1]) + BACKGROUND_DELTA
    assert len(foreground_prompt) == len(histories[0]) + FOREGROUND_DELTA
    assert max(len(background_prompt), len(foreground_prompt)) + GENERATION < 65536

    control_started = time.monotonic_ns()
    preappend = state_digest(workload, "deep-control-preappend")
    assert preappend["n_saved"] == cached[1]
    progress = {"event": threading.Event()}
    failure = None
    pause_attempted = False
    resumed = False
    paused = {}
    foreground = None
    background = None
    pause_ms = None
    resume_ms = None

    with cf.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(
            workload.evaluate, "deep-control-background-paused", background_prompt,
            slot=1, cached=cached[1], generation=GENERATION, maintenance=True,
            progress_signal=progress, resident_depth=cached[1],
            introduced_tokens=BACKGROUND_DELTA, pending_output_tokens=pending[1],
            qualification_only=True, throughput_claim=False)
        try:
            assert progress["event"].wait(45), "No partial background prefill progress"
            observed = dict(progress["observation"])
            assert observed["cache"] < observed["processed"] < observed["total"], observed
            assert not future.done(), "Background completed before pause qualification"
            emit(case="deep-control-observed-prefill", protocol=PROTOCOL,
                 observation=observed, cached_depth=cached[1],
                 introduced_tokens=BACKGROUND_DELTA, pending_output_tokens=pending[1],
                 qualification_only=True, throughput_claim=False)

            pause_attempted = True
            _, pause_ms = control(workload, "pause_slot")
            paused["before_hold"] = workload.slots()[1]
            first = paused_signature(paused["before_hold"])
            assert first["n_prompt_tokens"] < len(background_prompt) and first["n_decoded"] == 0, first
            time.sleep(0.2)
            paused["after_hold"] = workload.slots()[1]
            second = paused_signature(paused["after_hold"])
            assert first == second, (first, second)
            assert not future.done(), "Paused response ended instead of remaining live"

            foreground = workload.evaluate(
                "deep-control-foreground-while-paused", foreground_prompt,
                slot=0, cached=cached[0], generation=GENERATION,
                resident_depth=cached[0], introduced_tokens=FOREGROUND_DELTA,
                pending_output_tokens=pending[0],
                qualification_only=True, throughput_claim=False)
            paused["after_foreground"] = workload.slots()[1]
            third = paused_signature(paused["after_foreground"])
            assert first == third, (first, third)
            assert not future.done(), "Paused response ended during primary inference"
            emit(case="deep-control-stationary-sister", protocol=PROTOCOL,
                 before_hold=paused["before_hold"], after_hold=paused["after_hold"],
                 after_foreground=paused["after_foreground"],
                 stationary=True, same_live_task=True,
                 foreground_finished_during_pause=True,
                 paused_full_state_hash_performed=False,
                 paused_hash_note="The server defers saves of active slots; hashing while paused would block. Idle completion snapshots are compared instead.",
                 qualification_only=True, throughput_claim=False)
        except Exception as error:
            failure = error
            report_failure("pause-or-foreground", error)
        finally:
            if pause_attempted:
                try:
                    _, resume_ms = control(workload, "resume_slot")
                    resumed = True
                except Exception as error:
                    report_failure("resume", error)
                    if failure is None:
                        failure = error

        try:
            background = future.result(timeout=180)
        except Exception as error:
            report_failure("same-background-response", error)
            if failure is None:
                failure = error

    if failure is not None:
        raise RuntimeError("Deep pause/resume qualification failed; raw records retained") from failure
    assert resumed and foreground is not None and background is not None
    assert background["fresh_tokens"] == BACKGROUND_DELTA + pending[1]
    after_paused = state_digest(workload, "deep-control-paused-finish")

    # Restoring happens outside either request's timed interval.
    restore_started = time.monotonic_ns()
    workload.restore(1, preappend["receipt"], "deep-control-uninterrupted-reference")
    restore_ms = (time.monotonic_ns() - restore_started) / 1e6
    restored = workload.slots()[1]
    assert restored["n_prompt_tokens"] == cached[1] and not restored["is_processing"], restored
    reference = workload.evaluate(
        "deep-control-background-uninterrupted", background_prompt,
        slot=1, cached=cached[1], generation=GENERATION, maintenance=True,
        resident_depth=cached[1], introduced_tokens=BACKGROUND_DELTA,
        pending_output_tokens=pending[1], restore_before_measurement=True,
        qualification_only=True, throughput_claim=False)
    after_reference = state_digest(workload, "deep-control-reference-finish")
    same_request = background["request_sha256"] == reference["request_sha256"]
    same_ids = background["ids"] == reference["ids"]
    same_text = background["content"] == reference["content"]
    same_state = (after_paused["bytes"] == after_reference["bytes"] and
                  after_paused["sha256"] == after_reference["sha256"])
    emit(case="deep-control-summary", protocol=PROTOCOL,
         base=base, initial_slots=before, paused_slots=paused,
         same_response_resumed=True, same_request=same_request,
         same_output_ids=same_ids, same_output_text=same_text,
         full_native_state_bitwise=same_state,
         paused_finish_sha256=after_paused["sha256"],
         reference_finish_sha256=after_reference["sha256"],
         pause_ack_ms=pause_ms, resume_ack_ms=resume_ms,
         foreground_total_ms=foreground["total_ms"],
         background_paused_total_ms=background["total_ms"],
         background_uninterrupted_total_ms=reference["total_ms"],
         reference_restore_ms=restore_ms,
         control_phase_wall_ms=(time.monotonic_ns() - control_started) / 1e6,
         qualification_only=True, throughput_claim=False,
         passed=same_request and same_ids and same_text and same_state)
    assert same_request and same_ids and same_text and same_state, "Pause/reference mismatch"
    return after_reference


def run(port, mode, reps):
    assert 1024 < port < 65536 and port != 8094
    assert 1 <= reps <= 10
    match = re.fullmatch(r"dualpausevision-([0-9]+)", mode)
    assert match and int(match.group(1)) == 60000, mode
    base = 60000
    helper = Path(__file__)
    emit(case="deep-control-metadata", protocol=PROTOCOL, mode=mode, dual_reps=reps,
         helper_sha256=hashlib.sha256(helper.read_bytes()).hexdigest(),
         parent_workload_sha256=hashlib.sha256((helper.parent / "prefill_workload.py").read_bytes()).hexdigest(),
         vision_helper_sha256=hashlib.sha256((helper.parent / "prefill_vision.py").read_bytes()).hexdigest(),
         background_introduced_tokens=BACKGROUND_DELTA,
         foreground_introduced_tokens=FOREGROUND_DELTA, generation_tokens=GENERATION,
         control_repetitions=1, image_probes=1,
         qualification_only=True, throughput_claim=False,
         note="Frozen dual/adoption measurements run first. Subsequent control and image records are separate correctness checks. The image replaces only isolated benchmark slot 0.")

    workload = CapturedWorkload(port)
    dual_started = time.monotonic_ns()
    Workload.dual(workload, base, reps)
    emit(case="deep-control-dual-phase", protocol=PROTOCOL,
         wall_ms=(time.monotonic_ns() - dual_started) / 1e6,
         final_slots=workload.slots(), qualification_only=True, throughput_claim=False)
    before_image = pause_resume(workload, base)

    # Paired clock anchors permit phase-specific matching to nvidia-smi timestamps.
    emit(case="deep-control-image-start", protocol=PROTOCOL,
         unix_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
         sister_state_sha256=before_image["sha256"],
         qualification_only=True, throughput_claim=False)
    prefill_vision.probe(port, workload.props, prefill_vision.solid_red_png(), 0, base)
    emit(case="deep-control-image-end", protocol=PROTOCOL,
         unix_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
         qualification_only=True, throughput_claim=False)
    after_image = state_digest(workload, "deep-control-postvision")
    same_image_state = (before_image["bytes"] == after_image["bytes"] and
                        before_image["sha256"] == after_image["sha256"])
    emit(case="deep-control-vision-state", protocol=PROTOCOL,
         before_sha256=before_image["sha256"], after_sha256=after_image["sha256"],
         native_state_bytes=after_image["bytes"], n_saved=after_image["n_saved"],
         full_sister_state_bitwise=same_image_state,
         qualification_only=True, throughput_claim=False, passed=same_image_state)
    assert same_image_state, "Image inference changed the sister's full native state"
    emit(case="deep-control-complete", protocol=PROTOCOL, mode=mode,
         passed=True, qualification_only=True, throughput_claim=False)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: prefill_pause_vision.py PORT dualpausevision-60000 REPS")
    try:
        run(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
    except Exception as error:
        report_failure("helper", error)
        raise
