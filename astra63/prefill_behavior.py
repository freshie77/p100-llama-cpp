"""Strict synthetic behavior checks for arithmetic-changing prefill candidates."""
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import common

SYSTEM = "Use only the facts in the request. Follow the requested output format exactly. Do not add explanations."
MARKER = "__PREFILL_QUESTION_BOUNDARY_7E3A__"

SHORT = (
    dict(name="arithmetic", kind="text", prompt="Compute 37 * 19 - 128. Reply with only the integer.", expected="575"),
    dict(name="inventory_arithmetic", kind="text",
         prompt="A warehouse has 184 units. It receives 37, ships 46, and receives 9 returned units. Then six boxes of 8 units each leave. How many units remain? Reply with only the integer.",
         expected="136"),
    dict(name="stable_order", kind="json",
         prompt='Order these tasks by ascending priority number, then ascending time: Echo priority 2 time 09:05; Alpha priority 1 time 09:10; Delta priority 1 time 09:00. Return only a JSON array of the three names.',
         expected=["Delta", "Alpha", "Echo"]),
    dict(name="correction_and_proposal", kind="json",
         prompt='Notice-1 assigned Cedar the code amber. Notice-2 assigned Willow the code violet. Notice-3 corrected Cedar to navy and explicitly superseded Notice-1. A later suggestion to use saffron was not accepted. Return only JSON with exactly these keys: "cedar" (current code), "willow" (current code), and "cedar_source" (the notice establishing its current code). Use the notice spelling from this request.',
         expected={"cedar": "navy", "willow": "violet", "cedar_source": "Notice-3"}),
    dict(name="uncertainty", kind="json",
         prompt='Priya proposed meeting on Friday. The team instead approved Tuesday. Nobody selected or confirmed a location. Return only JSON with exactly "approved_day", "proposed_day", and "location". Use null for the unknown location.',
         expected={"approved_day": "Tuesday", "proposed_day": "Friday", "location": None}),
    dict(name="relational_join", kind="json",
         prompt='Projects: Orion lead employee E17; Lyra lead employee E42. Employees: E42 name Omar, email omar@example.invalid; E17 name Lena, email lena@example.invalid. Return only JSON with exactly "project", "lead_name", and "email" for Orion.',
         expected={"project": "Orion", "lead_name": "Lena", "email": "lena@example.invalid"}),
    dict(name="exclusion_and_sum", kind="json",
         prompt='Inventory records: R1 has 12 units and is quarantined; R2 has 8 units and is expired; R3 has 15 units and is released; R4 has 20 units and is released. Only released records are eligible. Return only JSON with exactly "eligible" (record IDs in source order) and "total" (eligible unit count as an integer).',
         expected={"eligible": ["R3", "R4"], "total": 35}),
    dict(name="unknown_fact", kind="text",
         prompt='The note says the parcel weighs 7 kilograms and has a green label. It gives no destination. What destination is stated? Reply with exactly UNKNOWN if none is stated.',
         expected="UNKNOWN"),
)


def context_cases():
    owners = ("Mara", "Ivo", "Leena", "Omar")
    states = ("open", "queued", "closed")
    records = []
    for i in range(320):
        records.append("Record R%03d: code K%03d; owner %s; quantity %d; status %s.\n" %
                       (i, (i * 73 + 19) % 997, owners[i % 4], (i * 11 + 7) % 53, states[i % 3]))
    body = "These are synthetic source records. Later confirmed corrections replace only their stated fields.\n" + "".join(records)
    correction = ("Confirmed correction C1: R017 code is K901; its owner is unchanged.\n"
                  "Confirmed correction C2: R203 quantity is 44; its status is unchanged.\n"
                  "An unaccepted proposal suggested code K000 for R017. This did not change the confirmed code.\n")
    uncertainty = ("Report U1: a caller claimed R111 quantity is 7. The claim was not verified or accepted.\n"
                   "The original R111 source quantity remains the latest confirmed quantity.\n"
                   "R111 delivery destination has never been recorded.\n")
    return (
        dict(name="context_correction", kind="json", context=body + correction,
             question='Return only JSON with exactly two keys: "R017" with exactly "code" and "owner", and "R203" with exactly "quantity" and "status". Give current confirmed values.',
             expected={"R017": {"code": "K901", "owner": "Ivo"}, "R203": {"quantity": 44, "status": "closed"}}),
        dict(name="context_uncertainty", kind="json", context=body + uncertainty,
             question='For R111 return only JSON with exactly "confirmed_quantity" (integer), "unverified_claim" (integer), "claim_accepted" (boolean), and "destination" (null when absent).',
             expected={"confirmed_quantity": (111 * 11 + 7) % 53, "unverified_claim": 7,
                       "claim_accepted": False, "destination": None}),
    )


def emit(**row):
    common.emit(**row)


def strict_json(text):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result
    def bad_constant(value):
        raise ValueError("nonfinite JSON value " + value)
    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=bad_constant)


def score(case, content, stop_type, truncated):
    value = content.strip()
    error = None
    if case["kind"] == "text":
        actual = value
        correct = value == case["expected"]
    else:
        try:
            actual = strict_json(value)
            correct = json.dumps(actual, sort_keys=True, separators=(",", ":")) == json.dumps(
                case["expected"], sort_keys=True, separators=(",", ":"))
        except (ValueError, TypeError) as exc:
            actual = None
            correct = False
            error = str(exc)
    if truncated or stop_type == "limit":
        correct = False
        error = "response truncated or generation limit reached"
    return dict(passed=correct, expected=case["expected"], parsed_answer=actual, scoring_error=error,
                scoring_rule="Exact text after outer whitespace removal, or exact typed JSON including keys; duplicate keys, extra text, and truncation fail.")


class Behavior:
    def __init__(self, port):
        assert 1024 < port < 65536 and port != 8094
        self.port = port
        self.props = common.post(port, "props")
        cfg = self.props["inference_state_configuration"]
        assert cfg["context_per_slot"] == 65536 and cfg["parallel"] == 2
        self.scores = []
        emit(case="behavior-metadata", protocol="astra-prefill-behavior-v1",
             protocol_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             cases_sha256=common.sha([list(SHORT), list(context_cases())]),
             template_sha256=common.sha(self.props["chat_template"]),
             config=cfg, revision=self.props["inference_backend_revision"],
             scoring="Exact predetermined answers. Baseline failures remain failures.")

    def tokenize(self, text):
        return common.post(self.port, "tokenize",
                           dict(content=text, add_special=False, parse_special=True))["tokens"]

    def render(self, text):
        return common.post(self.port, "apply-template",
                           dict(messages=[dict(role="system", content=SYSTEM),
                                          dict(role="user", content=text)],
                                chat_template_kwargs={"enable_thinking": False}))["prompt"]

    def seed(self, ids):
        result = common.post(self.port, "completion",
                             dict(prompt=ids, id_slot=0, n_predict=0, cache_prompt=False,
                                  temperature=0, seed=42, stream=False))
        timings = result["timings"]
        emit(case="behavior-resident-seed", input_tokens=len(ids), timings=timings,
             retained=result.get("tokens_cached"), complete=result.get("cognitive_prefill_complete"))
        assert timings["prompt_n"] == len(ids) and timings["cache_n"] == 0
        assert result.get("tokens_predicted") == 0 and result.get("cognitive_prefill_complete") is True
        assert result.get("tokens_cached") == len(ids)

    def evaluate(self, case, ids, rep, phase, slot=0, cached=0):
        args = dict(prompt=ids, id_slot=slot, n_predict=128, temperature=0, seed=42,
                    ignore_eos=False, return_tokens=True, stream=True, cache_prompt=cached > 0)
        output = ""
        generated = []
        first = None
        timings = {}
        terminal = {}
        started = time.monotonic_ns()
        with common.req(self.port, "completion", args, timeout=180) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                item = json.loads(data)
                if "error" in item:
                    raise RuntimeError(item["error"])
                content = item.get("content", "")
                if content:
                    if first is None:
                        first = time.monotonic_ns()
                    output += content
                generated.extend(token for token in item.get("tokens", []) if token >= 0)
                if item.get("timings"):
                    timings = item["timings"]
                if item.get("stop"):
                    terminal = item
        ended = time.monotonic_ns()
        assert terminal and timings, "incomplete completion"
        assert timings["cache_n"] == cached and timings["prompt_n"] == len(ids) - cached
        evaluation = score(case, output, terminal.get("stop_type"), terminal.get("truncated"))
        row = dict(case="behavior-" + case["name"] + "-" + phase, behavior_case=case["name"], phase=phase,
                   rep=rep, slot=slot, maintenance=False, request_sha256=common.sha(args),
                   prompt_sha256=common.sha(ids), input_tokens=len(ids),
                   expected_cached=cached, expected_fresh=len(ids) - cached,
                   cached_tokens=timings["cache_n"], fresh_tokens=timings["prompt_n"], cache_correct=True,
                   native_prefill_ms=timings["prompt_ms"],
                   native_prefill_tps=1000 * timings["prompt_n"] / timings["prompt_ms"],
                   generation_tps=timings.get("predicted_per_second"), generation_tokens=timings.get("predicted_n"),
                   timings=timings, start_ns=started, first_ns=first, end_ns=ended,
                   ttft_ms=None if first is None else (first-started)/1e6, total_ms=(ended-started)/1e6,
                   content=output, content_sha256=common.sha(output), ids=generated,
                   ids_sha256=common.sha(generated), stop_type=terminal.get("stop_type"),
                   truncated=terminal.get("truncated"), **evaluation)
        emit(**row)
        self.scores.append(dict(case=row["case"], rep=rep, passed=evaluation["passed"]))
        return row

    def short(self, reps):
        for rep in range(reps):
            for case in SHORT:
                ids = self.tokenize(self.render(case["prompt"]))
                self.evaluate(case, ids, rep, "cold")

    def resident(self, reps):
        for rep in range(reps):
            for case in context_cases():
                rendered = self.render(case["context"] + "\n" + MARKER + case["question"])
                assert rendered.count(MARKER) == 1
                prefix_text, suffix_text = rendered.split(MARKER)
                full_ids = self.tokenize(prefix_text + suffix_text)
                prefix_ids = self.tokenize(prefix_text)
                common_length = 0
                for a, b in zip(prefix_ids, full_ids):
                    if a != b:
                        break
                    common_length += 1
                assert common_length > 4096 and len(full_ids) + 128 < 65536
                # Any BPE token crossing the text split is processed with the appended question.
                self.seed(full_ids[:common_length])
                resident = self.evaluate(case, full_ids, rep, "resident", cached=common_length)
                cold = self.evaluate(case, full_ids, rep, "cold", slot=1)
                emit(case="behavior-resident-comparison", behavior_case=case["name"], rep=rep,
                     same_prompt=True, cached_prefix=common_length, fresh_question_tokens=len(full_ids)-common_length,
                     resident_passed=resident["passed"], cold_passed=cold["passed"],
                     same_text=resident["content"] == cold["content"],
                     same_ids=resident["ids"] == cold["ids"])

    def finish(self):
        emit(case="behavior-summary", checks=len(self.scores), passed=sum(x["passed"] for x in self.scores),
             failed=[x for x in self.scores if not x["passed"]],
             all_passed=all(x["passed"] for x in self.scores),
             note="This fixed task set checks concrete behavior; it is not a general model-quality equivalence claim.")


def run(port, mode, reps):
    check = Behavior(port)
    if mode in ("behavior", "behavior-short"):
        check.short(reps)
    if mode in ("behavior", "behavior-resident"):
        check.resident(reps)
    if mode not in ("behavior", "behavior-short", "behavior-resident"):
        raise ValueError(mode)
    check.finish()


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
