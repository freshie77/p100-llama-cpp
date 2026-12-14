"""Compare maintenance-only native token-tail append with full-prefix transport."""
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

import common
from prefill_workload import Workload, DELTAS, emit


class AppendTransport(Workload):
    def measure(self, prefix, tail, method, rep, slot=1):
        assert method in ("full_prefix", "native_tail")
        base = len(prefix)
        logical_prompt = prefix + tail
        transmitted = logical_prompt if method == "full_prefix" else tail
        args = dict(prompt=transmitted, id_slot=slot, n_predict=32, temperature=0, seed=42,
                    ignore_eos=True, return_tokens=True, cache_prompt=True,
                    cognitive_maintenance=True, stream=True, return_progress=True)
        if method == "native_tail":
            args.update(cognitive_append=True, cognitive_expected_cached_tokens=base)
        content = ""
        ids = []
        timings = {}
        terminal = {}
        first_text = None
        first_output = None
        first_progress = None
        end_progress = None
        progress = []
        started = time.monotonic_ns()
        payload = json.dumps(args).encode()
        encoded = time.monotonic_ns()
        request = urllib.request.Request("http://127.0.0.1:%d/completion" % self.port,
                                         data=payload, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=240) as response:
            headers = time.monotonic_ns()
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                item = json.loads(data)
                now = time.monotonic_ns()
                if "error" in item:
                    raise RuntimeError(item["error"])
                if item.get("timings"):
                    timings = item["timings"]
                if "prompt_progress" in item:
                    current = item["prompt_progress"]
                    assert current["cache"] == base and current["total"] == len(logical_prompt), current
                    if first_progress is None:
                        first_progress = now
                    if current["processed"] >= current["total"]:
                        end_progress = now
                    progress.append(dict(received_ns=now, **current))
                delta = item.get("content", "")
                if delta:
                    if first_text is None:
                        first_text = now
                    content += delta
                output_ids = [value for value in item.get("tokens", []) if value >= 0] if "prompt_progress" not in item else []
                if output_ids:
                    if first_output is None:
                        first_output = now
                    ids.extend(output_ids)
                if item.get("stop"):
                    terminal = item
        ended = time.monotonic_ns()
        assert terminal and timings and first_text and first_output
        fresh = timings["prompt_n"]
        cached = timings["cache_n"]
        role = "tail" if method == "native_tail" else "full"
        row = dict(case="maintenance-%s-%d-%d" % (role, base, len(tail)),
                   protocol="astra-maintenance-tail-transport-v1", rep=rep, slot=slot,
                   method=method, maintenance=True, foreground=False,
                   input_tokens=len(logical_prompt), expected_cached=base, expected_fresh=len(tail),
                   fresh_tokens=fresh, cached_tokens=cached, cache_correct=(fresh == len(tail) and cached == base),
                   request_bytes=len(payload), client_json_encode_ms=(encoded-started)/1e6,
                   transmitted_prompt_tokens=len(transmitted),
                   eliminated_transmitted_prompt_tokens=base if method == "native_tail" else 0,
                   eliminated_fresh_ingestion_tokens=0,
                   request_sha256=common.sha(args), logical_prompt_sha256=common.sha(logical_prompt),
                   prompt_sha256=common.sha(logical_prompt), transmitted_prompt_sha256=common.sha(transmitted),
                   native_prefill_ms=timings["prompt_ms"],
                   native_prefill_tps=1000 * fresh / timings["prompt_ms"],
                   ttft_ms=(first_text-started)/1e6, first_token_ms=(first_output-started)/1e6,
                   headers_ms=(headers-started)/1e6,
                   prefill_wall_ms=None if first_progress is None or end_progress is None
                   else (end_progress-first_progress)/1e6,
                   request_to_prefill_complete_ms=None if end_progress is None else (end_progress-started)/1e6,
                   total_ms=(ended-started)/1e6, generation_tps=timings.get("predicted_per_second"),
                   generation_tokens=timings.get("predicted_n"), generation_limit=32,
                   timings=timings, content=content, content_sha256=common.sha(content),
                   ids=ids, ids_sha256=common.sha(ids), start_ns=started, first_ns=first_text, end_ns=ended,
                   progress=progress, truncated=terminal.get("truncated"), stop_type=terminal.get("stop_type"),
                   tokens_cached_after=terminal.get("tokens_cached"))
        emit(**row)
        assert row["cache_correct"], row
        assert not row["truncated"] and len(ids) == 32, row
        assert terminal.get("tokens_evaluated") == len(logical_prompt), terminal
        return row

    def compare(self, base, reps):
        prefix = self.prefix(base)
        self.seed("maintenance-transport-seed", prefix, 1, maintenance=True)
        saved = self.snapshot(1, "maintenance-tail-%d" % base)
        assert saved["n_saved"] == base
        emit(case="append-transport-metadata", protocol="astra-maintenance-tail-transport-v1",
             helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             parent_workload_sha256=hashlib.sha256((Path(__file__).parent / "prefill_workload.py").read_bytes()).hexdigest(),
             base=base, increments=DELTAS, repetitions=reps, maintenance_only=True,
             note="Both requests reuse the same resident state and evaluate the same fresh tokens. This isolates prefix retransmission and append admission, not additional cache reuse.")
        for rep in range(reps):
            for count in DELTAS:
                tail = self.tail(count)
                order = ("full_prefix", "native_tail") if rep % 2 == 0 else ("native_tail", "full_prefix")
                pair = {}
                for method in order:
                    self.restore(1, saved, "maintenance-tail-%d" % base)
                    state = self.slots()[1]
                    assert state["n_prompt_tokens"] == base and not state["is_processing"], state
                    pair[method] = self.measure(prefix, tail, method, rep)
                full = pair["full_prefix"]
                native = pair["native_tail"]
                same_ids = full["ids"] == native["ids"]
                same_text = full["content"] == native["content"]
                emit(case="maintenance-transport-pair", rep=rep, resident_depth=base, new_tokens=count,
                     execution_order=order, maintenance_only=True,
                     same_logical_prompt=full["logical_prompt_sha256"] == native["logical_prompt_sha256"],
                     same_actual_fresh_count=full["fresh_tokens"] == native["fresh_tokens"] == count,
                     same_actual_cached_count=full["cached_tokens"] == native["cached_tokens"] == base,
                     same_output_ids=same_ids, same_output_text=same_text,
                     full_request_bytes=full["request_bytes"], tail_request_bytes=native["request_bytes"],
                     request_bytes_eliminated=full["request_bytes"]-native["request_bytes"],
                     extra_fresh_ingestion_eliminated=0,
                     native_prefill_ms_full=full["native_prefill_ms"], native_prefill_ms_tail=native["native_prefill_ms"],
                     ttft_ms_full=full["ttft_ms"], ttft_ms_tail=native["ttft_ms"],
                     prefill_wall_ms_full=full["prefill_wall_ms"], prefill_wall_ms_tail=native["prefill_wall_ms"],
                     request_to_prefill_complete_ms_full=full["request_to_prefill_complete_ms"],
                     request_to_prefill_complete_ms_tail=native["request_to_prefill_complete_ms"],
                     total_ms_full=full["total_ms"], total_ms_tail=native["total_ms"])
                assert same_ids and same_text, "Equivalent maintenance input paths produced different outputs"
        emit(case="maintenance-transport-complete", resident_depth=base, repetitions=reps,
             checks=len(DELTAS)*reps, maintenance_only=True)


def run(port, mode, reps):
    if not mode.startswith("maintenance-tail-"):
        raise ValueError(mode)
    base = int(mode.rsplit("-", 1)[1])
    assert base in (8192, 16384, 32768, 60000)
    assert 1 <= reps <= 10
    AppendTransport(port).compare(base, reps)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
