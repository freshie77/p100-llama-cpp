"""Deterministic, fresh-token P100 prefill workload for private benchmark servers."""
import concurrent.futures as cf
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import common

PROTOCOL = "astra-prefill-v1"
LENGTHS = (512, 1024, 2048, 4096, 8192, 16384, 32768, 64000)
DELTAS = (128, 512, 1024, 2048)
PRINT_LOCK = threading.Lock()


def emit(**row):
    with PRINT_LOCK:
        common.emit(**row)


def digest(value):
    return common.sha(value)


class Workload:
    def __init__(self, port):
        assert 1024 < port < 65536 and port != 8094
        self.port = port
        self.props = common.post(port, "props")
        self.cfg = self.props["inference_state_configuration"]
        assert self.cfg["context_per_slot"] == 65536 and self.cfg["parallel"] == 2
        text = "Synthetic engineering record. Preserve sources, uncertainty, and corrections.\n"
        text += "".join(
            "Record %d: retain the original report; attach its correction to the source. "
            "The Cedar code is amber. The Willow code is violet.\n" % i
            for i in range(6000)
        )
        self.source = self.tokens(text)
        self.suffix = self.tokens("\nWhich document should be retained? Answer in one short sentence.\n")
        assert len(self.source) > 66000
        self.counter = 0
        emit(case="prefill-metadata", protocol=PROTOCOL,
             protocol_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             corpus_sha256=digest(self.source), suffix_sha256=digest(self.suffix),
             binary=self.props["build_info"], revision=self.props["inference_backend_revision"],
             config=self.cfg, template_sha256=digest(self.props["chat_template"]),
             fresh_lengths=LENGTHS, incremental_deltas=DELTAS)

    def tokens(self, text):
        return common.post(self.port, "tokenize", {"content": text, "add_special": False})["tokens"]

    def prefix(self, size, sister=False):
        start = 1024 if sister else 0
        result = self.source[start:start + size]
        assert len(result) == size
        return result

    def prompt(self, size):
        assert size > len(self.suffix)
        return self.prefix(size - len(self.suffix)) + self.suffix

    def tail(self, size, variant=0):
        assert size > len(self.suffix)
        start = 64000 + variant * 97
        return self.source[start:start + size - len(self.suffix)] + self.suffix

    def slots(self):
        return common.post(self.port, "slots")

    def snapshot(self, slot, tag):
        self.counter += 1
        filename = "%s-%s-%d-%d.bin" % (PROTOCOL, tag, slot, self.counter)
        t0 = time.monotonic_ns()
        result = common.post(self.port, "slots/%d?action=save" % slot, {"filename": filename})
        emit(case="prefill-state-save", slot=slot, tag=tag, receipt=result,
             wall_ms=(time.monotonic_ns() - t0) / 1e6)
        assert result["n_written"] > 0
        return result

    def restore(self, slot, snapshot, tag):
        t0 = time.monotonic_ns()
        result = common.post(self.port, "slots/%d?action=restore" % slot,
                             {"filename": snapshot["filename"]})
        emit(case="prefill-state-restore", slot=slot, tag=tag, receipt=result,
             wall_ms=(time.monotonic_ns() - t0) / 1e6)
        assert result["n_restored"] == snapshot["n_saved"]
        assert result["n_read"] == snapshot["n_written"]

    def evaluate(self, case, prompt, rep=0, slot=0, cached=0, generation=32,
                 maintenance=False, progress_signal=None, **extra):
        args = dict(prompt=prompt, id_slot=slot, n_predict=generation, temperature=0,
                    seed=42, ignore_eos=True, return_tokens=True,
                    cache_prompt=cached > 0, cognitive_maintenance=maintenance,
                    stream=True, return_progress=True)
        text = ""
        ids = []
        timings = {}
        terminal = {}
        first_text = None
        first_token = None
        first_progress = None
        end_progress = None
        progress = []
        finished = False
        t0 = time.monotonic_ns()
        with common.req(self.port, "completion", args, timeout=240) as response:
            headers_ns = time.monotonic_ns()
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    finished = True
                    break
                item = json.loads(data)
                now = time.monotonic_ns()
                if "error" in item:
                    raise RuntimeError(item["error"])
                if item.get("timings"):
                    timings = item["timings"]
                if "prompt_progress" in item:
                    p = item["prompt_progress"]
                    if first_progress is None:
                        first_progress = now
                    progress.append(dict(received_ns=now, **p))
                    if p["processed"] >= p["total"]:
                        end_progress = now
                    elif progress_signal is not None and (progress_signal.get("admission_only", False) or p["processed"] > p["cache"]):
                        progress_signal["observation"] = dict(received_ns=now, **p)
                        progress_signal["event"].set()
                delta = item.get("content", "")
                if delta:
                    if first_text is None:
                        first_text = now
                    text += delta
                output_ids = [token for token in item.get("tokens", []) if token >= 0] if "prompt_progress" not in item else []
                if output_ids:
                    if first_token is None:
                        first_token = now
                    ids.extend(output_ids)
                if item.get("stop"):
                    terminal = item
                    finished = True
        end = time.monotonic_ns()
        if not (finished and timings and terminal):
            raise RuntimeError((case, "incomplete native SSE", finished, timings))
        fresh = timings["prompt_n"]
        reused = timings["cache_n"]
        expected_fresh = len(prompt) - cached
        row = dict(case=case, rep=rep, slot=slot, maintenance=maintenance,
                   input_tokens=len(prompt), expected_cached=cached, expected_fresh=expected_fresh,
                   fresh_tokens=fresh, cached_tokens=reused, timings=timings,
                   native_prefill_tps=1000 * fresh / timings["prompt_ms"],
                   native_prefill_ms=timings["prompt_ms"],
                   generation_tps=timings.get("predicted_per_second"),
                   generation_tokens=timings.get("predicted_n"), generation_limit=generation,
                   ttft_ms=None if first_text is None else (first_text-t0)/1e6,
                   first_token_ms=None if first_token is None else (first_token-t0)/1e6,
                   prefill_wall_ms=None if end_progress is None or first_progress is None
                   else (end_progress-first_progress)/1e6,
                   request_to_prefill_complete_ms=None if end_progress is None else (end_progress-t0)/1e6,
                   total_ms=(end-t0)/1e6, headers_ms=(headers_ns-t0)/1e6,
                   request_sha256=digest(args), prompt_sha256=digest(prompt),
                   content=text, content_sha256=digest(text), ids=ids, ids_sha256=digest(ids),
                   start_ns=t0, first_ns=first_text, end_ns=end, progress=progress,
                   stop_type=terminal.get("stop_type"),
                   tokens_cached_after=terminal.get("tokens_cached"),
                   truncated=terminal.get("truncated"),
                   cache_correct=(fresh == expected_fresh and reused == cached), **extra)
        emit(**row)
        assert not row["truncated"], row
        assert row["cache_correct"], (case, fresh, reused, expected_fresh, cached)
        assert len(ids) == generation, (case, len(ids), generation)
        return row

    def seed(self, case, prompt, slot, maintenance=False):
        args = dict(prompt=prompt, id_slot=slot, n_predict=0, temperature=0, seed=42,
                    cache_prompt=False, cognitive_maintenance=maintenance, stream=False)
        t0 = time.monotonic_ns()
        result = common.post(self.port, "completion", args)
        timings = result["timings"]
        emit(case=case, slot=slot, input_tokens=len(prompt), timings=timings,
             total_ms=(time.monotonic_ns()-t0)/1e6, prompt_sha256=digest(prompt),
             maintenance=maintenance, generated_tokens=result.get("tokens_predicted"),
             retained=result.get("tokens_cached"),
             prefill_complete=result.get("cognitive_prefill_complete"))
        assert timings["prompt_n"] == len(prompt) and timings["cache_n"] == 0, result
        assert result.get("tokens_predicted") == 0 and result.get("cognitive_prefill_complete") is True, result
        assert result.get("tokens_cached") == len(prompt), result
        assert self.slots()[slot]["n_prompt_tokens"] == len(prompt), self.slots()
        return result

    def fresh(self, lengths, reps):
        for rep in range(reps):
            # Alternation of binary order belongs to the supervised parent.
            for size in lengths:
                self.evaluate("fresh-%d" % size, self.prompt(size), rep=rep)

    def incremental(self, base, reps):
        prefix = self.prefix(base)
        self.seed("incremental-seed-%d" % base, prefix, 0)
        saved = self.snapshot(0, "incremental-%d" % base)
        assert saved["n_saved"] == base
        for rep in range(reps):
            for delta in DELTAS:
                self.restore(0, saved, "incremental-%d" % base)
                self.evaluate("incremental-%d-%d" % (base, delta),
                              prefix + self.tail(delta), rep=rep, cached=base,
                              resident_depth=base, appended_tokens=delta)
        emit(case="incremental-complete", base=base, reps=reps)

    def chained(self, base, reps):
        for rep in range(reps):
            prefix = self.prefix(base)
            self.seed("chained-seed-%d" % base, prefix, 0)
            retained = base
            total_introduced = 0
            total_fresh = 0
            total_cached = 0
            rows = []
            for turn, delta in enumerate(DELTAS):
                before = self.slots()[0]
                assert before["n_prompt_tokens"] == retained and not before["is_processing"], before
                pending_output = len(prefix) - retained
                assert 0 <= pending_output <= 1, (len(prefix), retained)
                prompt = prefix + self.tail(delta, turn)
                assert len(prompt) + 32 < 65536
                row = self.evaluate("chained-%d-%d" % (base, delta), prompt, rep=rep,
                                    slot=0, cached=retained, resident_depth=retained,
                                    appended_tokens=delta, introduced_tokens=delta,
                                    pending_output_tokens=pending_output, turn=turn,
                                    restores_between_turns=0)
                assert row["fresh_tokens"] == delta + pending_output
                after = self.slots()[0]
                prefix = prompt + row["ids"]
                retained = after["n_prompt_tokens"]
                assert 0 <= len(prefix) - retained <= 1, (len(prefix), retained)
                assert retained >= len(prompt), after
                total_introduced += delta
                total_fresh += row["fresh_tokens"]
                total_cached += row["cached_tokens"]
                rows.append(dict(turn=turn, introduced=delta, pending_output=pending_output,
                                 fresh=row["fresh_tokens"], reused=row["cached_tokens"],
                                 native_prefill_ms=row["native_prefill_ms"],
                                 native_prefill_tps=row["native_prefill_tps"],
                                 ttft_ms=row["ttft_ms"], retained_after=retained,
                                 full_history_tokens=len(prefix)))
            emit(case="chained-summary", rep=rep, initial_depth=base, final_depth=retained,
                 full_history_tokens=len(prefix), introduced_tokens=total_introduced,
                 fresh_tokens=total_fresh, cached_tokens=total_cached,
                 old_prefix_reingested=False, restores_between_turns=0,
                 all_output_tokens_preserved=True, turns=rows)

    def dual(self, base, reps):
        primary = self.prefix(base)
        sister = self.prefix(base, sister=True)
        self.seed("dual-primary-seed", primary, 0)
        self.seed("dual-sister-seed", sister, 1, maintenance=True)
        saved0 = self.snapshot(0, "dual-primary")
        saved1 = self.snapshot(1, "dual-sister")
        for rep in range(reps):
            self.restore(0, saved0, "dual-primary")
            self.restore(1, saved1, "dual-sister")
            before = self.slots()
            assert all(x["n_prompt_tokens"] == base for x in before), before
            first = self.evaluate("dual-primary-incremental", primary + self.tail(128),
                                  rep=rep, slot=0, cached=base, resident_depth=base,
                                  appended_tokens=128, both_populated=True)
            primary_after = self.slots()[0]
            adopted = self.evaluate("warm-sister-adoption", sister + self.tail(512, 1),
                                    rep=rep, slot=1, cached=base, resident_depth=base,
                                    appended_tokens=512, both_populated=True)
            state = self.slots()
            assert state[0]["n_prompt_tokens"] == primary_after["n_prompt_tokens"]
            retained = state[1]["n_prompt_tokens"]
            actual_prefix = sister + self.tail(512, 1) + adopted["ids"]
            pending_output = len(actual_prefix) - retained
            assert 0 <= pending_output <= 1, (len(actual_prefix), retained)
            followup = self.evaluate("warm-sister-followup", actual_prefix + self.tail(128, 2),
                                     rep=rep, slot=1, cached=retained, resident_depth=retained,
                                     appended_tokens=128, introduced_tokens=128,
                                     pending_output_tokens=pending_output, both_populated=True)
            emit(case="warm-adoption-summary", rep=rep, initial_slots=before,
                 after_adoption_slots=state, final_slots=self.slots(),
                 primary_retained_during_sister=True, copy_performed=False,
                 adoption_cache_n=adopted["cached_tokens"],
                 followup_cache_n=followup["cached_tokens"],
                 primary_content_sha256=first["content_sha256"])
        emit(case="dual-complete", base=base, reps=reps)

    def concurrent(self, reps):
        base = 8192
        prefix = self.prefix(base)
        self.seed("concurrent-primary-seed", prefix, 0)
        saved = self.snapshot(0, "concurrent-primary")
        bg_prompt = self.prompt(16384)
        for rep in range(reps):
            self.restore(0, saved, "concurrent-primary")
            progress = {"event": threading.Event(), "admission_only": True}
            with cf.ThreadPoolExecutor(2) as pool:
                future = pool.submit(self.evaluate, "active-compaction", bg_prompt,
                                     rep=rep, slot=1, maintenance=True, progress_signal=progress)
                assert progress["event"].wait(45), "No active compaction prefill progress"
                time.sleep((.25, .65, 1.05)[rep % 3])
                observation = dict(progress["observation"])
                foreground = self.evaluate("foreground-during-compaction",
                                           prefix + self.tail(512), rep=rep, slot=0,
                                           cached=base, resident_depth=base,
                                           appended_tokens=512, compaction_observation=observation)
                background = future.result()
            active_at_arrival = foreground["start_ns"] < background["first_ns"]
            emit(case="concurrent-summary", rep=rep, active_at_arrival=active_at_arrival,
                 observed_prefill=observation, foreground_ttft_ms=foreground["ttft_ms"],
                 background_completion_ms=background["total_ms"],
                 foreground_finished_first=foreground["end_ns"] < background["end_ns"],
                 arrival_offset_ms=(foreground["start_ns"]-background["start_ns"])/1e6)
            assert active_at_arrival
        emit(case="concurrent-complete", reps=reps)

    def long_concurrent(self, reps):
        # Same foreground-arrival protocol as concurrent(), but compaction
        # generates 512 tokens so scheduler changes can be checked for
        # meaningful output drift rather than only a 32-token prefix.
        base = 8192
        prefix = self.prefix(base)
        self.seed("long-concurrent-primary-seed", prefix, 0)
        saved = self.snapshot(0, "long-concurrent-primary")
        bg_prompt = self.prompt(16384)
        for rep in range(reps):
            self.restore(0, saved, "long-concurrent-primary")
            progress = {"event": threading.Event(), "admission_only": True}
            with cf.ThreadPoolExecutor(2) as pool:
                future = pool.submit(self.evaluate, "long-active-compaction", bg_prompt,
                                     rep=rep, slot=1, maintenance=True,
                                     progress_signal=progress, generation=512)
                assert progress["event"].wait(45), "No long compaction prefill progress"
                time.sleep((.25, .65, 1.05)[rep % 3])
                observation = dict(progress["observation"])
                foreground = self.evaluate("long-foreground-during-compaction",
                                           prefix + self.tail(512), rep=rep, slot=0,
                                           cached=base, resident_depth=base,
                                           appended_tokens=512, generation=32,
                                           compaction_observation=observation)
                background = future.result()
            active_at_arrival = foreground["start_ns"] < background["first_ns"]
            emit(case="long-concurrent-summary", rep=rep,
                 active_at_arrival=active_at_arrival,
                 observed_prefill=observation,
                 foreground_ttft_ms=foreground["ttft_ms"],
                 background_completion_ms=background["total_ms"],
                 background_generation_tps=background["generation_tps"],
                 background_tokens=background["ids"],
                 background_text=background["content"],
                 background_ids_sha256=background["ids_sha256"],
                 foreground_ids_sha256=foreground["ids_sha256"],
                 foreground_finished_first=foreground["end_ns"] < background["end_ns"],
                 arrival_offset_ms=(foreground["start_ns"]-background["start_ns"])/1e6)
            assert active_at_arrival
        emit(case="long-concurrent-complete", reps=reps)

    def rewind(self, reps):
        for rep in range(reps):
            base = self.prefix(2048)
            self.seed("rewind-prefix", base, 0)
            saved = self.snapshot(0, "rewind-prefix")
            self.evaluate("rewind-advance", base + self.tail(128), rep=rep, cached=2048)
            target = base[:-3] + self.tail(128, 1)
            # This intentionally permits a native fallback to full re-evaluation.
            # Raw records expose whether the server actually reused anything.
            args = dict(prompt=target, n_predict=32, id_slot=0, temperature=0,
                        seed=42, ignore_eos=True, return_tokens=True, cache_prompt=True)
            t0 = time.monotonic_ns()
            rewound = common.post(self.port, "completion", args)
            reference = common.post(self.port, "completion", dict(args, cache_prompt=False, id_slot=1))
            emit(case="http-rewind-probe", rep=rep, prompt_sha256=digest(target),
                 rewind_timings=rewound["timings"], cold_timings=reference["timings"],
                 same_ids=rewound.get("tokens") == reference.get("tokens"),
                 same_text=rewound["content"] == reference["content"],
                 rewind_ids=rewound.get("tokens"), reference_ids=reference.get("tokens"),
                 native_reuse=rewound["timings"]["cache_n"],
                 fallback_full_prefill=rewound["timings"]["cache_n"] == 0,
                 wall_ms=(time.monotonic_ns()-t0)/1e6,
                 note="HTTP fallback is distinct from native recurrent snapshot rollback")
            self.restore(0, saved, "rewind-prefix")
            a = self.evaluate("restore-append", base + self.tail(128, 2),
                              rep=rep, cached=2048)
            b = self.evaluate("restore-append-reference", base + self.tail(128, 2),
                              rep=rep, slot=1)
            emit(case="restore-append-parity", rep=rep, same_ids=a["ids"] == b["ids"],
                 same_text=a["content"] == b["content"])


def run(port, mode, reps):
    w = Workload(port)
    if mode == "profile8192":
        w.fresh((8192,), reps)
    elif mode == "fresh-small":
        w.fresh(LENGTHS[:4], reps)
    elif mode == "fresh-mid":
        w.fresh(LENGTHS[4:6], reps)
    elif mode == "fresh-long":
        w.fresh(LENGTHS[6:], reps)
    elif mode == "fresh-all":
        w.fresh(LENGTHS, reps)
    elif mode.startswith("fresh-") and mode[6:].isdigit():
        w.fresh((int(mode[6:]),), reps)
    elif mode.startswith("inc-"):
        w.incremental(int(mode[4:]), reps)
    elif mode.startswith("chain-"):
        w.chained(int(mode[6:]), reps)
    elif mode.startswith("dual-"):
        w.dual(int(mode[5:]), reps)
    elif mode == "concurrent":
        w.concurrent(reps)
    elif mode == "longconcurrent":
        w.long_concurrent(reps)
    elif mode == "rollback":
        w.rewind(reps)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
