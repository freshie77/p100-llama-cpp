"""Supplemental resident-tail shape sweep; the frozen standard matrix is unchanged.

Invoke against a private benchmark server:
    python3 astra63/prefill_tail_sweep.py PORT tails-60000 REPS
The supervised parent may dispatch the same mode through prefill_session.sh.
"""
import hashlib
import sys
from pathlib import Path

from prefill_workload import Workload, PROTOCOL as PARENT_PROTOCOL, digest, emit


PROTOCOL = "astra-prefill-tail-sweep-v1"
TAILS = (513, 1025, 2049, 2304, 3072, 4095, 4096)
BASE = 60000
GENERATION = 32


def run(port, mode, reps):
    if mode != "tails-60000":
        raise ValueError(mode)
    assert 1 <= reps <= 10
    workload = Workload(port)
    prefix = workload.prefix(BASE)
    assert len(prefix) == BASE
    assert BASE + max(TAILS) + GENERATION < workload.cfg["context_per_slot"]
    emit(
        case="tail-sweep-metadata",
        protocol=PROTOCOL,
        supplemental_protocol=True,
        parent_protocol=PARENT_PROTOCOL,
        helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        parent_workload_sha256=hashlib.sha256(
            Path(__file__).with_name("prefill_workload.py").read_bytes()
        ).hexdigest(),
        corpus_sha256=digest(workload.source),
        suffix_sha256=digest(workload.suffix),
        resident_depth=BASE,
        deltas=TAILS,
        repetitions=reps,
        generation_limit=GENERATION,
        seeded_slots=(0,),
        snapshots_outside_measurement=True,
        restores_outside_measurement=True,
        execution_order="ascending on even repetitions, descending on odd repetitions",
        note="Supplemental shape sweep. Each request evaluates exactly its declared fresh tail "
             "after restoring the same resident prefix. No pending output is present. "
             "The standard prefill protocol and its matrix are unchanged.",
    )
    tag = "tail-sweep-%d" % BASE
    workload.seed("tail-sweep-seed-%d" % BASE, prefix, 0)
    saved = workload.snapshot(0, tag)
    assert saved["n_saved"] == BASE
    checked = 0
    for rep in range(reps):
        order = TAILS if rep % 2 == 0 else tuple(reversed(TAILS))
        for delta in order:
            workload.restore(0, saved, tag)
            state = workload.slots()[0]
            assert state["n_prompt_tokens"] == BASE and not state["is_processing"], state
            tail = workload.tail(delta)
            assert len(tail) == delta
            row = workload.evaluate(
                "tail-sweep-%d-%d" % (BASE, delta),
                prefix + tail,
                rep=rep,
                slot=0,
                cached=BASE,
                generation=GENERATION,
                protocol=PROTOCOL,
                supplemental_protocol=True,
                resident_depth=BASE,
                appended_tokens=delta,
                pending_output_tokens=0,
            )
            assert row["fresh_tokens"] == delta and row["cached_tokens"] == BASE, row
            assert row["generation_tokens"] == GENERATION, row
            checked += 1
    emit(case="tail-sweep-complete", protocol=PROTOCOL, supplemental_protocol=True,
         resident_depth=BASE, deltas=TAILS, repetitions=reps, checks=checked,
         exact_fresh_cache_checks=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: prefill_tail_sweep.py PORT tails-60000 REPS")
    run(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
