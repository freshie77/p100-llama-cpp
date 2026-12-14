"""Compare native logit captures across explicitly declared batch configurations.

The frozen compare-prefill-logits.py continues to require identical metadata.
This companion retains both original metadata dictionaries, requires all
non-batch workload metadata and every captured slot/depth to match, and uses the
same complete-vocabulary numerical metrics. Legacy metadata may omit 'deltas';
the canonical original sequence is inferred only when the actual capture and
continuity records prove that sequence. No numerical tolerance or pass threshold
is introduced here.
"""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ORIGINAL = Path(__file__).with_name("compare-prefill-logits.py")
spec = importlib.util.spec_from_file_location("frozen_prefill_logits", ORIGINAL)
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)
LEGACY_DELTAS = [128, 512, 1024, 2048]


def admission_schedule(count, metadata):
    """Outer llama_decode admissions, distinct from internal microbatch splits."""
    shaped = "prefill_shape" in metadata
    assert shaped == ("decode_admission_max" in metadata), "incomplete shape declaration"
    shape = metadata.get("prefill_shape", 0)
    if shaped:
        assert type(shape) is int and shape in (1, 3), shape
        assert metadata["decode_admission_max"] == 4096
    maximum = metadata["decode_admission_max"] if shaped else metadata["batch"]
    assert type(maximum) is int and maximum > 0
    chunks = []
    remaining = count
    while remaining:
        current = min(remaining, maximum)
        if shaped and shape & 1 and 2049 <= remaining <= 4095:
            current = 2048
        elif shaped and shape & 2 and remaining in (513, 1025):
            current = remaining - 1
        assert 0 < current <= maximum and current <= remaining
        chunks.append(current)
        remaining -= current
    return chunks


def manifest(directory):
    rows = [json.loads(line) for line in (directory / "logits.jsonl").read_text().splitlines()]
    metadata_rows = [row for row in rows if row.get("case") == "metadata"]
    assert len(metadata_rows) == 1, ("metadata count", len(metadata_rows))
    metadata = metadata_rows[0]
    captures = {}
    for row in rows:
        if "file" not in row:
            continue
        assert row["case"] not in captures, ("duplicate capture", row["case"])
        assert Path(row["file"]).name == row["file"], ("nonlocal filename", row["file"])
        assert row["dtype"] == "float32-le", row["dtype"]
        captures[row["case"]] = row
    deltas = metadata.get("deltas", LEGACY_DELTAS)
    assert isinstance(deltas, list) and deltas and all(type(n) is int and n > 0 for n in deltas)
    assert len(set(deltas)) == len(deltas), ("ambiguous capture names", deltas)
    expected = {}
    for slot in range(metadata["parallel"]):
        depth = metadata["base"]
        expected[f"seed-s{slot}"] = (slot, depth)
        for delta in deltas:
            depth += delta
            expected[f"append{delta}-s{slot}"] = (slot, depth)
    assert set(captures) == set(expected), ("capture sets", sorted(captures), sorted(expected))
    for case, pair in expected.items():
        assert (captures[case]["slot"], captures[case]["depth"]) == pair, case
    continuity = [row for row in rows if row.get("case") == "continuity"]
    expected_continuity = []
    depth = metadata["base"]
    for delta in deltas:
        for slot in range(metadata["parallel"]):
            expected_continuity.append((slot, delta, depth, depth + delta))
        depth += delta
    actual_continuity = [(row["slot"], row["new_tokens"], row["cached_depth"], row["depth_after"])
                         for row in continuity]
    assert actual_continuity == expected_continuity, ("continuity", actual_continuity, expected_continuity)
    schedules = {}
    for case, row in captures.items():
        count = metadata["base"] if case.startswith("seed-") else int(case.split("-")[0][6:])
        chunks = admission_schedule(count, metadata)
        assert ("decode_chunks" in row) == ("prefill_shape" in metadata), ("chunk declaration", case)
        if "decode_chunks" in row:
            assert isinstance(row["decode_chunks"], list)
            assert all(type(n) is int and n > 0 for n in row["decode_chunks"])
            assert row["decode_chunks"] == chunks, ("actual admission plan", case, row["decode_chunks"], chunks)
        schedules[case] = chunks
    return metadata, captures, continuity, deltas, schedules


def compare(left, right, allow_batch_change=False, allow_prefill_shape_change=False):
    ma, a, ca, da, sa = manifest(left)
    mb, b, cb, db, sb = manifest(right)
    na, nb = dict(ma, deltas=da), dict(mb, deltas=db)
    if "prefill_shape" in ma or "prefill_shape" in mb:
        for normalized in (na, nb):
            normalized.setdefault("prefill_shape", 0)
            normalized.setdefault("decode_admission_max", normalized["batch"])
    differences = {key: {"left": na.get(key), "right": nb.get(key)}
                   for key in sorted(set(na) | set(nb))
                   if key not in na or key not in nb or na[key] != nb[key]}
    allowed = {"batch", "microbatch"} if allow_batch_change else set()
    if allow_prefill_shape_change:
        allowed.update(("prefill_shape", "decode_admission_max"))
    assert set(differences) <= allowed, ("unexpected metadata differences", differences)
    for key in allowed:
        if key in na or key in nb:
            minimum = 0 if key == "prefill_shape" else 1
            assert type(na[key]) is int and na[key] >= minimum
            assert type(nb[key]) is int and nb[key] >= minimum
    assert a.keys() == b.keys()
    comparisons = []
    for case in a:
        aa, bb = a[case], b[case]
        assert all(aa[k] == bb[k] for k in ("slot", "depth", "n_vocab", "dtype", "file")), case
        raw_a, va = frozen.values(left, aa)
        raw_b, vb = frozen.values(right, bb)
        argmax_a = max(range(len(va)), key=va.__getitem__)
        argmax_b = max(range(len(vb)), key=vb.__getitem__)
        assert aa["argmax"] == argmax_a and bb["argmax"] == argmax_b, ("argmax metadata", case)
        ds = [float(y) - float(x) for x, y in zip(va, vb)]
        norm_a = math.fsum(float(x) * x for x in va)
        sq_diff = math.fsum(x * x for x in ds)
        max_a, max_b = max(va), max(vb)
        log_za = max_a + math.log(math.fsum(math.exp(x - max_a) for x in va))
        log_zb = max_b + math.log(math.fsum(math.exp(x - max_b) for x in vb))
        kl_a_b = math.fsum(math.exp(x - log_za) * ((x - log_za) - (y - log_zb))
                          for x, y in zip(va, vb))
        kl_b_a = math.fsum(math.exp(y - log_zb) * ((y - log_zb) - (x - log_za))
                          for x, y in zip(va, vb))
        full_compared = bool(aa["full_state_sha256"] and bb["full_state_sha256"])
        comparisons.append(dict(
            case=case, slot=aa["slot"], depth=aa["depth"], n_logits=len(va),
            bitwise_equal=raw_a == raw_b,
            bitwise_unequal_logits=sum(raw_a[i:i+4] != raw_b[i:i+4] for i in range(0, len(raw_a), 4)),
            max_absolute=max(abs(x) for x in ds),
            rms=math.sqrt(sq_diff / len(va)),
            relative_l2=math.sqrt(sq_diff / norm_a) if norm_a else None,
            mean_signed=math.fsum(ds) / len(va),
            kl_left_to_right=max(0.0, kl_a_b), kl_right_to_left=max(0.0, kl_b_a),
            left_argmax=argmax_a, right_argmax=argmax_b, argmax_equal=argmax_a == argmax_b,
            recurrent_state_bytes_equal=aa["recurrent_state_bytes"] == bb["recurrent_state_bytes"],
            recurrent_state_bitwise_equal=aa["recurrent_state_sha256"] == bb["recurrent_state_sha256"],
            full_state_compared=full_compared,
            full_state_bytes_equal=aa["full_state_bytes"] == bb["full_state_bytes"] if full_compared else None,
            full_state_bitwise_equal=(aa["full_state_sha256"] == bb["full_state_sha256"]) if full_compared else None,
        ))
    full_rows = [row for row in comparisons if row["full_state_compared"]]
    return dict(
        left=str(left), right=str(right), left_metadata=ma, right_metadata=mb,
        allowed_batch_change=allow_batch_change,
        allowed_prefill_shape_change=allow_prefill_shape_change,
        configuration_differences=differences,
        decode_admission_schedules=dict(left=sa, right=sb, all_identical=sa == sb,
            left_inferred="prefill_shape" not in ma, right_inferred="prefill_shape" not in mb,
            interpretation="These are outer llama_decode call sizes. Legacy unshaped captures admit llama_n_batch(ctx); internal microbatch slicing is separately declared in metadata. Enabled shaped captures are checked against every actual decode_chunks array."),
        legacy_deltas_inferred={"left": "deltas" not in ma, "right": "deltas" not in mb},
        capture_layout_verified=True,
        continuity={"left": ca, "right": cb,
                    "all_inactive_recurrent_unchanged": all(row["inactive_recurrent_unchanged"] is True for row in ca + cb)},
        comparisons=comparisons,
        all_logits_bitwise=all(row["bitwise_equal"] for row in comparisons),
        all_argmax_equal=all(row["argmax_equal"] for row in comparisons),
        all_recurrent_state_bitwise=all(row["recurrent_state_bitwise_equal"] for row in comparisons),
        full_state_capture_count=len(full_rows),
        all_captured_full_state_bitwise=all(row["full_state_bitwise_equal"] for row in full_rows) if full_rows else None,
        maximum_absolute=max(row["max_absolute"] for row in comparisons),
        maximum_rms=max(row["rms"] for row in comparisons),
        maximum_relative_l2=max(row["relative_l2"] for row in comparisons if row["relative_l2"] is not None),
        maximum_kl=max(max(row["kl_left_to_right"], row["kl_right_to_left"]) for row in comparisons),
        provenance={
            "frozen_comparator": str(ORIGINAL), "frozen_comparator_sha256": hashlib.sha256(ORIGINAL.read_bytes()).hexdigest(),
            "companion_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "left_manifest_sha256": hashlib.sha256((left / "logits.jsonl").read_bytes()).hexdigest(),
            "right_manifest_sha256": hashlib.sha256((right / "logits.jsonl").read_bytes()).hexdigest(),
        },
        interpretation="Exact workload and capture layout are verified while the declared batch configuration may differ. Bitwise equality, numerical error, greedy next-token equality, recurrent-state equality, and behavioral validity remain distinct. No numerical tolerance or quality threshold is inferred."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("--allow-batch-change", action="store_true",
                        help="Explicitly permit only batch/microbatch metadata differences.")
    parser.add_argument("--allow-prefill-shape-change", action="store_true",
                        help="Explicitly permit only declared prefill_shape/decode_admission_max changes; validate every actual admission schedule.")
    args = parser.parse_args()
    print(json.dumps(compare(args.left, args.right, args.allow_batch_change,
                             args.allow_prefill_shape_change), indent=2, sort_keys=True))
