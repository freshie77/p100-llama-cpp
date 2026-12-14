"""Compare complete native FP32 logit captures without equating numerical and token parity."""
import array
import hashlib
import json
import math
import sys
from pathlib import Path


def records(directory):
    result = {}
    for line in (directory / "logits.jsonl").read_text().splitlines():
        item = json.loads(line)
        if item["case"] == "metadata":
            result["metadata"] = item
        elif "file" in item:
            result[item["case"]] = item
    return result


def values(directory, item):
    data = (directory / item["file"]).read_bytes()
    assert hashlib.sha256(data).hexdigest() == item["logits_sha256"]
    assert len(data) == 4 * item["n_vocab"]
    result = array.array("f")
    result.frombytes(data)
    if sys.byteorder != "little":
        result.byteswap()
    assert all(math.isfinite(x) for x in result)
    return data, result


def compare(left, right):
    a = records(left)
    b = records(right)
    assert a.keys() == b.keys(), (a.keys(), b.keys())
    assert a["metadata"] == b["metadata"], (a["metadata"], b["metadata"])
    rows = []
    for case in a:
        if case == "metadata":
            continue
        aa, bb = a[case], b[case]
        assert all(aa[k] == bb[k] for k in ("slot", "depth", "n_vocab", "dtype", "file"))
        raw_a, va = values(left, aa)
        raw_b, vb = values(right, bb)
        differences = [float(y) - float(x) for x, y in zip(va, vb)]
        norm_a = math.fsum(float(x) * x for x in va)
        sq_diff = math.fsum(x * x for x in differences)
        max_a = max(va)
        max_b = max(vb)
        log_za = max_a + math.log(math.fsum(math.exp(x - max_a) for x in va))
        log_zb = max_b + math.log(math.fsum(math.exp(x - max_b) for x in vb))
        kl_a_b = math.fsum(math.exp(x - log_za) * ((x - log_za) - (y - log_zb))
                          for x, y in zip(va, vb))
        kl_b_a = math.fsum(math.exp(y - log_zb) * ((y - log_zb) - (x - log_za))
                          for x, y in zip(va, vb))
        rows.append(dict(case=case, slot=aa["slot"], depth=aa["depth"], n_logits=len(va),
                         bitwise_equal=raw_a == raw_b,
                         bitwise_unequal_logits=sum(raw_a[i:i+4] != raw_b[i:i+4]
                                                   for i in range(0, len(raw_a), 4)),
                         max_absolute=max(abs(x) for x in differences),
                         rms=math.sqrt(sq_diff / len(va)),
                         relative_l2=math.sqrt(sq_diff / norm_a) if norm_a else None,
                         mean_signed=math.fsum(differences) / len(va),
                         kl_left_to_right=max(0.0, kl_a_b),
                         kl_right_to_left=max(0.0, kl_b_a),
                         left_argmax=aa["argmax"], right_argmax=bb["argmax"],
                         argmax_equal=aa["argmax"] == bb["argmax"],
                         recurrent_state_bytes_equal=aa["recurrent_state_bytes"] == bb["recurrent_state_bytes"],
                         recurrent_state_bitwise_equal=aa["recurrent_state_sha256"] == bb["recurrent_state_sha256"],
                         full_state_compared=bool(aa["full_state_sha256"] and bb["full_state_sha256"]),
                         full_state_bitwise_equal=bool(aa["full_state_sha256"] and bb["full_state_sha256"])
                         and aa["full_state_sha256"] == bb["full_state_sha256"]))
    return dict(left=str(left), right=str(right), metadata=a["metadata"], comparisons=rows,
                all_logits_bitwise=all(x["bitwise_equal"] for x in rows),
                all_argmax_equal=all(x["argmax_equal"] for x in rows),
                all_recurrent_state_bitwise=all(x["recurrent_state_bitwise_equal"] for x in rows),
                maximum_absolute=max(x["max_absolute"] for x in rows),
                maximum_kl=max(max(x["kl_left_to_right"], x["kl_right_to_left"]) for x in rows),
                interpretation="Bitwise equality, numerical error, greedy next-token equality, and behavioral validity are distinct. No quality threshold is inferred from this sample.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: compare-prefill-logits.py LEFT_DIRECTORY RIGHT_DIRECTORY")
    print(json.dumps(compare(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, sort_keys=True))
