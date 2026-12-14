#!/usr/bin/env python3
"""Run the isolated actual-weight Q4 shared-bank-swizzle ablation.

This launches GPU work and must be called only inside the parent's exclusive
primary-P100 experimental session. Q6 invokes the same original NN kernel in
both comparison columns and is explicitly a timing/control row.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from inventory import metadata


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: dequant-swizzle-check.py MODEL")
    model = Path(sys.argv[1])
    info = metadata(model)
    root = Path(__file__).resolve().parents[2]
    binary = root / "dequant-swizzle-check"
    manifest_path = root / "dequant-swizzle-check-build.json"
    manifest = json.loads(manifest_path.read_text())
    expected = manifest["files"][str(binary)]
    actual = hashlib.sha256(binary.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError("standalone binary does not match build manifest")
    seen = set()
    for name, (dims, dtype, offset) in info["tensors"].items():
        if not name.endswith(("ffn_gate.weight", "ffn_down.weight")):
            continue
        key = (tuple(dims), dtype)
        if key in seen:
            continue
        seen.add(key)
        k, m = dims
        if dtype not in (12, 14) or (m * k) % 256:
            raise RuntimeError(f"unexpected actual-model tensor shape/type: {key}")
        nbytes = (m * k // 256) * (144 if dtype == 12 else 210)
        byte_offset = info["data_offset"] + offset
        with model.open("rb") as f:
            f.seek(byte_offset)
            raw = f.read(nbytes)
        if len(raw) != nbytes:
            raise RuntimeError("model tensor short read")
        tensor_sha256 = hashlib.sha256(raw).hexdigest()
        del raw
        result = subprocess.run(
            [str(binary), str(model), str(byte_offset), str(m), str(k), str(dtype)],
            check=False, capture_output=True, text=True,
        )
        if result.stderr:
            print(result.stderr, file=sys.stderr, end="")
        rows = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        if len(rows) != 1:
            raise RuntimeError(f"expected one native result row, got {len(rows)}; rc={result.returncode}")
        row = rows[0]
        row.update(
            tensor_name=name,
            model_filename=model.name,
            tensor_offset=byte_offset,
            tensor_sha256=tensor_sha256,
            binary_sha256=actual,
            generated_source_sha256=manifest["files"][str(root / "dequant-swizzle-check-source.cu")],
            alternative="shared_column_xor_swizzle" if dtype == 12 else "unchanged_q6_nn_control",
            bandwidth_interpretation="logical_input_plus_output_only_not_measured_HBM_traffic",
        )
        print(json.dumps(row, separators=(",", ":")), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)
        if not row["all_outputs_bitwise_equal"]:
            raise RuntimeError("native correctness failure")
    if len(seen) != 3:
        raise RuntimeError(f"expected three unique actual tensor shapes/types, got {seen}")


if __name__ == "__main__":
    main()
