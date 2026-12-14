#!/usr/bin/env python3
import json
from pathlib import Path
import subprocess
import sys
from inventory import metadata

model = Path(sys.argv[1])
info = metadata(model)
root = Path(__file__).resolve().parents[2]
seen = set()
for name, (dims, dtype, offset) in info["tensors"].items():
    if not name.endswith(("ffn_gate.weight", "ffn_down.weight")):
        continue
    key = (tuple(dims), dtype)
    if key in seen:
        continue
    seen.add(key)
    k, m = dims
    subprocess.run([str(root / "dequant-check"), str(model), str(info["data_offset"] + offset),
                    str(m), str(k), str(dtype)], check=True)
assert len(seen) == 3, seen
