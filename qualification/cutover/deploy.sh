#!/bin/bash
# Frozen, per-run evidence and independent systemd recovery are owned by Python.
set -euo pipefail
exec /home/j/.local/share/uv/python/cpython-3.11.15-linux-x86_64-gnu/bin/python3 \
  "$(dirname "$0")/guarded_cutover.py" run "$@"
