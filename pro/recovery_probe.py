#!/usr/bin/env python3
"""Bounded, GPU-idle fault-injection child for the primary recovery supervisor."""
import argparse
import os
from pathlib import Path
import time
import benchmark as bench

p = argparse.ArgumentParser()
p.add_argument('--out', required=True, type=Path)
p.add_argument('--hold-seconds', type=int, default=120)
a = p.parse_args()
bench.require_guard()
if not 10 <= a.hold_seconds <= 180:
    raise ValueError('Recovery probe must be bounded to10..180seconds')
if bench.clients():
    raise RuntimeError('Recovery probe expected an exclusive empty primary GPU')
a.out.mkdir(parents=True, exist_ok=False)
bench.write(a.out / 'ready.json', {'purpose': 'Supervisor fault injection, not a performance benchmark',
    'guard_pid': int(os.environ['PRO_BENCH_GUARD_PID']), 'child_pid': os.getpid(),
    'process_group': os.getpgrp(), 'session': os.environ['PRO_BENCH_SESSION'],
    'bounded_hold_seconds': a.hold_seconds, 'ready_unix': time.time(), 'gpu_work': False})
end = time.monotonic() + a.hold_seconds
while time.monotonic() < end:
    time.sleep(min(.5, max(0, end - time.monotonic())))
bench.write(a.out / 'complete.json', {'ok': True, 'note': 'No signal arrived before bounded natural completion'})
