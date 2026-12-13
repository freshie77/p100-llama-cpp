#!/usr/bin/env python3
"""Compare fixed time targets using the frozen shared interruption methodology."""
import argparse
from pathlib import Path
import signal
import benchmark as bench

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--targets', nargs='+', type=float, default=[1000, 500, 250])
    p.add_argument('--reps', type=int, default=3)
    a = p.parse_args()
    bench.require_guard()
    if not 1 <= a.reps <= 6 or any(not 1 <= x <= 1000 for x in a.targets):
        raise ValueError('Invalid repetitions or time target')
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / 'scheduler-controls-harness.py').write_bytes(Path(__file__).read_bytes())
    protocol, _, _ = bench.load_protocol(a.out)
    a.candidate = str(bench.BASE / 'build/bin/llama-server')
    a.port = 18994
    a.bf16_head = False
    a.near_capacity = False
    plan = [('baseline', 0)] + [('candidate', x) for x in a.targets] + [('baseline', 0)]
    bench.write(a.out / 'control-plan.json', {'plan': plan, 'reps': a.reps,
        'note': 'Original production baseline brackets each target sweep; output-head flag remains off.'})
    for index, (label, target) in enumerate(plan):
        bench.run_one(a, protocol, label, index, 'interrupt', target)
    bench.write(a.out / 'complete.json', {'ok': True, 'targets': a.targets, 'reps': a.reps})

if __name__ == '__main__':
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt('Scheduler controls interrupted; private-server cleanup follows')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    main()
