#!/usr/bin/env python3
"""Bounded original-binary configuration controls, with unchanged model/context/slots."""
import argparse
from pathlib import Path
import signal
import traceback
import benchmark as bench

CONTROLS = [
    ('production-default', [], {}),
    ('batch2048-ubatch1024', ['--batch-size', '2048', '--ubatch-size', '1024'], {}),
    ('batch1024-ubatch512', ['--batch-size', '1024', '--ubatch-size', '512'], {}),
    ('threads16', ['--threads', '16', '--threads-batch', '16'], {}),
    ('threads8', ['--threads', '8', '--threads-batch', '8'], {}),
    ('one-block-on-cpu', ['--n-gpu-layers', '32'], {}),
    ('attention-large-default', [], {}),
    ('flash-upstream', [], {'GGML_CUDA_FA_GEMM': '0'}),
    ('flash-off-ubatch128', ['--flash-attn', 'off', '--ubatch-size', '128'], {}),
    ('q8-cache-control', ['--cache-type-k', 'q8_0', '--cache-type-v', 'q8_0'], {}),
    ('gdn-cpw1', [], {'GP100_GDN_CPW': '1'}),
    ('gp100-state-disabled', [], {'GGML_CUDA_GP100_STATE_DISABLE': '1'}),
    ('production-default-repeat', [], {}),
]

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reps', type=int, default=2)
    p.add_argument('--select', nargs='+')
    a = p.parse_args()
    bench.require_guard()
    if not 1 <= a.reps <= 3:
        raise ValueError('Control repetitions must be 1..3')
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / 'config-controls-harness.py').write_bytes(Path(__file__).read_bytes())
    protocol, _, _ = bench.load_protocol(a.out)
    a.candidate = bench.PRODUCTION
    a.port = 18994
    a.bf16_head = False
    a.near_capacity = False
    records = []
    selected = [(name, options, env) for name, options, env in CONTROLS if not a.select or name in a.select]
    if a.select and set(a.select) != {name for name, _, _ in selected}:
        raise ValueError('Unknown configuration name')
    bench.write(a.out / 'control-plan.json', {'controls': selected, 'reps': a.reps,
        'model': bench.MODEL, 'context': 131072, 'parallel': 2,
        'scope': 'Original production binary only; lower-precision cache is a nonpromoted control, not an accepted replacement.'})
    for index, (name, options, env) in enumerate(selected):
        record = {'control': name, 'index': index, 'options': options, 'environment': env}
        try:
            mode = 'large' if name in ('attention-large-default', 'flash-upstream') else 'tune'
            record['mode'] = mode
            bench.run_one(a, protocol, 'baseline', index, mode, 0, options, env)
            record['completed'] = True
        except Exception as exc:
            record.update(completed=False, error=repr(exc), traceback=traceback.format_exc())
            if bench.clients():
                records.append(record)
                bench.write(a.out / 'control-results.json', records)
                raise RuntimeError('A failed control left a primary GPU client') from exc
        records.append(record)
        bench.write(a.out / 'control-results.json', records)
    bench.write(a.out / 'complete.json', {'ok': True, 'controls_executed': len(records),
                'successful': sum(r['completed'] for r in records),
                'note': 'Unsupported configurations remain recorded failures; completion does not assert they are valid.'})

if __name__ == '__main__':
    def interrupted(_signum, _frame):
        raise KeyboardInterrupt('Control session interrupted; private-server cleanup follows')
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    main()
