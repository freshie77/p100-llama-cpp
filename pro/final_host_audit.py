#!/usr/bin/env python3
"""Read-only final host audit, without interrupting or querying conversation history."""
import argparse
import datetime
import fcntl
import json
from pathlib import Path
import subprocess
import session_guard as guard

BASE = Path(__file__).resolve().parents[2]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--initial-session', required=True, type=Path)
    parser.add_argument('--last-session', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    output = args.out.resolve()
    if not output.is_relative_to(BASE.resolve()) or output.is_relative_to((BASE / 'src').resolve()):
        raise ValueError('Audit output must remain in experiment storage outside the source tree')
    if output.exists():
        raise FileExistsError(output)
    initial = json.loads((args.initial_session / 'state.json').read_text())['before']
    last = json.loads((args.last_session / 'state.json').read_text())
    with open('/run/lock/andrew-qwen35-9b-p100-0400.lock', 'r') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current = guard.live_snapshot(require_idle=False)
        comparisons = {key: current[key] == initial[key] for key in (
            'command', 'environment', 'config_sha256', 'exe_sha256',
            'mapped_engine_libraries_sha256')}
        protected_errors = guard.protected_errors(initial)
        file_errors = guard.validate_files(initial)
        active = subprocess.check_output([
            'systemctl', 'list-units', '--state=active,activating,deactivating',
            '--plain', '--no-legend', 'andrew-pro-bench-*'], text=True).strip()
        pending = []
        for state_file in sorted((BASE / 'sessions').glob('*/state.json')):
            state = json.loads(state_file.read_text())
            if state.get('needs_recovery') or not state.get('recovery_verified', False):
                pending.append(str(state_file.parent))
        functional = args.last_session / 'functional-check.json'
        result = {
            'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'scope': 'Read-only final audit under shared lock; no service stop or new inference',
            'initial_session': str(args.initial_session.resolve()),
            'last_session': str(args.last_session.resolve()),
            'production_service': {key: current['service'][key] for key in ('MainPID', 'ActiveState', 'SubState')},
            'production_process': current['process'],
            'original_executable_sha256': current['exe_sha256'],
            'same_as_initial': comparisons,
            'protected_process_errors': protected_errors,
            'file_validation_errors': file_errors,
            'protected_process_ids': sorted(initial['protected_processes']),
            'gpu_clients': current['gpu_clients'],
            'active_experiment_units': active.splitlines() if active else [],
            'unverified_sessions': pending,
            'last_recovery_verified': last.get('recovery_verified', False),
            'last_recovery_errors': last.get('recovery_errors', []),
            'last_functional_receipt_sha256': guard.digest(functional),
            'current_slots': current['slots'],
            'lock_observation': 'Exclusively held for this read-only audit and released on exit',
        }
        result['ok'] = all(comparisons.values()) and not protected_errors and not file_errors and not active and not pending and result['last_recovery_verified'] and not result['last_recovery_errors']
        output.parent.mkdir(parents=True, exist_ok=True)
        guard.atomic(output, result)
    print(json.dumps({'ok': result['ok'], 'production_service': result['production_service'],
                      'same_as_initial': comparisons, 'protected_process_errors': protected_errors,
                      'unverified_sessions': pending, 'receipt': str(output)}, indent=2))
    if not result['ok']:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
