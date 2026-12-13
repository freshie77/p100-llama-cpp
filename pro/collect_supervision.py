#!/usr/bin/env python3
"""Package bounded supervisor fault proofs, separately from performance sessions.

Read-only analysis: no signal, GPU, inference, lock, or service action is taken.
Only explicit metadata fields are published; generated conversation text and
opaque native state stay private. Existing package bytes are immutable.
"""
import argparse
import json
from pathlib import Path
import re

from collect_results import (
    BASE, DESTINATION, SESSIONS, checked_read, encoded, functional_receipt,
    read_json, select_host_metadata, sha,
)

PROOF_ROOT = DESTINATION / 'supervision'
PRIMARY = 'andrew-qwen35-9b-only.service'
NAME_PATTERN = r'\d{8}T\d{6}Z-[a-z0-9-]+'
PROBE_FIELDS = {
    'bounded_hold_seconds', 'child_pid', 'gpu_work', 'guard_pid',
    'process_group', 'purpose', 'ready_unix',
}


def selected(data, fields):
    return {key: data[key] for key in fields if key in data}


def service_fields(raw):
    return {key: value for key, value in
            (line.split('=', 1) for line in raw.splitlines() if '=' in line)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Evidence:
    def __init__(self, source, name, kind):
        self.source = source.resolve()
        self.target = PROOF_ROOT / name
        self.name = name
        self.kind = kind
        self.pending = {}
        self.files = {}

    def add(self, relative, data, original, transformation):
        source_data = checked_read(original, self.source)
        path = self.target / relative
        if path.exists() and path.read_bytes() != data:
            raise ValueError('Previously packaged proof differs: ' + str(path))
        self.pending[relative] = data
        self.files[relative] = {
            'bytes': len(data), 'sha256': sha(data),
            'source': str(original.relative_to(self.source)),
            'source_sha256': sha(source_data), 'transformation': transformation,
        }

    def add_json(self, relative, data, original, transformation):
        self.add(relative, encoded(data), original, transformation)

    def finish(self, outcome, dry_run):
        manifest = {
            'schema': 'pro.supervision-evidence.v1',
            'name': self.name, 'kind': self.kind, 'test_passed': True,
            'performance_benchmark': False, 'outcome': outcome,
            'files': self.files,
            'exclusions': [
                'Raw generated conversation text, opaque snapshots and native state',
                'All unlisted source files and private conversational payloads',
            ],
        }
        manifest_bytes = encoded(manifest)
        manifest_path = self.target / 'evidence-manifest.json'
        if manifest_path.exists() and manifest_path.read_bytes() != manifest_bytes:
            raise ValueError('Existing proof manifest differs: use a new version')
        if not dry_run:
            # Check every artifact and the final manifest before any write.
            self.target.mkdir(parents=True, exist_ok=True)
            for relative, data in self.pending.items():
                path = self.target / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    path.write_bytes(data)
            if not manifest_path.exists():
                manifest_path.write_bytes(manifest_bytes)
        return {
            'path': self.name, 'kind': self.kind, 'test_passed': True,
            'performance_benchmark': False, 'files': len(self.files),
            'bytes': sum(row['bytes'] for row in self.files.values()),
            'manifest_sha256': sha(manifest_bytes),
        }


def sigkill_proof(name, dry_run):
    require(re.fullmatch(NAME_PATTERN, name), 'Invalid session name')
    source = SESSIONS / name
    state = read_json(source / 'state.json')
    recovery = read_json(source / 'recovery.json')
    functional = functional_receipt(read_json(source / 'functional-check.json'))
    fault = read_json(source / 'fault-request.json')
    ready = read_json(source / 'results/ready.json')
    status_raw = (source / 'supervisor-unit-status.txt').read_text()
    status = service_fields(status_raw)
    require(not state.get('needs_recovery') and state.get('service_restored')
            and state.get('recovery_verified'), 'Recovery is not terminal/verified')
    require(recovery.get('verified') and recovery.get('service_restored')
            and recovery.get('errors') == [], 'Recovery has errors')
    require(functional.get('passed') and all(
        functional.get(turn, {}).get('matched_expected_fixture')
        and functional[turn].get('sse_done') for turn in ('first', 'second')),
        'Both synthetic conversation streams must match and complete')
    guard = state.get('guard', {})
    require(fault.get('signal') == 'SIGKILL'
            and fault.get('direct_main_pid') == guard.get('pid')
            and fault.get('guard_identity', {}).get('start_ticks') == guard.get('start_ticks')
            and ready.get('guard_pid') == guard.get('pid')
            and ready.get('gpu_work') is False,
            'Fault did not target the directly supervised guard')
    require(status.get('Id') == fault.get('unit') and status.get('Result') == 'signal'
            and status.get('ExecMainCode') == '2' and status.get('ExecMainStatus') == '9'
            and status.get('MainPID') == '0' and status.get('KillMode') == 'mixed',
            'Unexpected final systemd fault status')
    post = status.get('ExecStopPost', '')
    require('session_guard.py recover --session ' + str(source) in post
            and 'code=exited ; status=0' in post,
            'Successful automatic ExecStopPost recovery is not recorded')

    proof = Evidence(source, name, 'direct-guard-sigkill')
    for name2 in ('before.json', 'after.json'):
        proof.add_json('host-' + name2, select_host_metadata(read_json(source / name2)),
                       source / name2, 'Host identity/configuration/resources only')
    proof.add_json('recovery.json', selected(recovery, {
        'cache_restoration', 'errors', 'service_restored', 'verified'}),
        source / 'recovery.json', 'Explicit recovery metadata fields')
    proof.add_json('functional-check.json', functional, source / 'functional-check.json',
                   'Expected synthetic fixture and content hashes/counts; no generated text')
    receipt = selected(state, {
        'needs_recovery', 'service_restored', 'recovery_verified', 'cache_restoration',
        'started_at_unix', 'stop_requested_at_unix', 'recovered_at_unix', 'recovery_errors'})
    receipt.update(recovery_mode='automatic_exec_stop_post', performance_benchmark=False)
    proof.add_json('session-receipt.json', receipt, source / 'state.json',
                   'Recovery timing/status only; all snapshots and raw state omitted')
    fault_public = selected(fault, {
        'signal', 'unit', 'direct_main_pid', 'requested_unix',
        'guard_sha256', 'launcher_sha256'})
    fault_public['guard_identity'] = selected(fault.get('guard_identity', {}),
        {'exe', 'pgrp', 'pid', 'start_ticks', 'state'})
    fault_public['probe'] = selected(fault.get('probe', {}), PROBE_FIELDS)
    proof.add_json('fault-request.json', fault_public, source / 'fault-request.json',
                   'Signal, process identity, source hashes and bounded synthetic probe metadata')
    proof.add_json('probe-ready.json', selected(ready, PROBE_FIELDS), source / 'results/ready.json',
                   'Bounded hold/probe process metadata only')
    proof.add_json('unit-status.json', selected(status, {
        'Id', 'MainPID', 'ActiveState', 'SubState', 'Result',
        'ExecMainCode', 'ExecMainStatus', 'ExecStopPost', 'KillMode'}),
        source / 'supervisor-unit-status.txt', 'Selected systemd lifecycle properties')
    journal = (source / 'supervisor-journal.txt').read_text()
    lifecycle = []
    for line in journal.splitlines():
        if (' systemd[1]: ' in line and
            any(term in line for term in (
                'Sent signal SIGKILL to main process', 'Main process exited, code=killed',
                'Killing process ', "Failed with result 'signal'"))):
            lifecycle.append(line)
        elif 'COMMAND=/usr/bin/systemctl ' in line and (
            line.endswith('stop ' + PRIMARY) or line.endswith('start ' + PRIMARY)):
            lifecycle.append(line)
        elif re.search(r'python3\[\d+\]: \{"service_restored": true, "verified": true\}$', line):
            lifecycle.append(line)
    require(any('Sent signal SIGKILL' in line for line in lifecycle)
            and any('systemctl start ' + PRIMARY in line for line in lifecycle)
            and any('"service_restored": true' in line for line in lifecycle),
            'Fault/restart/verification lifecycle evidence is incomplete')
    proof.add('supervisor-lifecycle.txt', ('\n'.join(lifecycle) + '\n').encode(),
              source / 'supervisor-journal.txt',
              'Only signal, process cleanup, primary stop/start and verified-recovery lifecycle lines')
    return name, proof.finish({
        'automatic_recovery_verified': True, 'synthetic_two_turn_sse_passed': True,
        'systemd_result': 'signal', 'expected_signal': 'SIGKILL',
        'note': 'The failed unit result is expected for the injected main-process kill.',
    }, dry_run)


def queued_proof(directory, dry_run):
    require(re.fullmatch(r'[a-z0-9-]+', directory), 'Invalid proof directory name')
    source = BASE / 'private' / directory
    verified = read_json(source / 'verified.json')
    request = read_json(source / 'cancel-request.json')
    ready = read_json(source / 'ready.json')
    released = read_json(source / 'released.json')
    before = service_fields(verified.get('production_service_before', ''))
    after = service_fields(verified.get('production_service_after', ''))
    require(verified.get('ok') and verified.get('no_session_state_after_lock_release')
            and request.get('no_session_state'), 'Queued cancellation did not pass')
    require(before == after and before.get('ActiveState') == 'active'
            and before.get('SubState') == 'running' and int(before.get('MainPID', 0)) > 0,
            'Original active production process changed')
    require(ready.get('production_action') is False
            and service_fields(ready.get('before_service', '')) == before,
            'Lock-holder proof altered production or has a different baseline')
    require(ready['start_unix'] <= request['request_unix'] < released['released_unix']
            <= verified['verified_unix'], 'Cancellation/release/verification ordering is invalid')
    command = request.get('command', [])
    require(len(command) > 2 and Path(command[1]).name == 'session_guard.py'
            and command[2] == 'run' and '--session' in command,
            'Direct guard launch is not identified')
    session = Path(command[command.index('--session') + 1])
    name = session.name
    require(re.fullmatch(NAME_PATTERN, name) and session.parent.resolve() == SESSIONS.resolve(),
            'Unexpected queued session path')
    require(not (session / 'state.json').exists(), 'Cancelled queued guard later created state')
    require(request.get('unit') == verified.get('unit'), 'Unit identities differ')
    proof = Evidence(source, name, 'cancel-while-waiting-for-shared-lock')
    proof.add_json('verification.json', {
        'ok': True, 'unit': verified['unit'],
        'unit_status': selected(service_fields(verified['unit_status']),
                                {'MainPID', 'Result', 'ActiveState', 'SubState'}),
        'production_service_before': before, 'production_service_after': after,
        'no_session_state_after_lock_release': True,
        'verified_unix': verified['verified_unix'],
    }, source / 'verified.json', 'Status/process/timing metadata only')
    proof.add_json('cancel-request.json', {
        **selected(request, {'unit', 'main_pid', 'request_unix', 'no_session_state', 'lock_holder'}),
        'guard_command_sha256': sha(encoded(command)),
        'direct_main_script': 'session_guard.py', 'session': name,
    }, source / 'cancel-request.json',
        'Cancellation/process metadata; original command represented by hash')
    proof.add_json('lock-ready.json', {
        **selected(ready, {'pid', 'hold_seconds', 'start_unix', 'production_action'}),
        'before_service': service_fields(ready['before_service']),
    }, source / 'ready.json', 'Bounded lock-holder timing/process metadata')
    proof.add_json('lock-released.json', selected(released, {'released_unix'}),
                   source / 'released.json', 'Lock-release timestamp only')
    return name, proof.finish({
        'queued_guard_cancelled_without_acquiring_lease': True,
        'original_production_pid_preserved': int(before['MainPID']),
        'original_production_service_active': True,
        'no_session_state_after_lock_release': True,
        'note': 'No production stop or inference was needed for this queued-lock test.',
    }, dry_run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sigkill')
    parser.add_argument('--queued-cancel')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if not args.sigkill and not args.queued_cancel:
        parser.error('Select a SIGKILL session and/or queued-cancellation receipt directory')
    entries = []
    if args.sigkill:
        entries.append(sigkill_proof(args.sigkill, args.dry_run))
    if args.queued_cancel:
        entries.append(queued_proof(args.queued_cancel, args.dry_run))
    if not args.dry_run:
        index_path = PROOF_ROOT / 'index.json'
        index = read_json(index_path) if index_path.exists() else {
            'schema': 'pro.supervision-index.v1', 'proofs': {}}
        for name, entry in entries:
            index['proofs'][name] = entry
        index_path.write_bytes(encoded(index))
    print(json.dumps({'dry_run': args.dry_run, 'proofs': dict(entries)}, indent=2))


if __name__ == '__main__':
    main()
