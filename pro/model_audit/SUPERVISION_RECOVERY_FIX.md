# Benchmark cancellation supervision correction

## Observed failure

The cancelled session was 20261213T215834Z-state-capacity-qualification, unit andrew-pro-bench-state-capacity-qualification-20261213t215834z.service.

Its systemd journal establishes this sequence on 2026-12-13, America/New_York:

| Time | Observed event |
|---|---|
| 16:58:34 | The unit started with andrew-workload as its outer ExecStart/MainPID. The Python guard was its child. |
| 17:01:59 | systemd began stopping that unit. KillMode=mixed sent the initial termination to the wrapper. |
| 17:02:08 | The still-running guard acquired the lease and requested primary-service stop after cancellation had begun. |
| 17:02:59 | ExecStopPost recovery gave up waiting for the guard-owned lock. |
| 17:02:59-17:03:00 | systemd killed the surviving guard and benchmark processes and finished the failed stop. |

The automatic recovery control process ran while the surviving guard still held the lease. The parent later performed recovery and verified the original service. This document does not alter the failed session's files or claim that its original automatic recovery passed.

## Source correction

pro/run_session.py now launches the Python guard directly as systemd MainPID:

    /usr/bin/python3 pro/session_guard.py run ... -- \
      /usr/local/bin/andrew-workload /usr/bin/python3 BENCHMARK_RUNNER ...

The workload wrapper remains mandatory for the substantial benchmark job, but it now runs inside the guard-owned, separately created child process group. The guard's existing start_new_session=True, close_fds=True, PRO_BENCH_SESSION and PRO_BENCH_GUARD_PID handling applies to the wrapper and its payload.

The installed andrew-workload script copies the inherited environment and calls subprocess.run without creating a separate session or group. Thus wrapper and payload retain both ownership markers and the same group. Group cleanup remains restricted to matching session markers.

KillMode=mixed, TimeoutStopSec=600, RuntimeMaxSec and ExecStopPost are retained. An ordinary stop now signals the lock-owning guard itself; a queued guard exits before admission, while an active guard enters its existing cleanup/recovery finally block.

pro/session_guard.py now checks this session's recovery state before opening or waiting for the global flock:

- Missing state means the queued session did not reach its protected session phase; recovery returns without touching another lease.
- A valid state with no pending recovery returns without taking the lock.
- Identity mismatch and a still-live guard with pending recovery are rejected before lock contention.
- A real pending recovery acquires the shared lock and then rereads the state. It does not act on a preflight copy that could have become stale while waiting.

The pending-recovery journal is still durably written before requesting service stop. The existing production provenance, protected-process, exclusive-GPU, restoration and conversational checks are unchanged. No native-cache restoration or engine change is introduced.

## Verification performed without production actions

The existing test_session_guard.py suite passed all 12 tests after this correction.

New test_session_supervision.py passed 11 tests:

1. Direct guard MainPID and workload-wrapper placement in the dry-run unit contract.
2. Missing-state recovery returns before opening the lock.
3. Completed-state recovery returns before opening the lock.
4. Live-guard refusal before opening the lock.
5. Session-identity mismatch refusal before opening the lock.
6. Recovery rereads state after lock acquisition.
7. Real CPU-only queued guard receives SIGTERM, exits and never admits after lock release.
8. Real CPU-only queued guard receives SIGKILL; recovery has no pending state and does not contend on the held private lock.
9. Real CPU-only guard receives SIGTERM after its pending-stop journal; its recovery finally path executes.
10. Real CPU-only guard receives SIGKILL after the pending-stop journal; a separately invoked recovery reads the durable state under the released private lock.
11. The exact installed workload-wrapper source passes the process group and both ownership markers to a harmless child.

For the installed-wrapper test, storage checking, du, disposable-directory allocation and removal are intercepted and restricted to private test files. The payload only prints its process group and markers. Other cancellation tests replace all host service, HTTP and GPU operations with mocks or explicit forbidden-operation failures. No systemd unit, production service, native HTTP endpoint, GPU command or model was used.

The new cancellation suite completed in 1.174 seconds; the existing suite in 0.165 seconds. Python syntax and git diff checks passed.

## Live acceptance still required

These tests establish the launcher and signal/state contracts; they are not a substitute for the parent's controlled actual systemd fault-injection lease.

Acceptance must inspect recovery_verified and the conversational receipt. The existing guard records service_restored=true and clears needs_recovery immediately after health is restored, before its remaining provenance/conversation verification. A hard kill during that later verification can leave the service running with verification unfinished; that state must not be reported as fully verified merely because no service recovery is pending. This correction preserves that distinction.
