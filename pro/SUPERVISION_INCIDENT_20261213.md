# Benchmark cancellation and recovery incident

## Original failure and manual recovery

A PRO-initiated cancellation of the queued `20261213T215834Z-state-capacity-qualification` session exposed a supervisor defect. The cancellation was requested to apply an optional-capability compatibility fix before final qualification. It was not an owner cancellation of the project.

The transient unit had `/usr/local/bin/andrew-workload` as its systemd main process, with the Python recovery guard below that wrapper. Under `KillMode=mixed`, the stop request at 17:01:59 EST on December 13 terminated the wrapper without signalling the waiting guard. The guard subsequently acquired the shared host lock and stopped the primary service at 17:02:08–09. `ExecStopPost` could not acquire the lock still held by that guard. Its 60-second wait expired at 17:02:59; systemd then killed the remaining guard and benchmark processes. This left the original primary service inactive. Earlier normal-completion and child-error recovery checks did not cover this wrapper-termination ordering.

The tool call reporting the stop returned an error, but journal and service inspection proved that the stop transaction had run. No second blind stop was issued. A fresh explicit invocation of the existing `session_guard.py recover` acquired the now-free shared lock, confirmed that the owned benchmark processes were gone, started the original primary service, verified its executable/configuration/library fingerprints and protected processes, and passed the two-turn native conversational check. Its recovery receipt records `service_restored=true`, `recovery_verified=true`, and an empty error list. Recovery verified at 17:04:25 EST. The restored primary PID was 4113131; the four protected secondary-GPU PIDs remained 2401, 3645519, 555640 and 3458307. No production files or service definitions were edited.

The original qualification session remains **partial with manual recovery**. The later successful correction tests do not turn it into an automatic-recovery pass or completed state/capacity qualification. [Preserved incident and journal](results/partial/20261213T215834Z-state-capacity-qualification/INCIDENT.md), [explicit evidence classification](results/partial/20261213T215834Z-state-capacity-qualification/evidence-manifest.json).

## Supervisor correction

Python `session_guard.py` is now systemd's direct main process. The workload wrapper runs inside the guard-owned benchmark child group, preserving workspace/resource checks while ensuring stop signals reach the guard. Recovery checks for absent or already-completed session state before waiting on the shared lock, and rechecks state after acquisition.

The existing signal handler, bounded child cleanup, durable recovery intent, primary-only restart, configuration/provenance verification and actual conversational check remain in use. The shared lock is never unlinked, and secondary/audio services remain outside the benchmark unit. This corrects the observed process-ownership ordering without modifying the production service definition.

## Live correction checks

Both controlled checks passed. They are supervisor proofs, separate from the actual GPU performance benchmarks.

| Controlled condition | Observed result | Evidence |
| --- | --- | --- |
| Direct guard main process receives SIGKILL after the primary has stopped | Systemd killed the guard and its private child group. `ExecStopPost` automatically restarted the original primary and completed identity/protected-process and native two-turn SSE verification. No recovery errors. | [SIGKILL proof](results/supervision/20261213T221032Z-supervisor-sigkill/evidence-manifest.json) |
| Guard cancelled while a separate process holds the shared GPU lock | The waiting guard stopped before acquiring the lease. No session state appeared after lock release. Production PID 4139510 remained active and unchanged. | [Queued-cancellation proof](results/supervision/20261213T221300Z-supervisor-queued-cancel/evidence-manifest.json) |

### Direct-guard SIGKILL

Session `20261213T221032Z-supervisor-sigkill` started at 17:10:32 EST. After recording the original service state, the guard stopped the primary at 17:10:36 and ran a bounded, non-GPU hold probe. The direct main process was Python guard PID 4138198, matching the recorded process start identity. The injected SIGKILL was recorded at 17:10:59. Systemd also killed private child processes 4138413 and 4138443.

The unit's automatic `ExecStopPost` recovery process was PID 4139461, started at 17:10:59 and exited with status 0 at 17:11:08. Its journal records the original primary restart at 17:11:00 and verified restoration at 17:11:08. The final unit status is `Result=signal`, `ExecMainStatus=9`, `MainPID=0`, as expected for the deliberately injected signal; this failed unit status does not indicate failed recovery.

The restored original service performed real native inference on the primary P100: both streamed turns completed and matched the synthetic fixture, `copper lantern` followed by `copper lantern 42`. The published receipt retains fixture comparisons, output hashes, counts and timings, not raw generated content. The before/after metadata also confirms the original executable/configuration/library identity and protected processes. [Systemd properties](results/supervision/20261213T221032Z-supervisor-sigkill/unit-status.json), [filtered lifecycle journal](results/supervision/20261213T221032Z-supervisor-sigkill/supervisor-lifecycle.txt), [functional receipt](results/supervision/20261213T221032Z-supervisor-sigkill/functional-check.json).

### Cancellation while queued

A separate bounded process acquired the same shared host lock at 17:12:56 EST for 40 seconds without acting on production. The queued unit's main process was directly `session_guard.py`, PID 4145980. Cancellation was requested at 17:13:09, while the lock was still held and before any session state existed. The lock was released at 17:13:36; verification at 17:14:16 confirmed that no session state had appeared.

Production service PID 4139510 was active/running both before and after the test. The queued test unit ended with `MainPID=0` and `Result=exit-code`; its unsuccessful run status is expected because cancellation prevented the intended benchmark from starting. There was no primary interruption to recover from. This directly exercises the ordering that caused the original incident. [Cancellation receipt](results/supervision/20261213T221300Z-supervisor-queued-cancel/cancel-request.json), [verification receipt](results/supervision/20261213T221300Z-supervisor-queued-cancel/verification.json).

## Evidence scope

The [supervision collector](collect_supervision.py) publishes only selected process/service identities, lifecycle timing, source hashes and sanitized synthetic recovery checks. The two tests have `test_passed=true` and `performance_benchmark=false` in a separate [supervision catalogue](results/supervision/index.json). Opaque snapshots and raw private/native state are excluded.

These checks demonstrate correction of the observed queued-cancellation failure and recovery after an uncatchable guard termination. They do not prove every possible hardware, kernel or filesystem failure is recoverable. Original warmed native caches remain outside automatic restoration, for the native admission/restore race documented in the [engineering report](REPORT.md). The original incident and its manual recovery remain part of the permanent evidence record.
