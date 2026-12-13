# Queued cancellation supervision failure

This session is incomplete and was manually recovered. It is not an automatic-recovery pass or a completed state/capacity qualification.

The systemd unit was launched at16:58:34 EST. Cancellation began at17:01:59 while the guard was waiting for the shared lease. The unit's outer andrew-workload process was the systemd MainPID; terminating that wrapper did not stop its guard child. The guard subsequently acquired the lease and stopped the primary service at17:02:08. ExecStopPost could not acquire the same lease held by the still-running guard and reported failure at17:02:59. Systemd then killed the remaining guard, benchmark and private-server processes. The primary service was left inactive.

Root invoked the existing manual recovery path. The terminal receipt records service_restored=true, recovery_verified=true, needs_recovery=false and recovery_errors=[], with recovery verified at Unix1797199465.2755084 (2026-12-13 17:04:25.275508 EST). The after-state records primary PID4113131, unchanged executable/configuration/library identity, unchanged protected processes and a passed two-turn native conversation. The benchmark has no successful completion receipt or benchmark exit code.

The journal is preserved in incident-journal.txt. The before/after/recovery/functional records remain in the original private session and selected metadata is packaged separately. A baseline private qualification had begun and wrote partial measurements; those observations do not complete qualification. Opaque native snapshots and the private qualification state binary remain outside the repository.

This incident requires a supervision correction and an actual fault/recovery test before treating automatic recovery as qualified. The engine's numerical benchmarks do not establish that recovery property. Root is correcting the launcher/guard; this record does not modify them or claim the correction is already verified.
