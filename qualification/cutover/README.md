# Guarded combined-engine cutover

Deploy the existing combined candidate only after original-engine conversation
has been repaired and verified. This procedure does not build or tune it.

From the engine checkout, use a supervised Remote Commander process:

    bash qualification/cutover/deploy.sh --run-id combined-live-20261215-01

Every attempt requires a new lowercase alphanumeric/hyphen ID and creates
qualification/cutover/runs/<run-id>/. Existing attempt logs remain intact.
The run captures original service/process/native state, verifies candidate
hashes, and freezes helper scripts and configs. Original binaries, model,
existing drop-ins, Memory3 and archives are not overwritten.

The guard requires all five target services active, original DMP/conversation
readiness, native slots idle, no broker ordinary/unresolved request, and absent
candidate drop-ins. It owns the shared primary GPU lock. It restarts only the
three callers (andrew.service, andrew-runtime-dmp.service, andrew-conversation.service),
broker and primary native engine. Secondary inference, Whisper, RCS, audio and
Memory3 RAM bank process identities must remain unchanged.

Callers stop first; the broker exits gracefully before native replacement.
Native checks require the original GPU/model, two 64K slots, vision, zero
serialized checkpoints, native capabilities, scheduler, manifest revision and
live 1000 ms adaptive budget. Existing broker integrity verification is retained.

Readiness uses 8768/health plus authenticated dmp.status and
conversation.probe operation=status, allowing 360 seconds. 8766/health checks
only the separate participant frontend. No huge DMP /status projection is read.
Three real attributed Dave engineering turns must complete with a canonical
reply bound to the exact message and turn: a fresh phrase, recall without
repeating that phrase, and arithmetic. No fabricated history is injected.
Native cache reuse, sister preparation, compaction and foreground priority are
subsequent required integration checks performed by the deployment owner.

## Independent recovery

Before service mutations, andrew-combined-guard-<run-id>.timer starts an
independent systemd watchdog every 15 seconds. The watchdog survives controller
termination, checks PID and kernel start time, and acquires the shared lock
before recovery. The default deadline is 1800 seconds; at expiry it signals
the controller to recover gracefully.

Recovery removes only overlays matching this run's hashes, restores the
original engine/services, and verifies conversation smoke. RESTORATION_APPLIED.json
is written before smoke; failed smoke then retries readiness without repeating
all service restarts.

The timer is disarmed after COMMITTED.json (candidate smoke verified),
ROLLED_BACK.json (original smoke verified), or proof no mutation started.
Incomplete recovery keeps the timer armed. Completed markers block stale rollback.

Observe:

    systemctl status andrew-combined-guard-<run-id>.timer --no-pager
    tail -n 30 qualification/cutover/runs/<run-id>/events.jsonl
    tail -n 30 qualification/cutover/runs/<run-id>/watchdog.log

After the controller exits, explicit recovery uses the frozen script:

    /home/j/.local/share/uv/python/cpython-3.11.15-linux-x86_64-gnu/bin/python3 \
      qualification/cutover/runs/<run-id>/guarded_cutover.py rollback \
      --run-dir qualification/cutover/runs/<run-id>

Do not manually stop the timer during unverified deployment/recovery. A normal
supervised controller stop invokes recovery while retaining the fallback.

before.json records original state and nonsecret process bindings.
events.jsonl is append-only. Credentials are used only in memory from the
effective current Runtime DMP process or the existing Dave engineering grant,
never persisted or printed. Guard
errors use bounded safe codes, not raw exception or model text.

If service restoration has already completed but an old frozen checker is
proven defective, the corrected guard provides `verify-restoration --run-dir`.
It verifies original frozen hashes, restored binaries, all service bindings and
protected processes under both locks. It writes separate supplemental evidence,
performs actual participant turns, and only then completes ROLLED_BACK and
disarms the watchdog. It does not restart services or edit frozen evidence.

Syntax checks and mocked guard tests perform no deployment, restart or inference.
