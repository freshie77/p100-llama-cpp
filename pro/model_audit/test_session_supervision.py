#!/usr/bin/env python3
"""Cancellation contracts using only private files and harmless CPU children.

No test calls systemd, production HTTP, nvidia-smi, storage checks, or a model.
Installed andrew-workload is exercised with its external operations intercepted.
"""
import contextlib
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

PRO = Path(__file__).resolve().parents[1]
BASE = PRO.parents[1]
PRIVATE = BASE / "private"
GUARD_PATH = PRO / "session_guard.py"

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

g = load("supervision_guard", GUARD_PATH)
launcher = load("supervision_launcher", PRO / "run_session.py")

class SupervisionTests(unittest.TestCase):
    def temporary(self):
        PRIVATE.mkdir(exist_ok=True)
        return tempfile.TemporaryDirectory(prefix="supervision-test-", dir=PRIVATE)

    def invoke_recovery(self, base, session, lock, recovered=None):
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(g, "BASE", base))
            stack.enter_context(mock.patch.object(g, "LOCK", lock))
            stack.enter_context(mock.patch.object(g.signal, "signal"))
            stack.enter_context(mock.patch.object(g.os, "umask"))
            stack.enter_context(mock.patch.object(sys, "argv", ["guard", "recover", "--session", str(session)]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            if recovered is not None:
                stack.enter_context(mock.patch.object(g, "recover_locked", side_effect=recovered))
            return g.main()

    def state(self, session, lock, pending=False, guard=None):
        session.mkdir()
        state = {"session": str(session), "lock": str(lock), "needs_recovery": pending}
        if guard is not None:
            state["guard"] = guard
        g.atomic(session / "state.json", state)
        return state

    def test_launcher_main_pid_is_guard_wrapper_is_its_child(self):
        with mock.patch.object(sys, "argv", ["run_session", "--label", "contract-test", "--timeout", "120", "--dry-run"]), \
             mock.patch.object(launcher.subprocess, "run", side_effect=AssertionError("dry run executed a command")), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            launcher.main()
        record = json.loads(output.getvalue())
        command = record["command"]
        start = command.index("/usr/bin/systemd-run") + 1
        executable = next(value for value in command[start:] if not value.startswith("-"))
        self.assertEqual(executable, "/usr/bin/python3")
        index = command.index(executable)
        self.assertEqual(command[index + 1], str(PRO / "session_guard.py"))
        divider = command.index("--", index)
        self.assertEqual(command[divider + 1:divider + 3], ["/usr/local/bin/andrew-workload", "/usr/bin/python3"])
        self.assertEqual(command.count("/usr/local/bin/andrew-workload"), 1)
        self.assertIn("--property=KillMode=mixed", command)
        self.assertIn("--property=TimeoutStopSec=600", command)
        self.assertTrue(any(value.startswith("--property=ExecStopPost=/usr/bin/python3 ") for value in command))
        self.assertEqual(record["supervision"]["main_pid"], "session_guard.py")

    def test_absent_recovery_skips_before_opening_lock(self):
        with self.temporary() as directory:
            base = Path(directory)
            with mock.patch.object(g, "open", side_effect=AssertionError("opened lock"), create=True), \
                 mock.patch.object(g, "recover_locked", side_effect=AssertionError("recovered absent state")):
                self.assertEqual(self.invoke_recovery(base, base / "absent", base / "lock"), 0)

    def test_completed_recovery_skips_before_opening_lock(self):
        with self.temporary() as directory:
            base = Path(directory)
            session, lock = base / "closed", base / "lock"
            self.state(session, lock)
            with mock.patch.object(g, "open", side_effect=AssertionError("opened lock"), create=True), \
                 mock.patch.object(g, "recover_locked", side_effect=AssertionError("recovered completed state")):
                self.assertEqual(self.invoke_recovery(base, session, lock), 0)

    def test_live_guard_rejected_before_opening_lock(self):
        with self.temporary() as directory:
            base = Path(directory)
            session, lock = base / "live", base / "lock"
            self.state(session, lock, True, g.process(os.getpid()))
            with mock.patch.object(g, "open", side_effect=AssertionError("opened lock"), create=True):
                with self.assertRaisesRegex(RuntimeError, "still alive"):
                    self.invoke_recovery(base, session, lock)

    def test_identity_mismatch_rejected_before_opening_lock(self):
        with self.temporary() as directory:
            base = Path(directory)
            session, lock = base / "invalid", base / "lock"
            state = self.state(session, lock)
            state["session"] = str(base / "different")
            g.atomic(session / "state.json", state)
            with mock.patch.object(g, "open", side_effect=AssertionError("opened lock"), create=True):
                with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
                    self.invoke_recovery(base, session, lock)

    def test_recovery_rereads_state_after_acquiring_lock(self):
        with self.temporary() as directory:
            base = Path(directory)
            session, lock = base / "race", base / "lock"
            state = self.state(session, lock, True)
            real_flock = fcntl.flock
            def acquire_then_complete(fd, operation):
                real_flock(fd, operation)
                state["needs_recovery"] = False
                g.atomic(session / "state.json", state)
            with mock.patch.object(g.fcntl, "flock", side_effect=acquire_then_complete), \
                 mock.patch.object(g, "recover_locked", side_effect=AssertionError("acted on stale state")):
                self.assertEqual(self.invoke_recovery(base, session, lock), 0)

    def child_script(self, base, active=False):
        return """
import importlib.util, json, os
from pathlib import Path
import signal, sys, time
spec=importlib.util.spec_from_file_location("guard_child", %r)
g=importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
base=Path(%r); g.BASE=base; g.LOCK=base/"lock"; session=base/"session"
def forbidden(*a,**k): raise AssertionError("host operation is forbidden in CPU fixture")
g.http=forbidden; g.gpu_clients=forbidden; g.service=forbidden
if %r:
    g.live_snapshot=lambda: {"process": {}, "slots": []}
    g.save_slots=lambda *a: None
    g.same_process=lambda *a: True
    g.slots=lambda: []
    g.validate_files=lambda *a: []
    g.protected_errors=lambda *a: []
    def stop(action):
        assert action=="stop"
        assert json.loads((session/"state.json").read_text())["needs_recovery"]
        (base/"ready").write_text("pending state persisted before simulated stop")
        while True: time.sleep(.05)
    def recover(path,state):
        state.update(needs_recovery=False,service_restored=True,recovery_verified=True)
        g.atomic(path/"state.json",state)
        (base/"recovered").write_text("mock recovery completed")
        return {"verified":True}
    g.service_command=stop; g.recover_locked=recover
else:
    g.service_command=forbidden
    def acquired(*a):
        (base/"acquired").write_text("unexpected admission")
        return 91
    g.run=acquired
    real_flock=g.fcntl.flock
    def tracked(fd,operation):
        try: return real_flock(fd,operation)
        except BlockingIOError:
            (base/"ready").write_text("waiting for private lock")
            raise
    g.fcntl.flock=tracked
sys.argv=["guard","run","--session",str(session),"--lock-timeout","20","--timeout","1","--","/unused"]
try: sys.exit(g.main())
except Exception as exc:
    print(type(exc).__name__, flush=True)
    sys.exit(1)
""" % (str(GUARD_PATH), str(base), active)

    def wait_ready(self, child, base):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if (base / "ready").exists():
                return
            if child.poll() is not None:
                self.fail("CPU guard fixture exited before readiness: " + str(child.returncode))
            time.sleep(.01)
        self.fail("CPU guard fixture did not reach readiness")

    def clean_child(self, child):
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=5)

    def test_sigterm_while_queued_never_admits_after_release(self):
        with self.temporary() as directory:
            base = Path(directory)
            with (base / "lock").open("w") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX)
                child = subprocess.Popen([sys.executable, "-c", self.child_script(base)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
                try:
                    self.wait_ready(child, base)
                    child.send_signal(signal.SIGTERM)
                    child.communicate(timeout=3)
                    self.assertEqual(child.returncode, 1)
                    self.assertFalse((base / "session").exists())
                    self.assertFalse((base / "acquired").exists())
                    with mock.patch.object(g, "open", side_effect=AssertionError("opened held lock"), create=True):
                        self.assertEqual(self.invoke_recovery(base, base / "session", base / "lock"), 0)
                finally:
                    self.clean_child(child)
            self.assertFalse((base / "acquired").exists())

    def test_sigkill_while_queued_has_no_pending_recovery(self):
        with self.temporary() as directory:
            base = Path(directory)
            with (base / "lock").open("w") as owner:
                fcntl.flock(owner, fcntl.LOCK_EX)
                child = subprocess.Popen([sys.executable, "-c", self.child_script(base)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
                try:
                    self.wait_ready(child, base)
                    child.kill()
                    child.communicate(timeout=3)
                    self.assertEqual(child.returncode, -signal.SIGKILL)
                    with mock.patch.object(g, "open", side_effect=AssertionError("opened held lock"), create=True):
                        self.assertEqual(self.invoke_recovery(base, base / "session", base / "lock"), 0)
                finally:
                    self.clean_child(child)

    def test_sigterm_after_pending_stop_runs_guard_finally(self):
        with self.temporary() as directory:
            base = Path(directory)
            child = subprocess.Popen([sys.executable, "-c", self.child_script(base, active=True)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
            try:
                self.wait_ready(child, base)
                child.send_signal(signal.SIGTERM)
                child.communicate(timeout=3)
                self.assertEqual(child.returncode, 1)
                state = json.loads((base / "session/state.json").read_text())
                self.assertTrue(state["service_restored"])
                self.assertTrue(state["recovery_verified"])
                self.assertFalse(state["needs_recovery"])
                self.assertIn("InterruptedError", state["run_error"])
                self.assertTrue((base / "recovered").exists())
            finally:
                self.clean_child(child)

    def test_sigkill_after_pending_stop_is_recoverable_under_released_lock(self):
        with self.temporary() as directory:
            base = Path(directory)
            child = subprocess.Popen([sys.executable, "-c", self.child_script(base, active=True)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
            try:
                self.wait_ready(child, base)
                child.kill()
                child.communicate(timeout=3)
                state = json.loads((base / "session/state.json").read_text())
                self.assertTrue(state["needs_recovery"])
                self.assertFalse((base / "recovered").exists())
                called = []
                def restored(session, fresh):
                    with (base / "lock").open("a+") as probe:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    called.append(True)
                    fresh.update(needs_recovery=False, service_restored=True, recovery_verified=True)
                    g.atomic(session / "state.json", fresh)
                    return {"verified": True}
                self.assertEqual(self.invoke_recovery(base, base / "session", base / "lock", restored), 0)
                self.assertEqual(called, [True])
            finally:
                self.clean_child(child)

    def test_installed_workload_wrapper_preserves_group_and_session_markers(self):
        with self.temporary() as directory:
            base = Path(directory)
            disposable = base / "mock-disposable"
            disposable.mkdir()
            probe = "import os,json; print(json.dumps({'pgrp':os.getpgrp(),'session':os.environ.get('PRO_BENCH_SESSION'),'guard':os.environ.get('PRO_BENCH_GUARD_PID')}))"
            script = """
import os,pathlib,shutil,subprocess,sys,tempfile
wrapper=pathlib.Path("/usr/local/bin/andrew-workload")
owned=pathlib.Path(%r)
real_run=subprocess.run; real_remove=shutil.rmtree
def checked_run(argv,**kwargs):
    if argv==["/usr/local/sbin/andrew-storage","check"]:
        return subprocess.CompletedProcess(argv,0)
    assert argv==sys.argv[1:], "unexpected external command"
    return real_run(argv,**kwargs)
def checked_output(argv,**kwargs):
    assert argv[:2]==["du","-sb"], "unexpected external command"
    return "0 /mock-disposable"
def checked_remove(path,*args,**kwargs):
    assert pathlib.Path(path)==owned
    return real_remove(path,*args,**kwargs)
subprocess.run=checked_run; subprocess.check_output=checked_output
tempfile.mkdtemp=lambda **kwargs:str(owned)
shutil.rmtree=checked_remove
sys.argv=[str(wrapper),sys.executable,"-c",%r]
exec(compile(wrapper.read_text(),str(wrapper),"exec"),{"__name__":"__main__"})
""" % (str(disposable), probe)
            env = dict(os.environ, PRO_BENCH_SESSION=str(base), PRO_BENCH_GUARD_PID=str(os.getpid()),
                       CUDA_VISIBLE_DEVICES="")
            child = subprocess.Popen([sys.executable, "-c", script], env=env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
            try:
                stdout, stderr = child.communicate(timeout=5)
                self.assertEqual(child.returncode, 0, stderr.decode())
                receipt = json.loads(stdout)
                self.assertEqual(receipt["pgrp"], child.pid)
                self.assertEqual(receipt["session"], str(base))
                self.assertEqual(receipt["guard"], str(os.getpid()))
                self.assertFalse(disposable.exists())
            finally:
                self.clean_child(child)

if __name__ == "__main__":
    unittest.main()
