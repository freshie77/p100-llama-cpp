#!/usr/bin/env python3
"""Guard failure-path tests. Never contact GPU tools, HTTP, or systemd."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

SPEC = importlib.util.spec_from_file_location("guard", Path(__file__).parents[1] / "session_guard.py")
g = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(g)

class FakeProc:
    name = "8123"
    def __init__(self, state="Z", pgrp=8123):
        self.text = "8123 (test) %s 1 %d 0 0 0" % (state, pgrp)
    def __truediv__(self, value):
        return self
    def read_text(self):
        return self.text

class GuardTests(unittest.TestCase):
    def test_foreign_proc_does_not_resolve_executable(self):
        with mock.patch.object(g, "Path") as path, mock.patch.object(g, "process") as process:
            path.return_value.iterdir.return_value = [FakeProc("S", 1)]
            self.assertEqual(g.owned_members({"pgrp": 8123}, "/fake"), [])
            process.assert_not_called()

    def test_zombie_does_not_require_environment(self):
        with mock.patch.object(g, "Path") as path, mock.patch.object(g, "process") as process:
            path.return_value.iterdir.return_value = [FakeProc()]
            self.assertEqual(g.owned_members({"pgrp": 8123}, "/fake"), [])
            process.assert_not_called()

    def test_real_proc_scan_nonexistent_group_as_current_uid(self):
        self.assertEqual(g.owned_members({"pgrp": 999999999}, "/nonexistent-pro-session"), [])

    def test_foreign_group_member_fails_closed(self):
        with mock.patch.object(g, "Path") as path, mock.patch.object(g, "process") as process, \
             mock.patch.object(g, "environ", return_value={}):
            path.return_value.iterdir.return_value = [FakeProc("S", 8123)]
            process.return_value = {"pid": 8123, "pgrp": 8123, "state": "S"}
            with self.assertRaisesRegex(RuntimeError, "Foreign member"):
                g.owned_members({"pgrp": 8123}, "/fake")

    def test_matching_group_permission_error_fails_closed(self):
        with mock.patch.object(g, "Path") as path, \
             mock.patch.object(g, "process", side_effect=PermissionError("not inspectable")):
            path.return_value.iterdir.return_value = [FakeProc("S", 8123)]
            with self.assertRaises(PermissionError):
                g.owned_members({"pgrp": 8123}, "/fake")

    def test_no_pending_recovery_is_noop(self):
        with mock.patch.object(g, "service_command") as service:
            self.assertTrue(g.recover_locked(Path("/unused"), {"needs_recovery": False})["skipped"])
            service.assert_not_called()

    def recovery_mocks(self, after_error=None):
        before = {"exe_sha256": "a", "command": ["server"], "environment": {},
                  "mapped_engine_libraries_sha256": {}, "config_sha256": {}, "protected_processes": {}}
        stack = contextlib.ExitStack()
        stack.enter_context(mock.patch.object(g, "stop_child"))
        stack.enter_context(mock.patch.object(g, "owned_members", return_value=[]))
        stack.enter_context(mock.patch.object(g, "gpu_clients", return_value=[]))
        stack.enter_context(mock.patch.object(g, "service", return_value={"MainPID": "17", "ActiveState": "active"}))
        stack.enter_context(mock.patch.object(g, "validate_files", return_value=[]))
        start = stack.enter_context(mock.patch.object(g, "service_command"))
        stack.enter_context(mock.patch.object(g, "wait_health"))
        stack.enter_context(mock.patch.object(g, "protected_errors", return_value=[]))
        stack.enter_context(mock.patch.object(g, "functional_check", return_value={"passed": True}))
        snapshot = stack.enter_context(mock.patch.object(g, "live_snapshot", return_value=before,
                                                           side_effect=after_error))
        return before, stack, start, snapshot

    def test_active_recovery_starts_idempotently_and_verifies(self):
        before, patches, start, snapshot = self.recovery_mocks()
        with patches, tempfile.TemporaryDirectory() as directory:
            state = {"needs_recovery": True, "before": before}
            result = g.recover_locked(Path(directory), state)
            start.assert_called_once_with("start")
            snapshot.assert_called_once_with(require_idle=False)
            self.assertTrue(result["verified"])
            self.assertTrue(state["service_restored"])
            self.assertFalse(state["needs_recovery"])

    def test_post_health_inspection_error_keeps_restored_marker(self):
        before, patches, start, snapshot = self.recovery_mocks(after_error=RuntimeError("new live work"))
        with patches, tempfile.TemporaryDirectory() as directory:
            state = {"needs_recovery": True, "before": before}
            with self.assertRaisesRegex(RuntimeError, "new live work"):
                g.recover_locked(Path(directory), state)
            receipt = json.loads((Path(directory) / "state.json").read_text())
            self.assertTrue(receipt["service_restored"])
            self.assertFalse(receipt["needs_recovery"])

    def test_foreign_gpu_client_blocks_start_without_termination(self):
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(g, "stop_child"), \
             mock.patch.object(g, "owned_members", return_value=[]), \
             mock.patch.object(g, "gpu_clients", return_value=[{"gpu": g.GPU, "pid": 23}]), \
             mock.patch.object(g, "service", return_value={"MainPID": "0"}), \
             mock.patch.object(g, "service_command") as service:
            with self.assertRaisesRegex(RuntimeError, "Foreign primary"):
                g.recover_locked(Path(directory), {"needs_recovery": True})
            service.assert_not_called()

    def test_child_timeout_recovers_and_reaps(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as patches:
            session = Path(directory) / "session"
            lock = open(Path(directory) / "lock", "w")
            self.addCleanup(lock.close)
            child = mock.Mock(pid=8123, returncode=None)
            child.poll.return_value = None
            child.wait.return_value = -15
            before = {"process": {}, "slots": []}
            patches.enter_context(mock.patch.object(g, "live_snapshot", return_value=before))
            patches.enter_context(mock.patch.object(g, "save_slots"))
            patches.enter_context(mock.patch.object(g, "same_process", return_value=True))
            patches.enter_context(mock.patch.object(g, "slots", return_value=[]))
            patches.enter_context(mock.patch.object(g, "validate_files", return_value=[]))
            patches.enter_context(mock.patch.object(g, "protected_errors", return_value=[]))
            patches.enter_context(mock.patch.object(g, "service_command"))
            patches.enter_context(mock.patch.object(g, "service", return_value={"ActiveState": "inactive"}))
            patches.enter_context(mock.patch.object(g, "gpu_clients", return_value=[]))
            patches.enter_context(mock.patch.object(g.subprocess, "Popen", return_value=child))
            patches.enter_context(mock.patch.object(g, "process", side_effect=lambda p:
                {"pid": p, "start_ticks": 1, "pgrp": p, "exe": "/fake", "state": "S"}))
            patches.enter_context(mock.patch.object(g.time, "monotonic", side_effect=[0, 2]))
            patches.enter_context(mock.patch.object(g.signal, "signal"))
            def restored(path, state):
                state.update(needs_recovery=False, service_restored=True, recovery_verified=True)
            recovery = patches.enter_context(mock.patch.object(g, "recover_locked", side_effect=restored))
            with contextlib.redirect_stdout(io.StringIO()):
                result = g.run(SimpleNamespace(session=session, command=["/fake"], timeout=1), lock)
            self.assertEqual(result, 1)
            recovery.assert_called_once()
            child.wait.assert_called_once_with(timeout=2)
            receipt = json.loads((session / "state.json").read_text())
            self.assertIn("TimeoutError", receipt["run_error"])

    def test_config_and_executable_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            exe = Path(directory) / "server"
            exe.write_bytes(b"original server")
            original = {"FragmentPath": "/unit", "DropInPaths": "/one.conf", "User": "j",
                        "WorkingDirectory": "/work", "ExecStart": "{ path=/server ; argv[]=/server --a ; ignore_errors=no ; pid=17 }"}
            before = {"process": {"exe": str(exe)}, "exe_sha256": g.digest(exe),
                      "service": original, "config_sha256": {}, "mapped_engine_libraries_sha256": {}}
            current = dict(original, ExecStart="{ path=/server ; argv[]=/server --a ; ignore_errors=no ; pid=88 }")
            with mock.patch.object(g, "service", return_value=current):
                self.assertEqual(g.validate_files(before), [])
                current["DropInPaths"] = "/one.conf /two.conf"
                self.assertIn("Service configuration changed: DropInPaths", g.validate_files(before))
                exe.write_bytes(b"changed server")
                self.assertIn("Original executable hash changed", g.validate_files(before))

    def test_owned_cpu_child_termination_and_reaping(self):
        with tempfile.TemporaryDirectory() as directory:
            env = os.environ.copy()
            env["PRO_BENCH_SESSION"] = directory
            child = subprocess.Popen(["/usr/bin/python3", "-c", "import time; time.sleep(30)"],
                                     env=env, start_new_session=True)
            try:
                identity = g.process(child.pid)
                g.stop_child(identity, Path(directory))
                child.wait(timeout=2)
                self.assertIsNotNone(child.returncode)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=2)

if __name__ == "__main__":
    unittest.main()
