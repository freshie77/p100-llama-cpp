"""Regression tests for real participant acceptance and restoration-only completion."""
import argparse
import asyncio
import contextlib
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + ".py"))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


ready = module("live_readiness")
guard = module("guarded_cutover")


def receipt(mid="msg-a1", body="cedar lantern"):
    return {
        "ok": True,
        "message": {"message_id": mid, "sender_id": "dave", "role": "operator",
                    "conversation_id": ready.PARTICIPANT_CONVERSATION,
                    "state": "completed", "turn_id": "turn-1"},
        "replies": [{"message_id": "msg-b1", "parent_message_id": mid,
                     "conversation_id": ready.PARTICIPANT_CONVERSATION,
                     "turn_id": "turn-1", "sender_id": "andrew", "role": "assistant",
                     "state": "completed", "error_category": None, "body": body,
                     "metadata": {"canonical": True, "inference_usage": {
                         "cached_input": 100, "fresh_input": 20, "output": 4}},
                     "routing": {"canonical": True}}],
    }


class ParticipantAcceptanceTests(unittest.TestCase):
    def test_failed_turn_is_not_success_even_with_expected_reply(self):
        value = receipt()
        value["message"]["state"] = "failed"
        with self.assertRaisesRegex(RuntimeError, "participant_turn_failed"):
            ready.participant_reply(value, "msg-a1")

    def test_unrelated_reply_and_wrong_turn_cannot_satisfy_completion(self):
        for field, value in (("parent_message_id", "msg-f2"), ("turn_id", "turn-other")):
            with self.subTest(field=field):
                record = receipt()
                record["replies"][0][field] = value
                with self.assertRaisesRegex(RuntimeError, "missing_or_ambiguous"):
                    ready.participant_reply(record, "msg-a1")

    def test_noncanonical_reply_cannot_satisfy_completion(self):
        value = receipt()
        value["replies"][0]["metadata"]["canonical"] = False
        with self.assertRaisesRegex(RuntimeError, "not_canonical_completed"):
            ready.participant_reply(value, "msg-a1")

    def test_incomplete_message_waits_for_durable_completion(self):
        value = receipt()
        value["message"]["state"] = "processing"
        self.assertIsNone(ready.participant_reply(value, "msg-a1"))

    def test_attribution_mismatch_is_rejected(self):
        value = receipt()
        value["message"]["sender_id"] = "someone-else"
        with self.assertRaisesRegex(RuntimeError, "identity_mismatch"):
            ready.participant_reply(value, "msg-a1")

    def test_punctuation_normalization_does_not_remove_letter_n(self):
        self.assertEqual(ready.normalized_reply(' "cedar lantern." '), "cedar lantern")
        self.assertEqual(ready.normalized_reply("42.\n"), "42")

    def fake_api(self, *, mismatch=False):
        submissions = []
        remembered = {}

        def request(path, body=None, timeout=10):
            if path.endswith("/whoami"):
                return {"ok": True, "speaker": {"participant_id": "dave"}}
            if path == "/api/participants/conversations":
                return {"ok": True}
            if path == "/api/participants/message":
                submissions.append(copy.deepcopy(body))
                index = len(submissions)
                if index == 1:
                    remembered["phrase"] = body["body"].removeprefix("Reply with exactly: ")
                message = receipt(mid="msg-a" + str(index))["message"]
                message["state"] = "accepted"
                return {"ok": True, "speaker": {"participant_id": "dave"}, "message": message}
            index = int(path[-1])
            body = remembered["phrase"] if index < 3 else "42."
            if mismatch and index == 2:
                body = "I do not know the phrase."
            return receipt(mid="msg-a" + str(index), body=body)

        return request, submissions

    def test_three_real_turns_share_one_conversation_without_supplied_history(self):
        api, submissions = self.fake_api()
        report = {}
        with patch.object(ready, "participant_client", return_value=api):
            asyncio.run(ready.participant_smoke(report))
        self.assertTrue(report["smoke_passed"])
        self.assertEqual(len(submissions), 3)
        self.assertEqual({r["conversation_id"] for r in submissions},
                         {ready.PARTICIPANT_CONVERSATION})
        self.assertTrue(all(set(r) == {"conversation_id", "body", "idempotency_key"}
                            for r in submissions))
        self.assertNotIn(report["participant_smoke"][0]["expected"], submissions[1]["body"])
        self.assertEqual(len({r["idempotency_key"] for r in submissions}), 3)
        self.assertTrue(all(r["canonical"] and r["matched"] for r in report["participant_smoke"]))
        self.assertEqual(report["participant_smoke"][1]["inference_usage"]["cached_input"], 100)

    def test_failed_recall_preserves_completed_rows_and_correlated_reply_id(self):
        api, _ = self.fake_api(mismatch=True)
        report = {}
        with patch.object(ready, "participant_client", return_value=api):
            with self.assertRaisesRegex(RuntimeError, "participant_conversation_smoke_failed"):
                asyncio.run(ready.participant_smoke(report))
        self.assertEqual(report["stage"], "participant_smoke_2")
        self.assertTrue(report["participant_smoke"][0]["matched"])
        self.assertFalse(report["participant_smoke"][1]["matched"])
        self.assertEqual(report["participant_smoke"][1]["reply_message_id"], "msg-b1")
        self.assertEqual(len(report["participant_smoke"][1]["reply_sha256"]), 64)
        self.assertNotIn("I do not know", json.dumps(report))
        self.assertNotIn("smoke_passed", report)


class RestorationCompletionTests(unittest.TestCase):
    def setup_run(self, root):
        run = root / "run"
        run.mkdir()
        for name in ("guarded_cutover.py", "live_readiness.py", "combined.conf", "broker.conf"):
            (run / name).write_text("# original frozen evidence\n")
        before = {"controller": {"pid": 123},
                  "frozen_file_sha256": {p.name: guard.sha(p) for p in run.iterdir()}}
        (run / "before.json").write_text(json.dumps(before))
        (run / "RESTORATION_APPLIED.json").write_text("{}")
        return run

    def test_supplemental_recovery_never_restarts_services_and_preserves_frozen_files(self):
        with tempfile.TemporaryDirectory() as directory:
            run = self.setup_run(Path(directory))
            original = {p.name: p.read_bytes() for p in run.iterdir()}
            with patch.object(guard, "same_process", return_value=False), \
                 patch.object(guard, "native_lock", side_effect=lambda **kw: contextlib.nullcontext()) as lock, \
                 patch.object(guard, "verify_original_running", return_value=({"restored": True}, {})), \
                 patch.object(guard, "protect", return_value={"secondary": "unchanged"}), \
                 patch.object(guard, "readiness", return_value={"ready": True, "smoke_passed": True}), \
                 patch.object(guard, "disarm_watchdog") as disarm, \
                 patch.object(guard, "execute") as execute, \
                 patch.object(guard, "systemctl") as systemctl:
                self.assertEqual(guard.verify_restoration(argparse.Namespace(run_dir=run)), 0)
            self.assertEqual(lock.call_count, 2)
            execute.assert_not_called()
            systemctl.assert_not_called()
            disarm.assert_called_once_with(run)
            self.assertTrue((run / "ROLLED_BACK.json").exists())
            for name, content in original.items():
                self.assertEqual((run / name).read_bytes(), content)

    def test_changed_frozen_evidence_blocks_supplement_before_probe(self):
        with tempfile.TemporaryDirectory() as directory:
            run = self.setup_run(Path(directory))
            (run / "live_readiness.py").write_text("# changed\n")
            with patch.object(guard, "same_process", return_value=False), \
                 patch.object(guard, "native_lock", side_effect=lambda **kw: contextlib.nullcontext()), \
                 patch.object(guard, "readiness") as probe, \
                 patch.object(guard, "disarm_watchdog") as disarm:
                with self.assertRaisesRegex(RuntimeError, "frozen_guard_evidence_changed"):
                    guard.verify_restoration(argparse.Namespace(run_dir=run))
            probe.assert_not_called()
            disarm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
