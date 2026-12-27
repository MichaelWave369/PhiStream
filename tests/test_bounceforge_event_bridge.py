import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from phistream_bounceforge.__main__ import train
from phistream_bounceforge.event_bridge import inspect_recording


class EventBridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "run-0123456789ab"
        train(self.root, 5, 369, 369, 8, 2, 8, .003, 2)
        self.receipt = json.loads((self.root / "receipt.json").read_text())
        self.events = [json.loads(x) for x in (self.root / "events.jsonl").read_text().splitlines()]

    def rewrite(self, events, complete=True, fragment=b"", bind=True, recorded=None):
        raw = b"".join((json.dumps(e) + "\n").encode() for e in events) + fragment
        (self.root / "events.jsonl").write_bytes(raw)
        r = copy.deepcopy(self.receipt)
        if not complete:
            r["status"] = "INCOMPLETE"
            r.pop("events_sha256")
            r["arms"] = recorded or {}
        elif bind:
            r["events_sha256"] = hashlib.sha256(raw).hexdigest()
        (self.root / "receipt.json").write_text(json.dumps(r), encoding="utf-8")

    def test_complete_real_recording_without_weights(self):
        for p in self.root.glob("*.npz"):
            p.unlink()
        s = inspect_recording(self.root)
        self.assertEqual(s["status"], "RECORDED_COMPLETE_HASH_BOUND")
        self.assertEqual(s["event_count"], s["expected_event_count"])
        self.assertEqual(s["arms"]["anc"]["step"], 5)
        self.assertEqual(s["arms"]["anc"]["latest_metrics"], self.receipt["arms"]["anc"]["final"])
        self.assertEqual(s["live_state"], "UNKNOWN")
        self.assertFalse(s["checkpoint_contents_verified"])
        self.assertFalse(s["training_started_by_bridge"])

    def test_incomplete_and_fragment(self):
        self.rewrite(self.events[:4], complete=False, fragment=b'{"schema":')
        s = inspect_recording(self.root)
        self.assertEqual(s["status"], "RECORDED_INCOMPLETE")
        self.assertEqual(s["arms"]["baseline"]["stage"], "adaptation")
        self.assertEqual(s["arms"]["baseline"]["latest_metrics"]["step"], 0)
        self.assertEqual(s["arms"]["anc"]["stage"], "NOT_OBSERVED")
        self.assertTrue(s["uncommitted_fragment"])

    def test_complete_receipt_with_missing_final_event(self):
        self.rewrite(self.events[:-1])
        with self.assertRaises(ValueError):
            inspect_recording(self.root)

    def test_rebound_unknown_field_and_stage(self):
        for change in ({"command":"run"}, {"stage":"formation"}, {"arm":"anc"},
                       {"step": True}, {"elapsed_s": -1}, {"parameters": 3},
                       {"run_id": "wrong"}):
            events = copy.deepcopy(self.events)
            events[0].update(change)
            self.rewrite(events)
            with self.assertRaises(ValueError, msg=str(change)):
                inspect_recording(self.root)

    def test_duplicate_key_and_nonfinite(self):
        self.rewrite(self.events[:1], complete=False)
        raw = (self.root / "events.jsonl").read_bytes()
        for replacement in (raw.replace(b'"schema":', b'"schema":"duplicate","schema":', 1),
                            raw.replace(b'"elapsed_s":', b'"elapsed_s":NaN,"extra":', 1)):
            (self.root / "events.jsonl").write_bytes(replacement)
            with self.assertRaises(ValueError):
                inspect_recording(self.root)

    def test_hash_and_receipt_mismatch(self):
        events = copy.deepcopy(self.events)
        events[2]["train_loss"] += .1
        self.rewrite(events)
        with self.assertRaises(ValueError):
            inspect_recording(self.root)
        self.rewrite(self.events, bind=False, fragment=b" ")
        with self.assertRaises(ValueError):
            inspect_recording(self.root)
        self.rewrite(self.events)
        (self.root / "dataset.json").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            inspect_recording(self.root)

    def test_duplicate_and_missing_steps(self):
        for events in (self.events[:4] + self.events[3:], self.events[:3] + self.events[4:]):
            self.rewrite(events, complete=False)
            with self.assertRaises(ValueError):
                inspect_recording(self.root)

    def test_cli_read_only_and_rejects_bad_path(self):
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()}
        run = subprocess.run([sys.executable, "-m", "phistream_bounceforge.event_bridge", str(self.root)],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(run.stdout)["status"], "RECORDED_COMPLETE_HASH_BOUND")
        self.assertEqual(before, {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.root.iterdir()})
        fail = subprocess.run([sys.executable, "-m", "phistream_bounceforge.event_bridge",
                               str(self.root / "absent")], capture_output=True, text=True)
        self.assertEqual(fail.returncode, 2)
        self.assertEqual(fail.stdout, "")


if __name__ == "__main__":
    unittest.main()
