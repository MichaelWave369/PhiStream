import copy
import unittest
from unittest.mock import patch

from phistream.pocketrotor_dispatch import DispatchCapture, compare, compile_capture


def manifest():
    return dict(checkpoint_sha256="a" * 64, backend="fixture-v1", layers=[
        dict(id=2, top_k=2, expert_bytes=[4, 8, 12]),
        dict(id=5, top_k=1, expert_bytes=[4, 4]),
    ])


def capture(capture_id, selection):
    rec = DispatchCapture(manifest(), capture_id)
    for i, pair in enumerate(selection):
        rec.observe(i, 2, pair)
        rec.observe(i, 5, [1])
    return rec.snapshot()


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.train = capture("train", [[1, 0], [2, 0], [1, 0]])
        self.eval = capture("eval", [[2, 1], [0, 2]])

    def test_preserves_native_order_and_layer_identity(self):
        sizes, requests = compile_capture(self.train)
        self.assertEqual(requests[:6], ["L2/E1", "L2/E0", "L5/E1",
                                        "L2/E2", "L2/E0", "L5/E1"])
        self.assertEqual(sizes["L2/E1"], 8)

    def test_comparison_has_frozen_input_and_budget(self):
        before = copy.deepcopy((self.train, self.eval))
        result = compare(self.train, self.eval, 16)
        self.assertEqual(before, (self.train, self.eval))
        self.assertEqual(result, compare(self.train, self.eval, 16))
        self.assertFalse(result["model_execution"])
        for run in result["replay"]["runs"]:
            self.assertEqual(run["requests"], 6)
            self.assertLessEqual(run["peak_resident_bytes"], 16)

    def test_no_routing_changes_or_mutable_snapshots(self):
        rec = DispatchCapture(manifest(), "x")
        selected = [1, 0]
        rec.observe(0, 2, selected)
        self.assertEqual(selected, [1, 0])
        selected.reverse()
        rec.observe(0, 5, [1])
        snapshot = rec.snapshot()
        self.assertEqual(snapshot["events"][0]["experts"], [1, 0])
        snapshot["events"].clear()
        self.assertEqual(len(rec.snapshot()["events"]), 2)

    def test_reject_bad_order_duplicate_or_incomplete(self):
        for event in ((0, 5, [1]), (0, 2, [1, 1]), (0, 2, [True, 1]),
                      (0, 2, [3, 0]), (1, 2, [1, 0])):
            rec = DispatchCapture(manifest(), "x")
            with self.assertRaises(ValueError):
                rec.observe(*event)
        rec = DispatchCapture(manifest(), "x")
        rec.observe(0, 2, [1, 0])
        with self.assertRaises(ValueError):
            rec.snapshot()

    def test_reject_mixed_or_reused_captures_before_replay(self):
        for change in ("manifest", "id", "events"):
            other = copy.deepcopy(self.eval)
            if change == "manifest":
                other["manifest"]["backend"] = "different"
            elif change == "id":
                other["capture_id"] = "train"
            else:
                other["events"] = copy.deepcopy(self.train["events"])
            with patch("phistream.pocketrotor_dispatch.replay",
                       side_effect=AssertionError("must fail before replay")):
                with self.assertRaises(ValueError):
                    compare(self.train, other, 16)

    def test_invalid_inventory_rejected(self):
        for bad in (0, True, -1, 1.5):
            m = manifest()
            m["layers"][0]["expert_bytes"][0] = bad
            with self.assertRaises(ValueError):
                DispatchCapture(m, "x")
        m = manifest()
        m["layers"][1]["id"] = 2
        with self.assertRaises(ValueError):
            DispatchCapture(m, "x")


if __name__ == "__main__":
    unittest.main()
