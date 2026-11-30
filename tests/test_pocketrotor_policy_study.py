import copy
import unittest
from unittest.mock import patch

from phistream.pocketrotor_packed import SCHEMA
from phistream.pocketrotor_policy_study import calibrate, evaluate, WINDOWS


def capture(ids, label):
    return dict(schema=SCHEMA, capture_id=label,
                manifest=dict(checkpoint_sha256="a"*64, backend="fixture",
                              layers=[dict(id=0, top_k=1, expert_bytes=[4,4,4])]),
                events=[dict(token=i, layer=0, experts=[e]) for i, e in enumerate(ids)])


class PolicyStudyTests(unittest.TestCase):
    def setUp(self):
        self.cal = capture([0,0,0,1,0], "cal")
        self.held = capture([2,2,2,1,2], "held")
        self.plan = calibrate(self.cal, 4, 12)

    def test_freezes_minimum_cost_then_smallest_window(self):
        p = self.plan
        self.assertEqual(tuple(c["window"] for c in p["candidates"]), WINDOWS)
        self.assertEqual(p["selected_window"], 4)
        self.assertEqual(p, calibrate(self.cal, 4, 12))

    def test_positive_and_negative_held_out(self):
        positive = evaluate(self.plan, self.cal, self.held)
        self.assertEqual(positive["outcome"], "LOWER_MODELED_BYTES")
        self.assertEqual(positive["baseline_minus_candidate_bytes"]["host_to_hot_bytes"], 4)
        shift = capture([2,2,2,2,1,1,1], "shift")
        negative = evaluate(self.plan, self.cal, shift)
        self.assertEqual(negative["outcome"], "HIGHER_MODELED_BYTES")
        self.assertFalse(negative["production_promoted"])

    def test_tie_at_zero_budgets(self):
        plan = calibrate(self.cal, 0, 0)
        self.assertEqual(plan["selected_window"], 1)
        result = evaluate(plan, self.cal, self.held)
        self.assertEqual(result["outcome"], "EQUAL_MODELED_BYTES")

    def test_reject_tampering_and_mixed_manifest(self):
        plan = copy.deepcopy(self.plan)
        plan["selected_window"] = 64
        with self.assertRaises(ValueError):
            evaluate(plan, self.cal, self.held)
        other = copy.deepcopy(self.held)
        other["manifest"]["backend"] = "other"
        with self.assertRaises(ValueError):
            evaluate(self.plan, self.cal, other)

    def test_reject_reused_id_exact_copy_or_contiguous_slice(self):
        for ids, label in (([2,1], "cal"), ([0,0,0,1,0], "renamed"),
                           ([0,1,0], "slice"), ([2,0,0,0,1,0,2], "extension")):
            with self.assertRaises(ValueError):
                evaluate(self.plan, self.cal, capture(ids, label))

    def test_evaluation_only_uses_frozen_window(self):
        from phistream.pocketrotor_policy_study import replay_tiers
        with patch("phistream.pocketrotor_policy_study.replay_tiers",
                   wraps=replay_tiers) as replay:
            evaluate(self.plan, self.cal, self.held)
            self.assertEqual(replay.call_count, len(WINDOWS)+1)
            self.assertEqual(replay.call_args.args, (self.held, 4, 12, 4))

    def test_inputs_immutable_and_report_deterministic(self):
        before = copy.deepcopy((self.plan, self.cal, self.held))
        result = evaluate(self.plan, self.cal, self.held)
        self.assertEqual(result, evaluate(self.plan, self.cal, self.held))
        self.assertEqual(before, (self.plan, self.cal, self.held))
        self.assertFalse(result["physical_io_measured"])
        self.assertFalse(result["independent_capture_verified"])


if __name__ == "__main__":
    unittest.main()
