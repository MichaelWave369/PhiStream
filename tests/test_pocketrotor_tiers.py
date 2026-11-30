import copy
import unittest

from phistream.pocketrotor_packed import SCHEMA
from phistream.pocketrotor_tiers import replay_tiers


def capture(groups, sizes=(4, 4, 4)):
    return dict(schema=SCHEMA, capture_id="fixture",
                manifest=dict(checkpoint_sha256="a"*64, backend="fixture",
                              layers=[dict(id=0, top_k=len(groups[0]),
                                           expert_bytes=list(sizes))]),
                events=[dict(token=i, layer=0, experts=list(g))
                        for i, g in enumerate(groups)])


class TierTests(unittest.TestCase):
    def test_frequency_retains_reused_pocket(self):
        data = capture([[0], [0], [0], [1], [0]])
        recency, frequency = replay_tiers(data, 4, 8)["runs"]
        self.assertEqual(recency["hot_hits"], 2)
        self.assertEqual(frequency["hot_hits"], 3)
        self.assertEqual(recency["cold_misses"], 2)
        self.assertEqual(frequency["cold_misses"], 2)
        self.assertEqual(recency["host_to_hot_bytes"], 12)
        self.assertEqual(frequency["host_to_hot_bytes"], 8)

    def test_frequency_can_lose_under_shift(self):
        data = capture([[0], [0], [0], [0], [1], [1], [1]])
        recency, frequency = replay_tiers(data, 4, 8)["runs"]
        self.assertGreater(frequency["host_to_hot_bytes"], recency["host_to_hot_bytes"])

    def test_zero_budgets_and_oversize(self):
        data = capture([[0, 1], [0, 1]], sizes=(4, 8, 12))
        for cap in (0, 3):
            for run in replay_tiers(data, cap, cap)["runs"]:
                self.assertEqual(run["cold_misses"], 4)
                self.assertEqual(run["cold_to_host_bytes"], 24)
                self.assertEqual(run["host_to_hot_bytes"], 24)
                self.assertEqual(run["peak_hot_bytes"], 0)
                self.assertEqual(run["peak_warm_bytes"], 0)

    def test_simultaneous_accounting_and_independent_copies(self):
        data = capture([[0, 1], [0, 1]])
        for run in replay_tiers(data, 4, 8)["runs"]:
            self.assertEqual(run["hot_hits"], 1)
            self.assertEqual(run["warm_hits"], 1)
            self.assertEqual(run["cold_misses"], 2)
            self.assertEqual(run["final_hot_bytes"], 4)
            self.assertEqual(run["final_warm_bytes"], 8)

    def test_accounting_and_reproducibility(self):
        data = capture([[0, 1], [1, 2], [0, 2], [0, 1]], (3, 5, 9))
        before = copy.deepcopy(data)
        for hot in (0, 3, 8, 17):
            for warm in (0, 4, 10, 17):
                report = replay_tiers(data, hot, warm, 2)
                self.assertEqual(report, replay_tiers(data, hot, warm, 2))
                for run in report["runs"]:
                    self.assertEqual(run["hot_hits"]+run["warm_hits"]+run["cold_misses"], 8)
                    self.assertEqual(run["hot_hit_bytes"]+run["warm_hit_bytes"]
                                     +run["cold_miss_bytes"], report["selected_bytes"])
                    self.assertLessEqual(run["peak_hot_bytes"], hot)
                    self.assertLessEqual(run["peak_warm_bytes"], warm)
                    self.assertEqual(run["total_logical_link_bytes"],
                                     run["cold_to_host_bytes"]+run["host_to_hot_bytes"])
        self.assertEqual(data, before)

    def test_reject_invalid_budget_window_and_capture(self):
        data = capture([[0, 1]])
        for hot, warm, window in ((True, 4, 1), (4, -1, 1), (4, 4, 0),
                                  (4, 4, 257), (4, 4, True)):
            with self.assertRaises(ValueError):
                replay_tiers(data, hot, warm, window)
        data["events"][0]["experts"].reverse()
        with self.assertRaises(ValueError):
            replay_tiers(data, 4, 4)


if __name__ == "__main__":
    unittest.main()
