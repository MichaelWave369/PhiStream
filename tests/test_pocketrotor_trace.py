import unittest
from phistream.pocketrotor_trace import demo, replay


class PocketRotorTraceTests(unittest.TestCase):
    def test_parent_backoff_and_no_free_transfer(self):
        receipt = replay(**demo())
        lru, exact, mesh = receipt["runs"]
        self.assertEqual(lru["misses"], 2)
        self.assertEqual(exact["misses"], 2)
        self.assertEqual(mesh["misses"], 1)
        self.assertEqual(mesh["prefetch_useful"], 1)
        self.assertEqual(mesh["total_transfer_bytes"], lru["total_transfer_bytes"])
        self.assertFalse(receipt["model_execution"])

    def test_bounded_accounting_and_reproducibility(self):
        for budget in (1, 4, 7, 8, 16):
            data = {**demo(), "budget": budget}
            result = replay(**data)
            self.assertEqual(result, replay(**data))
            for run in result["runs"]:
                self.assertLessEqual(run["peak_resident_bytes"], budget)
                self.assertEqual(run["hits"] + run["misses"], run["requests"])
                self.assertEqual(run["total_transfer_bytes"],
                                 run["demand_bytes"] + run["prefetch_bytes"])
                self.assertEqual(run["prefetch_issued"], run["prefetch_useful"]
                                 + run["prefetch_evicted_unused"] + run["prefetch_pending"])

    def test_wrong_prediction_is_charged(self):
        data = {**demo(), "evaluate": ["0/c", "0/a"], "budget": 8}
        mesh = replay(**data)["runs"][2]
        self.assertEqual(mesh["prefetch_evicted_unused"], 0)
        self.assertEqual(mesh["prefetch_pending"], 1)
        self.assertEqual(mesh["total_transfer_bytes"], 12)

    def test_reject_invalid_inputs(self):
        for changes in ({"budget": True}, {"train": []}, {"evaluate": ["nope"]},
                        {"sizes": {"0/a": -1}}, {"sizes": {"../x": 4}}):
            with self.assertRaises(ValueError):
                replay(**{**demo(), **changes})


if __name__ == "__main__":
    unittest.main()
