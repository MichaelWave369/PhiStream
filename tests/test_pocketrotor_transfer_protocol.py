import unittest
from scripts.pocketrotor_transfer_study import field_protocol, shadow_replay, evaluate_study, METRICS


class TransferProtocolTests(unittest.TestCase):
    def test_balanced_deterministic_field_plan_unknown_metrics(self):
        p=field_protocol(pairs=4,seed=369,warmups=1)
        self.assertEqual(p,field_protocol(pairs=4,seed=369,warmups=1))
        self.assertEqual(len(p["schedule"]),12)
        for trial in p["schedule"]:
            a,b=trial["comparison"]
            self.assertEqual(trial["pairs"].count([a,b]),2)
            self.assertEqual(trial["pairs"].count([b,a]),2)
        self.assertEqual(p["physical_results"],{k:None for k in METRICS})
        for n in (True,3,5,22):
            with self.assertRaises(ValueError):field_protocol(pairs=n,seed=369,warmups=1)
    def test_shadow_charges_every_speculation_and_negative_not_hidden(self):
        data=dict(expert_count=4,expert_bytes=4,top_k=1,hot_bytes=4,
                  train=[[0],[1],[0],[1]],held=[[2],[3],[2],[3]])
        r=shadow_replay(**data)
        self.assertEqual(r["status"],"LOGICAL_SHADOW_ONLY")
        self.assertFalse(r["comparable_to_two_tier_arms"])
        self.assertEqual(r,shadow_replay(**data))
        arms=r["outcome"]["results"]
        for arm in arms.values():
            self.assertEqual(arm["demand_bytes"]+arm["prefetch_bytes"],arm["total_transfer_bytes"])
            self.assertEqual(arm["prefetch_loads"],arm["useful_prefetch"]+
                             arm["wasted_prefetch_evictions"]+arm["unused_prefetch_at_end"])
        self.assertGreater(arms["nested-bubble"]["total_transfer_bytes"],arms["lru"]["total_transfer_bytes"])
        reused=dict(data,held=list(data["train"]))
        self.assertEqual(shadow_replay(**reused)["status"],"HELD_REUSED_SHADOW_SEQUENCE")
        data["hot_bytes"]=3
        self.assertEqual(shadow_replay(**data)["status"],"HELD_UNSUPPORTED_SHADOW_SHAPE_OR_BUDGET")
    def test_cancellation_no_inputs_or_replay(self):
        self.assertEqual(shadow_replay(expert_count=None,expert_bytes=None,top_k=None,
                                      hot_bytes=None,train=None,held=None,cancelled=True)["status"],
                         "HELD_CANCELLED_NO_SHADOW_REPLAY")
        self.assertEqual(evaluate_study(None,None,None,None,cancelled=True)["status"],
                         "HELD_CANCELLED_NO_REPLAY")
        with self.assertRaises(ValueError):evaluate_study(None,None,None,None,cancelled=1)


if __name__=="__main__":
    unittest.main()
