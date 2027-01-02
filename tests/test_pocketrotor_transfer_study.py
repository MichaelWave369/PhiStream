import copy
import unittest
from scripts.pocketrotor_routed_parity import plan_sha256
from scripts.pocketrotor_transfer_study import freeze_study,evaluate_study,METRICS
from test_pocketrotor_policy_study import capture


class TransferStudyTests(unittest.TestCase):
    def setUp(self):
        self.cal=capture([0,0,0,1,0],"cal")
        self.held={"same_family":capture([2,2,2,1,2],"same"),
                   "shifted":capture([2,2,2,2,1,1,1],"shift")}
        self.plan=freeze_study(self.cal,self.held,hot_bytes=4,warm_bytes=12,reference_sha256="b"*64)
    def replay(self):
        return evaluate_study(self.plan,plan_sha256(self.plan),self.cal,self.held)
    def test_positive_and_negative_replay_with_sequential_control(self):
        before=copy.deepcopy((self.cal,self.held,self.plan))
        r=self.replay()
        self.assertEqual(r,self.replay())
        self.assertEqual(before,(self.cal,self.held,self.plan))
        self.assertEqual(r["holdouts"]["same_family"]["frequency_outcome"],"LOWER_MODELED_BYTES")
        self.assertEqual(r["holdouts"]["shifted"]["frequency_outcome"],"HIGHER_MODELED_BYTES")
        self.assertEqual(r["physical_metrics"],{k:None for k in METRICS})
        self.assertFalse(r["reference_parity_verified"])
        for name,h in r["holdouts"].items():
            x=h["arms"]["sequential"]
            self.assertEqual(x["cold_misses"],len(self.held[name]["events"]))
            self.assertEqual(x["total_logical_link_bytes"],8*len(self.held[name]["events"]))
            self.assertEqual(x["final_independent_combined_bytes"],0)
            for arm in h["arms"].values():
                self.assertEqual(arm["capacity_ceiling"],{"hot_bytes":4,"warm_bytes":12})
                self.assertEqual(arm["prefetch_bytes"],0)
    def test_stale_or_reused_holdout_refusal(self):
        for mode in ("drift","cal_copy","held_copy","contiguous","manifest"):
            held=copy.deepcopy(self.held)
            if mode=="drift": held["shifted"]["events"][0]["experts"]=[0]
            if mode=="cal_copy": held["shifted"]=capture([0,0,0,1,0],"new")
            if mode=="held_copy":
                held["shifted"]=copy.deepcopy(held["same_family"]);held["shifted"]["capture_id"]="new"
            if mode=="contiguous":held["shifted"]=capture([2,2,1],"copy")
            if mode=="manifest":held["shifted"]["manifest"]["backend"]="other"
            with self.subTest(mode=mode),self.assertRaises(ValueError):
                evaluate_study(self.plan,plan_sha256(self.plan),self.cal,held)
    def test_tampered_policy_rehashed_refusal(self):
        p=copy.deepcopy(self.plan);p["policy_plan"]["selected_window"]=64
        with self.assertRaises(ValueError): evaluate_study(p,plan_sha256(p),self.cal,self.held)
    def test_e2_shadow_supported_and_nonuniform_explicit_hold(self):
        for sizes in ([4]*4,[4,4,4,8]):
            cal=copy.deepcopy(self.cal);held=copy.deepcopy(self.held)
            for c in [cal]+list(held.values()):c["manifest"]["layers"][0]["expert_bytes"]=sizes
            p=freeze_study(cal,held,hot_bytes=4,warm_bytes=12,reference_sha256="b"*64)
            r=evaluate_study(p,plan_sha256(p),cal,held)
            expected="LOGICAL_SHADOW_ONLY" if len(set(sizes))==1 else "HELD_NONUNIFORM_SHADOW_EXPERT_BYTES"
            self.assertEqual(r["holdouts"]["shifted"]["shadow"]["0"]["status"],expected)


if __name__=="__main__":
    unittest.main()
