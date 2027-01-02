from copy import deepcopy
import unittest
from scripts.pocketrotor_e5_pilot import MODEL_REVISION, EXPECTED_CHECKPOINT_SHA256
from scripts.pocketrotor_routed_parity import FIXTURE, NATIVE, freeze_plan, plan_sha256, qualify_fixture


def descriptor(expert, native=False):
    prefix = "model.layers.0.block_sparse_moe.experts." if native else ""
    return {"expert_id": expert,
            "gate_up": {"tensor": prefix + ("gate_up_proj" if native else "gate_up"),
                        "expert": expert, "shape": [4, 2], "dtype": "F32", "sha256": "a"*64},
            "down": {"tensor": prefix + ("down_proj" if native else "down"),
                     "expert": expert, "shape": [2,2], "dtype": "F32", "sha256": "b"*64}}


def args(native=False):
    ids = [7,0,2,4,1,6,5,3] if native else [2,0]
    sha = EXPECTED_CHECKPOINT_SHA256 if native else "c"*64
    return dict(kind=NATIVE if native else FIXTURE, checkpoint_sha256=sha,
                shard_sha256=sha, oracle_sha256="d"*64, hidden_width=2,
                intermediate_width=2, expert_count=32 if native else 3,
                selection=[descriptor(i,native) for i in ids], hidden=[.5,-.25],
                coefficients=[0.,2.] if not native else [1.]*8, reference=[1.,2.],
                host_budget=64, device_budget=64, max_matrix_bytes=32,
                native_runtime_source_sha256="e"*64 if native else None,
                checkpoint_revision=MODEL_REVISION if native else None)


class RoutedPlanTests(unittest.TestCase):
    def test_frozen_fixture_order_and_accounting(self):
        a=args()
        plan=freeze_plan(**a)
        self.assertEqual([s["expert_id"] for s in plan["selection"]], [2,0])
        self.assertEqual(plan["selected_source_bytes"],96)
        self.assertEqual(plan["selected_execution_bytes"],96)
        self.assertEqual(plan["retained_pool_bytes_per_tier"],64)
        self.assertEqual(plan["field_acceptance"],"HELD_FIELD")
        a["selection"].reverse()
        self.assertNotEqual(plan_sha256(plan),plan_sha256(freeze_plan(**a)))
    def test_native_plan_is_not_executable_even_with_flag(self):
        plan=freeze_plan(**args(True))
        self.assertEqual(plan["status"],"HELD_FIELD")
        self.assertFalse(plan["source_authentication_verified"])
        with self.assertRaises(ValueError):
            qualify_fixture("does-not-exist",plan,plan_sha256(plan),
                            hidden=[],coefficients=[],reference=[],approve_fixture=True)
    def test_stale_and_invalid_plan_refusals(self):
        for key,value in (("hidden_width",True),("intermediate_width",0),("expert_count",2),
                          ("kind","unknown"),("oracle_sha256","bad"),("hidden",[float("nan"),0]),
                          ("coefficients",[-1.,1.]),("coefficients",[float("nan"),1.]),("reference",[float("inf"),0]),
                          ("hidden",[10**500,1]),("checkpoint_sha256","0"*64)):
            with self.subTest(key=key):
                a=args(); a[key]=value
                with self.assertRaises(ValueError): freeze_plan(**a)
        for key,value in (("host_budget",63),("device_budget",63),("max_matrix_bytes",31)):
            a=args(); a[key]=value
            with self.assertRaises(MemoryError): freeze_plan(**a)
        for mode in ("duplicate","expert","dtype","layout","extra"):
            a=args()
            if mode=="duplicate": a["selection"][1]=deepcopy(a["selection"][0])
            if mode=="expert": a["selection"][0]["down"]["expert"]=0
            if mode=="dtype": a["selection"][0]["down"]["dtype"]="Q4"
            if mode=="layout": a["selection"][0]["gate_up"]["shape"]=[2,4]
            if mode=="extra": a["selection"][0]["down"]["bad"]=0
            with self.assertRaises(ValueError): freeze_plan(**a)
    def test_no_io_before_approval_device_and_digest(self):
        plan=freeze_plan(**args())
        for approval,device,digest,exc in (
            (False,"cpu",plan_sha256(plan),PermissionError),
            (True,"cuda",plan_sha256(plan),ValueError),
            (True,"cpu","0"*64,ValueError),
        ):
            with self.assertRaises(exc):
                qualify_fixture("does-not-exist",plan,digest,hidden=[],coefficients=[],
                                reference=[],approve_fixture=approval,device=device)


if __name__=="__main__":
    unittest.main()
