from copy import deepcopy
import unittest
from scripts.pocketrotor_resident_cache import freeze_cache_contract, FixtureResidentCache
from scripts.pocketrotor_routed_parity import plan_sha256
from test_pocketrotor_routed_plan import descriptor


def contract_args():
    return dict(checkpoint_sha256="a"*64,oracle_sha256="b"*64,hidden_width=2,
                intermediate_width=2,expert_count=3,catalog=[descriptor(i) for i in range(3)],
                hot_budget=48,warm_budget=96,scratch_budget=192,host_budget=64,
                device_budget=64,max_matrix_bytes=32)


class CacheContractTests(unittest.TestCase):
    def test_catalog_snapshot_and_zero_tiers(self):
        arg=contract_args(); arg["hot_budget"]=arg["warm_budget"]=0
        c=freeze_cache_contract(**arg)
        self.assertEqual(c["policy"],"recency")
        self.assertEqual(c["field_acceptance"],"HELD_FIELD")
        self.assertEqual(c["hot_budget"],0)
        before=plan_sha256(c)
        arg["catalog"][0]["down"]["sha256"]="c"*64
        self.assertEqual(plan_sha256(c),before)
    def test_bad_budgets_catalog_and_no_io_gate(self):
        for k,v in (("hot_budget",-1),("warm_budget",True),("scratch_budget",0),
                    ("hot_budget",16*1024**2+1),("catalog",[descriptor(0)])):
            arg=contract_args(); arg[k]=v
            with self.assertRaises(ValueError): freeze_cache_contract(**arg)
        arg=contract_args(); arg["catalog"].reverse()
        with self.assertRaises(ValueError): freeze_cache_contract(**arg)
        c=freeze_cache_contract(**contract_args())
        for approve,dev,digest,exc in (
            (False,"cpu",plan_sha256(c),PermissionError),
            (True,"cuda",plan_sha256(c),ValueError),
            (True,"cpu","0"*64,ValueError),
        ):
            with self.assertRaises(exc):
                FixtureResidentCache("no-such-file",c,digest,approve_fixture=approve,device=dev)


if __name__=="__main__":
    unittest.main()
