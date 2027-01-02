from hashlib import sha256
import json
import math
import struct
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.pocketrotor_resident_cache import freeze_cache_contract, FixtureResidentCache, _clone_pair
from scripts.pocketrotor_routed_parity import FIXTURE, freeze_plan, plan_sha256
from test_pocketrotor_routed_plan import descriptor
from phistream.pocketrotor_packed import SCHEMA
from phistream.pocketrotor_tiers import replay_tiers


class ResidentCacheTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"fixture.safetensors"
        self.gate=[[(i+1+j)/32 for j in range(8)] for i in range(3)]
        self.down=[[(i+2+j)/32 for j in range(4)] for i in range(3)]
        g=[struct.pack("<8f",*row) for row in self.gate]
        d=[struct.pack("<4f",*row) for row in self.down]
        header=json.dumps({"gate_up":{"dtype":"F32","shape":[3,4,2],"data_offsets":[0,96]},
                           "down":{"dtype":"F32","shape":[3,2,2],"data_offsets":[96,144]}}).encode()
        self.payload_start=8+len(header)
        self.original=struct.pack("<Q",len(header))+header+b"".join(g+d)
        self.path.write_bytes(self.original)
        self.sha=sha256(self.original).hexdigest()
        self.catalog=[descriptor(i) for i in range(3)]
        for i,row in enumerate(self.catalog):
            row["gate_up"]["sha256"]=sha256(g[i]).hexdigest()
            row["down"]["sha256"]=sha256(d[i]).hexdigest()
        self.hidden=[.5,-.25]
    def oracle(self,ids,coeff):
        def mv(m,x):
            return [sum(a*b for a,b in zip(m[i:i+len(x)],x))
                    for i in range(0,len(m),len(x))]
        out=[0.,0.]
        for i,c in zip(ids,coeff):
            q=mv(self.gate[i],self.hidden)
            z=[q[j]/(1+math.exp(-q[j]))*q[j+2] for j in range(2)]
            out=[a+c*b for a,b in zip(out,mv(self.down[i],z))]
        return out
    def create(self,hot=48,warm=96,scratch=192):
        c=freeze_cache_contract(checkpoint_sha256=self.sha,oracle_sha256="b"*64,
                hidden_width=2,intermediate_width=2,expert_count=3,catalog=self.catalog,
                hot_budget=hot,warm_budget=warm,scratch_budget=scratch,host_budget=64,
                device_budget=64,max_matrix_bytes=32)
        cache=FixtureResidentCache(self.path,c,plan_sha256(c),approve_fixture=True)
        self.addCleanup(cache.close)
        return cache
    def event(self,cache,ids,coeff=None,wrong=False):
        coeff=coeff if coeff is not None else [.2]*len(ids)
        ref=[9.,9.] if wrong else self.oracle(ids,coeff)
        p=freeze_plan(kind=FIXTURE,checkpoint_sha256=self.sha,shard_sha256=self.sha,
                oracle_sha256="b"*64,hidden_width=2,intermediate_width=2,expert_count=3,
                selection=[self.catalog[i] for i in ids],hidden=self.hidden,
                coefficients=coeff,reference=ref,host_budget=64,device_budget=64,max_matrix_bytes=32)
        return cache.run(p,plan_sha256(p),hidden=self.hidden,coefficients=coeff,
                         reference=ref,approve_fixture=True)
    def test_recency_matches_phase05a_pre_event_and_independent_copies(self):
        groups=[[2,0],[2,0],[1,2],[2,0],[0,1]]
        # Tier replay requires sorted set representation, executor retains order.
        capture=dict(schema=SCHEMA,capture_id="fixture",
                     manifest=dict(checkpoint_sha256=self.sha,backend="fixture",
                                   layers=[dict(id=0,top_k=2,expert_bytes=[48]*3)]),
                     events=[dict(token=i,layer=0,experts=sorted(g)) for i,g in enumerate(groups)])
        cache=self.create()
        total_hot=total_warm=total_cold=raw=0
        for i,group in enumerate(groups):
            result,r=self.event(cache,group,[0.,2.])
            for a,b in zip(result.tolist(),self.oracle(group,[0.,2.])):
                self.assertAlmostEqual(a,b,places=6)
            result.fill_(999.)  # No mutation alias reaches either cache tier.
            self.assertEqual(r["selected_expert_ids"],group)
            self.assertEqual(r["actual_staging_logical_copy_bytes"],96)
            self.assertEqual(r["scratch_retained_tensor_bytes"],96)
            self.assertEqual(r["scratch_matrix_workspace_estimate_bytes"],192)
            self.assertLessEqual(r["cache"]["hot_bytes"],48)
            self.assertLessEqual(r["cache"]["warm_bytes"],96)
            self.assertFalse(r["gpu_placement_verified"])
            for key in set(cache._hot)&set(cache._warm):
                for hot,warm in zip(cache._hot[key],cache._warm[key]):
                    self.assertNotEqual(hot.data_ptr(),warm.data_ptr())
            total_hot+=r["hot_hits"];total_warm+=r["warm_hits"];total_cold+=r["cold_misses"]
            raw+=r["actual_cold_source_payload_bytes"]
        model=replay_tiers(capture,48,96)["runs"][0]
        self.assertEqual((total_hot,total_warm,total_cold),
                         (model["hot_hits"],model["warm_hits"],model["cold_misses"]))
        self.assertEqual(raw,model["cold_to_host_bytes"])
        self.assertEqual(cache.stats()["hot_bytes"],model["final_hot_bytes"])
        self.assertEqual(cache.stats()["warm_bytes"],model["final_warm_bytes"])
        self.assertEqual(self.path.read_bytes(),self.original)
    def test_zero_tiny_and_oversized_bypass(self):
        for budget in (0,47):
            c=self.create(budget,budget)
            for _ in range(2):
                _,r=self.event(c,[0,1])
                self.assertEqual(r["cold_misses"],2)
                self.assertEqual(r["cache"]["hot_bytes"],0)
                self.assertEqual(r["cache"]["warm_bytes"],0)
    def test_scratch_refused_before_payload_and_invalidated(self):
        c=self.create(scratch=191)
        with patch.object(c._source,"read_matrix",side_effect=AssertionError("no reads")):
            with self.assertRaises(MemoryError): self.event(c,[0,1])
        self.assertTrue(c.stats()["invalidated"])
        self.assertEqual(c.stats()["hot_bytes"],0)
        with self.assertRaises(RuntimeError):self.event(c,[0,1])
    def test_stale_identity_and_failed_reference_clear_retained(self):
        c=self.create();self.event(c,[0,1])
        with self.assertRaises(AssertionError):self.event(c,[0,1],wrong=True)
        self.assertTrue(c.stats()["invalidated"])
        self.assertEqual(c.stats()["hot_bytes"]+c.stats()["warm_bytes"],0)
        c=self.create();self.event(c,[0,1])
        self.path.write_bytes(self.original+b"x")
        with self.assertRaises(ValueError):self.event(c,[0,1])
        self.assertTrue(c.stats()["invalidated"])
        self.assertEqual(c.stats()["hot_bytes"]+c.stats()["warm_bytes"],0)
    def test_stale_descriptor_and_commit_copy_failure_invalidate(self):
        c=self.create();self.event(c,[0,1])
        self.catalog[0]["down"]["sha256"]="e"*64
        with patch.object(c._source,"read_matrix",side_effect=AssertionError("no reads")):
            with self.assertRaisesRegex(ValueError,"Stale or changed expert descriptor"):
                self.event(c,[0,1])
        self.assertTrue(c.stats()["invalidated"])
        self.catalog[0]["down"]["sha256"]=sha256(struct.pack("<4f",*self.down[0])).hexdigest()
        c=self.create();self.event(c,[0,1])
        calls=[]
        def fail_commit(pair):
            calls.append(1)
            if len(calls)==2: raise RuntimeError("commit clone failure")
            return _clone_pair(pair)
        with patch("scripts.pocketrotor_resident_cache._clone_pair",side_effect=fail_commit):
            with self.assertRaisesRegex(RuntimeError,"commit clone failure"):self.event(c,[2,0])
        self.assertEqual(len(calls),2)
        self.assertEqual(c.stats()["hot_bytes"]+c.stats()["warm_bytes"],0)
        self.assertTrue(c.stats()["invalidated"])
    def test_selected_corruption_and_copy_failure_never_commit(self):
        changed=bytearray(self.original);changed[self.payload_start+64]^=1
        self.path.write_bytes(changed)
        c=self.create();self.event(c,[0,1])
        with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):self.event(c,[2,0])
        self.assertEqual(c.stats()["hot_bytes"]+c.stats()["warm_bytes"],0)
        self.assertTrue(c.stats()["invalidated"])
        self.path.write_bytes(self.original)
        c=self.create();self.event(c,[0,1])
        with patch("scripts.pocketrotor_resident_cache._clone_pair",side_effect=RuntimeError("copy failure")):
            with self.assertRaisesRegex(RuntimeError,"copy failure"):self.event(c,[0,1])
        self.assertTrue(c.stats()["invalidated"])
        self.assertEqual(c.stats()["hot_bytes"]+c.stats()["warm_bytes"],0)


if __name__=="__main__":
    unittest.main()
