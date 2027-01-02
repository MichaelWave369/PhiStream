"""Original tiny packed bytes and dense math oracle independent of reader."""
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

from scripts.pocketrotor_routed_parity import FIXTURE, freeze_plan, plan_sha256, qualify_fixture
from test_pocketrotor_routed_plan import descriptor


class RoutedFixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"fixture.safetensors"
        self.gates=[[(i+1+j)/32 for j in range(8)] for i in range(3)]
        self.downs=[[(2*i+1+j)/32 for j in range(4)] for i in range(3)]
        self.gate_bytes=[struct.pack("<8f",*x) for x in self.gates]
        self.down_bytes=[struct.pack("<4f",*x) for x in self.downs]
        header=json.dumps({"gate_up":{"dtype":"F32","shape":[3,4,2],"data_offsets":[0,96]},
                           "down":{"dtype":"F32","shape":[3,2,2],"data_offsets":[96,144]}}).encode()
        self.payload_start=8+len(header)
        self.original=struct.pack("<Q",len(header))+header+b"".join(self.gate_bytes+self.down_bytes)
        self.path.write_bytes(self.original)
        self.sha=sha256(self.original).hexdigest()
        self.hidden=[.5,-.25]
    def oracle(self,ids,coeff):
        def mv(m,x): return [sum(a*b for a,b in zip(m[i:i+len(x)],x))
                              for i in range(0,len(m),len(x))]
        out=[0.,0.]
        for expert,w in zip(ids,coeff):
            q=mv(self.gates[expert],self.hidden)
            activated=[q[i]/(1+math.exp(-q[i]))*q[i+2] for i in range(2)]
            value=mv(self.downs[expert],activated)
            out=[a+b*w for a,b in zip(out,value)]
        return out
    def run_case(self,ids,coeff,*,expected=None):
        entries=[]
        for expert in ids:
            d=descriptor(expert)
            d["gate_up"]["sha256"]=sha256(self.gate_bytes[expert]).hexdigest()
            d["down"]["sha256"]=sha256(self.down_bytes[expert]).hexdigest()
            entries.append(d)
        oracle=self.oracle(ids,coeff) if expected is None else expected
        plan=freeze_plan(kind=FIXTURE,checkpoint_sha256=self.sha,shard_sha256=self.sha,
                         oracle_sha256="c"*64,hidden_width=2,intermediate_width=2,
                         expert_count=3,selection=entries,hidden=self.hidden,
                         coefficients=coeff,reference=oracle,host_budget=64,
                         device_budget=64,max_matrix_bytes=32)
        return qualify_fixture(self.path,plan,plan_sha256(plan),hidden=self.hidden,
                               coefficients=coeff,reference=oracle,approve_fixture=True)
    def test_multiple_orders_zero_unnormalized_and_selected_only(self):
        for ids,coeff in (([2,0],[0.,2.]),([1],[1.5]),([0,2,1],[.1,.2,.3])):
            with self.subTest(ids=ids):
                result,receipt=self.run_case(ids,coeff)
                for a,b in zip(result.tolist(),self.oracle(ids,coeff)):
                    self.assertAlmostEqual(a,b,places=6)
                self.assertEqual([r["expert"] for r in receipt["selected_slice_reads"]],
                                 [i for i in ids for _ in range(2)])
                self.assertEqual(receipt["phase07a_receipt"]["submitted_copies"],2*len(ids))
                self.assertEqual(receipt["status"],"SYNTHETIC_CPU_ROUTED_ONLY_PARITY")
                self.assertFalse(receipt["full_shard_hash_verified_during_selected_io"])
                self.assertFalse(receipt["native_checkpoint_executed"])
                self.assertEqual(receipt["field_acceptance"],"HELD_FIELD")
                self.assertEqual(self.path.read_bytes(),self.original)
    def test_unselected_corruption_not_read_selected_corruption_refused(self):
        changed=bytearray(self.original);changed[self.payload_start+32]^=1
        self.path.write_bytes(changed)
        self.run_case([2,0],[.3,.6])
        self.assertEqual(self.path.read_bytes(),bytes(changed))
        changed[self.payload_start+64]^=1
        self.path.write_bytes(changed)
        with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
            self.run_case([2,0],[.3,.6])
    def test_truncation_and_reference_mismatch(self):
        with self.assertRaises(AssertionError):
            self.run_case([2,0],[.3,.6],expected=[3.,4.])
        self.path.write_bytes(self.original[:-1])
        with self.assertRaises(ValueError): self.run_case([2,0],[.3,.6])


if __name__=="__main__":
    unittest.main()
