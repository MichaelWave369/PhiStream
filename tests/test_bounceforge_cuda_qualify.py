"""Mocked policy tests only; never attest real GPU hardware."""
import json
import subprocess
import sys
import types
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch
from phistream_bounceforge import cuda_qualify as q


def obs():
    return {"index":0,"name":q.DEVICE_NAME,"compute_capability":[12,0],
            "total_bytes":12*q.GIB,"reported_device_total_bytes":12*q.GIB,
            "free_bytes":4*q.GIB,"process_allocated_bytes":0,"process_reserved_bytes":0}


def run(fake, **overrides):
    args={"probe_only":False,"approved":True,"confirmed_wavelab":True,"confirmed_quiescent":True}
    args.update(overrides)
    return q.run_qualification(fake,0,**args)


def fake_torch():
    f=Mock()
    f.__version__="synthetic-test"
    f.cuda.device.return_value=nullcontext()
    f.cuda.max_memory_allocated.return_value=1*q.MIB
    f.cuda.max_memory_reserved.return_value=2*q.MIB
    return f


def fake_fixture():
    f=types.ModuleType("phistream_bounceforge.torch_cpu")
    f._TorchFixtureModel=Mock()
    f.parity_gate=Mock(return_value={"status":"PASS_SYNTHETIC_CPU_PARITY"})
    f._compare_fixture=Mock(return_value=({"logits":0.0},{"baseline":True,"anc":True}))
    return f


class CudaPolicyTests(unittest.TestCase):
    def test_plan_no_torch_import_and_no_approval(self):
        p=subprocess.run([sys.executable,"-S","-m","phistream_bounceforge.cuda_qualify","plan"],
                         capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        r=json.loads(p.stdout)
        self.assertFalse(r["cuda_probed"])
        self.assertFalse(r["automatic_training_authorized"])
        for cmd, flags in (("probe",["--approve-probe"]),
                           ("qualify",["--approve-diagnostic"])):
            for partial in (flags,["--confirm-wavelab","--confirm-quiescent"]):
                p=subprocess.run([sys.executable,"-S","-m","phistream_bounceforge.cuda_qualify",cmd,
                                  "--device-index","0",*partial],capture_output=True,text=True)
                self.assertEqual(p.returncode,2)
                self.assertIn("explicit approval",p.stderr)
                self.assertEqual(p.stdout,"")

    def test_policy_boundaries(self):
        self.assertEqual(q.check_snapshot(obs(),0),[])
        for key,value in (("name","NVIDIA GeForce RTX 5060"),("name","NVIDIA GeForce RTX 5070 Laptop GPU"),
                          ("index",1),("total_bytes",8*q.GIB),("reported_device_total_bytes",16*q.GIB),
                          ("free_bytes",q.MIN_FREE_BYTES-1),("free_bytes",13*q.GIB),("free_bytes",True),
                          ("process_reserved_bytes",1),("process_allocated_bytes",1),("compute_capability",[])):
            s=obs();s[key]=value
            self.assertTrue(q.check_snapshot(s,0),(key,value))

    def test_confirmations_before_query(self):
        f=fake_torch()
        for key in ("approved","confirmed_wavelab","confirmed_quiescent"):
            with patch.object(q,"observe") as observe:
                with self.assertRaises(ValueError): run(f,**{key:False})
                observe.assert_not_called()

    def test_probe_never_imports_fixture_or_allocates(self):
        f=fake_torch()
        with patch.object(q,"observe",return_value=obs()),patch.dict(sys.modules,{"phistream_bounceforge.torch_cpu":None}):
            report=run(f,probe_only=True)
        self.assertEqual(report["status"],"OBSERVED_READY_FOR_REVIEW_ONLY")
        self.assertFalse(report["cuda_fixture_started"])
        self.assertFalse(report["exclusive_gpu_reservation_verified"])
        f.cuda.set_per_process_memory_fraction.assert_not_called()

    def test_blocked_initial_and_fresh_vram(self):
        f=fake_torch();fixture=fake_fixture()
        low=obs();low["free_bytes"]=q.MIN_FREE_BYTES-1
        with patch.dict(sys.modules,{"phistream_bounceforge.torch_cpu":fixture}):
            with patch.object(q,"observe",return_value=low):
                self.assertEqual(run(f)["status"],"BLOCKED")
                fixture.parity_gate.assert_not_called()
            with patch.object(q,"observe",side_effect=[obs(),low]):
                self.assertEqual(run(f)["status"],"BLOCKED")
                fixture.parity_gate.assert_called_once()
                fixture._compare_fixture.assert_not_called()
        f.cuda.set_per_process_memory_fraction.assert_not_called()

    def test_mocked_path_records_peaks_and_no_authority(self):
        f=fake_torch();fixture=fake_fixture();post=obs()
        post["free_bytes"]=3*q.GIB
        with patch.dict(sys.modules,{"phistream_bounceforge.torch_cpu":fixture}),patch.object(q,"observe",side_effect=[obs(),obs(),post]):
            report=run(f)
        self.assertEqual(report["status"],"PASS_BOUNDED_CUDA_FIXTURE")
        self.assertTrue(report["cuda_fixture_started"])
        self.assertFalse(report["automatic_training_authorized"])
        self.assertEqual(report["torch_peak_reserved_bytes"],2*q.MIB)
        f.cuda.set_per_process_memory_fraction.assert_called_once_with(q.ALLOCATOR_CAP_BYTES/(12*q.GIB),0)
        f.cuda.synchronize.assert_called_once_with(0)
        fixture._compare_fixture.assert_called_once()

    def test_mocked_post_reserve_and_peak_failure(self):
        for failure in ("reserve","peak"):
            f=fake_torch();fixture=fake_fixture();post=obs()
            if failure=="reserve": post["free_bytes"]=q.RESERVE_BYTES-1
            else: f.cuda.max_memory_reserved.return_value=q.ALLOCATOR_CAP_BYTES+1
            with patch.dict(sys.modules,{"phistream_bounceforge.torch_cpu":fixture}),patch.object(q,"observe",side_effect=[obs(),obs(),post]):
                report=run(f)
            self.assertEqual(report["status"],"BLOCKED")
            self.assertTrue(report["cuda_fixture_started"])

    def test_mocked_parity_failure_never_passes(self):
        f=fake_torch();fixture=fake_fixture()
        fixture._compare_fixture.side_effect=ArithmeticError("mismatch")
        with patch.dict(sys.modules,{"phistream_bounceforge.torch_cpu":fixture}),patch.object(q,"observe",side_effect=[obs(),obs()]):
            with self.assertRaises(ArithmeticError): run(f)


if __name__ == "__main__":
    unittest.main()
