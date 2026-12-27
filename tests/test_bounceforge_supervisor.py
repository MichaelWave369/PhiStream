"""CPU rehearsal and synthetic receipt review; never actual GPU evidence."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from phistream_bounceforge import supervisor as s
from phistream_bounceforge import cuda_qualify as cuda


def synthetic_pass():
    r=cuda.plan()
    o={"index":0,"name":cuda.DEVICE_NAME,"compute_capability":[12,0],"free_bytes":4*cuda.GIB,
       "total_bytes":12*cuda.GIB,"reported_device_total_bytes":12*cuda.GIB,
       "process_allocated_bytes":0,"process_reserved_bytes":0}
    maxima={k:0.0 for k in s.METRIC_KEYS}
    stress={"baseline":True,"anc":True}
    r.update({"status":"PASS_BOUNDED_CUDA_FIXTURE","cuda_probed":True,"cuda_fixture_started":True,
              "operator_declared_wavelab":True,"operator_declared_quiescent":True,
              "torch_version":"synthetic-test","source_sha256":cuda.source_digests(),
              "initial_observation":dict(o),"pre_fixture_observation":dict(o),"post_fixture_observation":dict(o),
              "fixture_wall_seconds":1.0,"torch_peak_allocated_bytes":cuda.MIB,
              "torch_peak_reserved_bytes":2*cuda.MIB,
              "cpu_parity":{"schema":"bounceforge.torch.cpu.parity.v1","status":"PASS_SYNTHETIC_CPU_PARITY",
                            "backend":"torch-cpu","device":"CPU","dtype":"float64","torch_version":"synthetic-test",
                            "arms":2,"updates_per_arm":4,"rtol":1e-9,"atol":1e-11,
                            "max_abs_differences":maxima,"clipping_stress_exercised":stress,
                            "cuda_probed":False,"authority":s.AUTHORITY},
              "cuda_fixture":{"comparison":"SAME_CPU_NUMPY_REFERENCE_AS_CPU_PARITY",
                              "max_abs_differences":maxima,"clipping_stress_exercised":stress}})
    r["post_fixture_observation"]["process_reserved_bytes"]=cuda.MIB
    return r


class SupervisorTests(unittest.TestCase):
    def test_plan_stdlib_no_gpu_path_and_approval(self):
        p=subprocess.run([sys.executable,"-S","-m","phistream_bounceforge.supervisor","plan"],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertFalse(json.loads(p.stdout)["gpu_launch_enabled"])
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                s.rehearse(d,approved=False)
            p=subprocess.run([sys.executable,"-S","-m","phistream_bounceforge.supervisor","rehearse","--workspace",d],
                             capture_output=True,text=True)
            self.assertEqual(p.returncode,2)
            self.assertEqual(list(Path(d).iterdir()),[])

    def test_actual_cpu_rehearsal(self):
        with tempfile.TemporaryDirectory() as d:
            report=s.rehearse(d,approved=True)
            self.assertEqual(report["status"],"CPU_REHEARSAL_VERIFIED",report)
            self.assertTrue(report["checkpoint_replay_passed"])
            self.assertFalse(report["gpu_authorized"])
            self.assertEqual(report["event_count"],22)
            root=Path(d)/report["supervisor_id"]
            self.assertEqual(json.loads((root/"supervisor.json").read_text()),report)
            self.assertTrue((root/"stdout.log").is_file())
            self.assertTrue((root/"worker"/report["worker_run_id"]/"anc_weights.npz").is_file())
            weights=root/"worker"/report["worker_run_id"]/"anc_weights.npz"
            weights.write_bytes(weights.read_bytes()+b"changed")
            with self.assertRaises(ValueError):s._verify_worker(root)


    def test_timeout_failure_and_rejection_never_pass(self):
        with tempfile.TemporaryDirectory() as d:
            for effect,status in ((subprocess.TimeoutExpired("synthetic",60),"CPU_REHEARSAL_TIMEOUT"),
                                  (KeyboardInterrupt(),"CPU_REHEARSAL_INTERRUPTED"),
                                  (3,"CPU_REHEARSAL_CHILD_FAILED"),(0,"CPU_REHEARSAL_REJECTED")):
                kwargs={"side_effect":effect} if isinstance(effect,BaseException) else {"return_value":effect}
                with patch.object(s,"_run_child",**kwargs):
                    report=s.rehearse(d,approved=True)
                self.assertEqual(report["status"],status)
                self.assertFalse(report["checkpoint_replay_passed"])
                self.assertFalse(report["gpu_launch_enabled"])
                self.assertEqual(json.loads((Path(d)/report["supervisor_id"]/"supervisor.json").read_text()),report)
            self.assertEqual(len(list(Path(d).iterdir())),4)

    def test_structural_review_never_authority(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"synthetic.json"
            path.write_text(json.dumps(synthetic_pass()),encoding="utf-8")
            before=path.read_bytes()
            result=s.review_qualification(path)
            self.assertEqual(result["status"],"R005_RECORD_CONSISTENT_REVIEW_REQUIRED")
            self.assertFalse(result["hardware_attested"])
            self.assertFalse(result["receipt_authenticity_verified"])
            self.assertFalse(result["numerical_parity_replayed"])
            self.assertFalse(result["gpu_authorized"])
            self.assertEqual(path.read_bytes(),before)

    def test_bad_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"synthetic.json"
            for mutate in (
                lambda r:r.update(status="BLOCKED"),
                lambda r:r.update(automatic_training_authorized=True),
                lambda r:r.update(command="run"),
                lambda r:r["source_sha256"].update({"model.py":"0"*64}),
                lambda r:r["pre_fixture_observation"].update(free_bytes=1),
                lambda r:r["post_fixture_observation"].update(free_bytes=0),
                lambda r:r.update(torch_peak_reserved_bytes=cuda.ALLOCATOR_CAP_BYTES+1),
                lambda r:r["cuda_fixture"]["max_abs_differences"].update(logits=float("nan")),
                lambda r:r["cpu_parity"].update(status="FAIL"),
                lambda r:r["cuda_fixture"]["clipping_stress_exercised"].update(anc=False),
                lambda r:r["post_fixture_observation"].update(index=1),
            ):
                r=synthetic_pass();mutate(r)
                p.write_text(json.dumps(r),encoding="utf-8")
                with self.assertRaises(ValueError):s.review_qualification(p)

if __name__=="__main__":
    unittest.main()
