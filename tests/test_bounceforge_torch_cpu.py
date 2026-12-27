import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from phistream_bounceforge.__main__ import train, verified_model
from phistream_bounceforge.data import arrays, dataset
from phistream_bounceforge.event_bridge import inspect_recording


class BackendBoundaryTests(unittest.TestCase):
    def test_unavailable_backend_and_gate_failure_create_no_run(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"run-0123456789ab"
            args = (root, 6, 369, 369, 12, 2, 16, .003, 2)
            with patch.dict(sys.modules, {"phistream_bounceforge.torch_cpu": None}):
                with self.assertRaises(ImportError):
                    train(*args, backend="torch-cpu")
            self.assertFalse(root.exists())
            fake = types.ModuleType("phistream_bounceforge.torch_cpu")
            fake.TorchModel = fake.TorchAdam = None
            def reject():
                raise ArithmeticError("parity mismatch")
            fake.parity_gate = reject
            with patch.dict(sys.modules, {"phistream_bounceforge.torch_cpu": fake}):
                with self.assertRaises(ArithmeticError):
                    train(*args, backend="torch-cpu")
            self.assertFalse(root.exists())
            with self.assertRaises(ValueError):
                train(*args, backend="cuda")
            self.assertFalse(root.exists())

    def test_preflight_does_not_import_torch_and_parity_requires_approval(self):
        code = ("import sys; from phistream_bounceforge.__main__ import main;"
                "sys.argv=['bounce','preflight','--backend','torch-cpu'];main();"
                "assert 'torch' not in sys.modules")
        p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertFalse(json.loads(p.stdout)["training_started"])
        p = subprocess.run([sys.executable, "-m", "phistream_bounceforge", "torch-parity"],
                           capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "")
        self.assertIn("requires --approve", p.stderr)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "Torch not installed")
class NativeTorchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        cls.torch.set_num_threads(cls.previous_threads)

    def test_forward_autograd_adam_and_clipping_parity(self):
        from phistream_bounceforge.torch_cpu import parity_gate
        r = parity_gate()
        self.assertEqual(r["status"], "PASS_SYNTHETIC_CPU_PARITY")
        self.assertEqual(r["clipping_stress_exercised"], {"baseline": True, "anc": True})
        self.assertEqual(r["updates_per_arm"], 4)
        self.assertTrue(all(math.isfinite(v) for v in r["max_abs_differences"].values()))

    def test_paired_run_portable_checkpoints_and_replay(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)/"run-0123456789ab"
            r = train(root, 12, 369, 369, 12, 2, 16, .003, 5, backend="torch-cpu")
            reference = train(Path(d)/"run-123456789abc", 12, 369, 369, 12, 2, 16, .003, 5)
            self.assertEqual(r["backend"]["name"], "torch-cpu")
            self.assertEqual(r["backend"]["parity"]["status"], "PASS_SYNTHETIC_CPU_PARITY")
            self.assertIn("torch_cpu.py", r["source_sha256"])
            self.assertEqual(r["arms"]["baseline"]["initial_sha256"], r["arms"]["anc"]["initial_sha256"])
            self.assertEqual(r["arms"]["baseline"]["initial_sha256"], reference["arms"]["baseline"]["initial_sha256"])
            x,y = arrays(dataset()["holdout"])
            for arm in ("baseline","anc"):
                m=verified_model(root,arm)
                n=verified_model(Path(d)/"run-123456789abc",arm)
                for k in m.p:
                    np.testing.assert_allclose(m.p[k], n.p[k], rtol=1e-9, atol=1e-11)
                loss,acc=m.loss(x,y)
                self.assertTrue(np.isclose(loss,r["arms"][arm]["final"]["holdout_loss"],rtol=1e-10,atol=1e-12))
                self.assertEqual(acc,r["arms"][arm]["final"]["holdout_accuracy"])
                self.assertNotEqual(r["arms"][arm]["initial_sha256"],r["arms"][arm]["weights_sha256"])
            snap=inspect_recording(root)
            self.assertEqual(snap["status"],"RECORDED_COMPLETE_HASH_BOUND")
            self.assertEqual(snap["arms"]["anc"]["step"],12)
            self.assertFalse(snap["checkpoint_contents_verified"])

    def test_cpu_parameters_and_nonfinite_gradient_rejected(self):
        from phistream_bounceforge.torch_cpu import TorchModel, TorchAdam
        model=TorchModel(hidden=8)
        torch=self.torch
        self.assertTrue(all(v.device.type=="cpu" and v.dtype==torch.float64 for v in model.p.values()))
        grads={k: torch.zeros_like(v) for k,v in model.p.items()}
        grads["b"][0]=float("nan")
        initial=model.export_weights()
        with self.assertRaises(FloatingPointError):
            TorchAdam(model.p,.003).step(model.p,grads)
        for k,v in model.export_weights().items():
            np.testing.assert_array_equal(v,initial[k])


if __name__ == "__main__":
    unittest.main()
