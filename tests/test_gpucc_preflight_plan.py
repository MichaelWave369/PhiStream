import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("gpucc_plan", Path(__file__).resolve().parents[1] / "scripts" / "gpucc_preflight_plan.py")
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)

class GPUCompilePlanTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(schema="PHI_GPU_COMPILE_PREFLIGHT_V1",
                         upstream_commit="a"*40, gpu="RTX 5070",
                         environment="wsl2-x86_64", driver="1.2",
                         cuda_toolkit="12.8", free_vram_mib=4096,
                         source_reviewed=True)

    def test_valid_never_authorizes(self):
        result = plan.review(self.data)
        self.assertEqual(result["status"], "DECLARATION_ONLY")
        self.assertFalse(result["hardware_verified"])
        self.assertFalse(result["execution_authorized"])

    def test_invalid_fields(self):
        for key, value in [("free_vram_mib", True), ("free_vram_mib", -1),
                           ("gpu", []), ("environment", {}), ("upstream_commit", "main"),
                           ("source_reviewed", 1), ("driver", "/private/path")]:
            with self.subTest(key=key):
                result = plan.review(dict(self.data, **{key: value}))
                self.assertIn(key, result["errors"])
                self.assertFalse(result["execution_authorized"])

    def test_unknown_and_missing(self):
        self.assertEqual(plan.review(dict(self.data, secret="x"))["status"], "INVALID_DECLARATION")
        self.assertEqual(plan.review({})["status"], "INVALID_DECLARATION")

    def test_duplicate_keys(self):
        with self.assertRaises(ValueError):
            plan.unique_pairs([("a", 1), ("a", 2)])
