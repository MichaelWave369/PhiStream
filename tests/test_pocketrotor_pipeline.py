from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch

from phistream.pocketrotor_file_source import FilePocketSource, MatrixPocket
from phistream.pocketrotor_pipeline import MatrixJob, compare_schedules


class RotatingPipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "weights.safetensors"
        a = struct.pack("<4f", 1, 2, 3, 4)
        b = struct.pack("<4f", 5, 6, 7, 8)
        header = json.dumps({"packed": {"dtype": "F32", "shape": [2,2,2],
                                       "data_offsets": [0,32]}}).encode()
        self.path.write_bytes(struct.pack("<Q", len(header))+header+a+b)
        self.source = FilePocketSource(self.path, max_matrix_bytes=16)
        self.jobs = [
            MatrixJob(MatrixPocket("packed",(2,2),"F32",sha256(raw).hexdigest(),i),
                      torch.tensor([1.,2.]), torch.tensor(expected))
            for i, raw, expected in ((0,a,[5.,11.]), (1,b,[17.,23.]), (0,a,[5.,11.]))
        ]

    def run_comparison(self, jobs=None, **kwargs):
        params = dict(host_budget=32, device_budget=32,
                      approve_local_execution=True)
        params.update(kwargs)
        return compare_schedules(self.source, self.jobs if jobs is None else jobs,
                                 **params)

    def test_cpu_parity_equal_budgets_and_balanced_order(self):
        before = self.path.read_bytes()
        report = self.run_comparison()
        self.assertEqual(report["status"], "LOCAL_MATRIX_SCHEDULE_PARITY_PASSED")
        self.assertEqual([r["order"] for r in report["rounds"]],
                         [["sequential","rotating"],["rotating","sequential"]])
        for round in report["rounds"]:
            self.assertTrue(round["cross_schedule_parity"])
            for trial in round["trials"]:
                self.assertEqual(trial["preallocated_host_bytes"], 32)
                self.assertEqual(trial["preallocated_execution_bytes"], 32)
                self.assertEqual(trial["submitted_logical_copy_bytes"], 48)
                self.assertEqual(trial["logical_source_payload_bytes"], 48)
                self.assertEqual(trial["consumed"], 3)
                self.assertEqual(trial["occupied_slots"], 0)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertFalse(report["overlap_verified"])
        json.dumps(report, allow_nan=False)

    def test_actual_submission_order(self):
        events = []
        original = self.source.stage
        from phistream.pocketrotor_staging import MatrixStagingPool
        matvec = MatrixStagingPool.matvec
        def stage(pool, index, pocket):
            events.append(("stage", index))
            original(pool, index, pocket)
        def consume(pool, index, vector):
            events.append(("compute", index))
            return matvec(pool, index, vector)
        with patch.object(self.source, "stage", side_effect=stage):
            with patch.object(MatrixStagingPool, "matvec", new=consume):
                self.run_comparison()
        self.assertEqual(events[:6], [("stage",0),("compute",0),("stage",1),
                                      ("compute",1),("stage",0),("compute",0)])
        self.assertEqual(events[6:12], [("stage",0),("stage",1),("compute",0),
                                        ("stage",0),("compute",1),("compute",0)])

    def test_single_job_and_even_job_count(self):
        for count in (1, 2):
            result = self.run_comparison(self.jobs[:count])
            self.assertEqual(result["jobs"], count)
            for round in result["rounds"]:
                for trial in round["trials"]:
                    self.assertEqual(trial["consumed"], count)

    def test_approval_budget_and_validation_before_read(self):
        with patch.object(self.source, "read_matrix",
                          side_effect=AssertionError("must not read")):
            with self.assertRaises(PermissionError):
                self.run_comparison(approve_local_execution=False)
            with self.assertRaises(MemoryError):
                self.run_comparison(host_budget=31)
            with self.assertRaises(ValueError):
                self.run_comparison([])
            bad = MatrixJob(self.jobs[0].pocket, torch.ones(3), torch.ones(2))
            with self.assertRaises(ValueError):
                self.run_comparison([bad])

    def test_reference_mismatch_and_corruption_fail_closed(self):
        wrong = MatrixJob(self.jobs[0].pocket, self.jobs[0].vector, torch.zeros(2))
        with self.assertRaises(AssertionError):
            self.run_comparison([wrong])
        with self.path.open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"\xff")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.run_comparison()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA operator test")
    def test_cuda_parity(self):
        report = self.run_comparison(device="cuda")
        for round in report["rounds"]:
            for trial in round["trials"]:
                self.assertTrue(trial["cuda_async_copy_requested"])


if __name__ == "__main__":
    unittest.main()
