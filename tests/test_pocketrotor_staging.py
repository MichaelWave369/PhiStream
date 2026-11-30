import unittest
from unittest.mock import patch

import torch

from phistream.pocketrotor_staging import MatrixStagingPool


class StagingTests(unittest.TestCase):
    def pool(self, device="cpu"):
        return MatrixStagingPool(elements=12, slots=2, host_budget=96,
                                 device_budget=96, device=device)

    def exercise(self, device):
        a = torch.arange(6, dtype=torch.float32).view(2, 3)
        b = torch.arange(12, dtype=torch.float32).view(3, 4)
        x = torch.tensor([1., 2., 3.], device=device)
        y = torch.ones(4, device=device)
        with self.pool(device) as pool:
            pool.stage(0, a)
            pool.stage(1, b)
            expected = a.to(device).mv(x)
            a.zero_()  # staging owns a copy; caller may reuse source
            first = pool.matvec(0, x)
            torch.testing.assert_close(first, expected, rtol=0, atol=0)
            torch.testing.assert_close(pool.matvec(1, y), b.to(device).mv(y),
                                       rtol=0, atol=0)
            pool.stage(0, b)
            pool.discard(0)
            stats = pool.stats()
            self.assertEqual(stats["submitted_logical_copy_bytes"], 120)
            self.assertEqual(stats["consumed"], 2)
            self.assertEqual(stats["discarded"], 1)
            self.assertEqual(stats["occupied_slots"], 0)
            torch.testing.assert_close(first, expected, rtol=0, atol=0)
        self.assertTrue(pool.stats()["closed"])

    def test_cpu_actual_copy_and_parity(self):
        self.exercise("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA operator test")
    def test_cuda_actual_copy_and_parity(self):
        self.exercise("cuda")

    def test_budget_before_allocations(self):
        with patch("torch.empty", side_effect=AssertionError("must not allocate")):
            with self.assertRaises(MemoryError):
                MatrixStagingPool(elements=12, slots=2, host_budget=95, device_budget=96)
            with self.assertRaises(ValueError):
                MatrixStagingPool(elements=True, host_budget=96, device_budget=96)

    def test_ownership_and_bad_input(self):
        with self.pool() as pool:
            m = torch.ones(2, 3)
            pool.stage(0, m)
            with self.assertRaises(RuntimeError):
                pool.stage(0, m)
            with self.assertRaises(ValueError):
                pool.matvec(0, torch.ones(2))
            with self.assertRaises(ValueError):
                pool.stage(1, torch.ones(4, 4))
            with self.assertRaises(ValueError):
                pool.stage(1, m.T)
            self.assertEqual(pool.stats()["occupied_slots"], 1)
            pool.discard(0)
            with self.assertRaises(RuntimeError):
                pool.matvec(0, torch.ones(3))
            pool.stage(0, m)
            self.assertEqual(pool.matvec(0, torch.ones(3)).tolist(), [3., 3.])

    def test_failure_invalidates_pool(self):
        with self.pool() as pool:
            pool.stage(0, torch.ones(2, 3))
            with patch("torch.mv", side_effect=RuntimeError("fixture failure")):
                with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                    pool.matvec(0, torch.ones(3))
            self.assertTrue(pool.stats()["invalidated"])
            with self.assertRaises(RuntimeError):
                pool.stage(1, torch.ones(2, 3))

    def test_closed_pool_and_no_cuda_fallback(self):
        pool = self.pool()
        pool.close()
        pool.close()
        with self.assertRaises(RuntimeError):
            pool.stage(0, torch.ones(2, 3))
        with patch("torch.cuda.is_available", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                self.pool("cuda")


if __name__ == "__main__":
    unittest.main()
