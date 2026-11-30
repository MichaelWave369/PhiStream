from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch

from phistream.pocketrotor_file_source import FilePocketSource, MatrixPocket
from phistream.pocketrotor_staging import MatrixStagingPool


class FilePocketTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "fixture.safetensors"
        self.a = struct.pack("<6f", 1, 2, 3, 4, 5, 6)
        self.b = struct.pack("<6f", 7, 8, 9, 10, 11, 12)
        self.half = struct.pack("<4e", 1, 2, -3, 4)
        self.bfloat = struct.pack("<4H", 0x3f80, 0x4000, 0xc040, 0x4080)
        payloads = [("packed", "F32", [2, 2, 3], self.a+self.b),
                    ("half", "F16", [2, 2], self.half),
                    ("bfloat", "BF16", [2, 2], self.bfloat)]
        header, data = {}, bytearray()
        for name, dtype, shape, raw in payloads:
            start = len(data)
            data.extend(raw)
            header[name] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(data)])
        encoded = json.dumps(header).encode()
        self.path.write_bytes(struct.pack("<Q", len(encoded))+encoded+data)
        self.data_start = 8+len(encoded)
        self.source = FilePocketSource(self.path, max_matrix_bytes=24)

    def packed(self, expert=1, raw=None):
        return MatrixPocket("packed", (2,3), "F32",
                            sha256(self.b if raw is None else raw).hexdigest(), expert)

    def test_packed_slice_and_independent_owned_matrix(self):
        before = self.path.read_bytes()
        a = self.source.read_matrix(self.packed(0, self.a))
        b = self.source.read_matrix(self.packed())
        self.assertEqual(a.tolist(), [[1,2,3],[4,5,6]])
        self.assertEqual(b.tolist(), [[7,8,9],[10,11,12]])
        a.zero_()
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.source.read_matrix(self.packed(0, self.a))[0,0].item(), 1)

    def test_exact_half_and_bfloat_conversion(self):
        for name, dtype, raw in (("half","F16",self.half),
                                 ("bfloat","BF16",self.bfloat)):
            pocket = MatrixPocket(name, (2,2), dtype, sha256(raw).hexdigest())
            tensor = self.source.read_matrix(pocket)
            self.assertEqual(tensor.dtype, torch.float32)
            self.assertEqual(tensor.tolist(), [[1,2],[-3,4]])

    def test_file_to_compute_parity_and_slot_reuse(self):
        before = self.path.read_bytes()
        with MatrixStagingPool(slots=2, elements=6, host_budget=48,
                               device_budget=48) as pool:
            self.source.stage(pool, 0, self.packed(0, self.a))
            self.source.stage(pool, 1, self.packed())
            vector = torch.tensor([1.,2.,3.])
            self.assertEqual(pool.matvec(0, vector).tolist(), [14.,32.])
            self.assertEqual(pool.matvec(1, vector).tolist(), [50.,68.])
            self.source.stage(pool, 0, self.packed())
            self.assertEqual(pool.matvec(0, vector).tolist(), [50.,68.])
            self.assertEqual(pool.stats()["submitted_logical_copy_bytes"], 72)
        self.assertEqual(self.path.read_bytes(), before)

    def test_corrupt_payload_rejected_before_stage(self):
        with self.path.open("r+b") as stream:
            stream.seek(self.data_start+24)
            stream.write(b"\xff")
        with MatrixStagingPool(slots=1, elements=6, host_budget=24,
                               device_budget=24) as pool:
            with patch.object(pool, "stage", side_effect=AssertionError("must not stage")):
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    self.source.stage(pool, 0, self.packed())
            self.assertEqual(pool.stats()["occupied_slots"], 0)

    def test_invalid_shape_dtype_expert_and_digest(self):
        for pocket in (self.packed(-1), self.packed(2), self.packed(True),
                       MatrixPocket("packed",(3,2),"F32","a"*64,0),
                       MatrixPocket("packed",(2,3),"F16","a"*64,0),
                       MatrixPocket("packed",(2,3),"F32","bad",0),
                       MatrixPocket("packed",(2,3),"F32","a"*64)):
            with self.assertRaises(ValueError):
                self.source.read_matrix(pocket)

    def test_budgets_and_truncation(self):
        tiny = FilePocketSource(self.path, max_matrix_bytes=20)
        with self.assertRaises(MemoryError):
            tiny.read_matrix(self.packed())
        with MatrixStagingPool(slots=1, elements=4, host_budget=16,
                               device_budget=16) as pool:
            with self.assertRaises(MemoryError):
                self.source.stage(pool, 0, self.packed())
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "size or type changed"):
            self.source.read_matrix(self.packed())


if __name__ == "__main__":
    unittest.main()
