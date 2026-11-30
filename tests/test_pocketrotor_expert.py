from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from phistream.pocketrotor_file_source import FilePocketSource, MatrixPocket
from phistream.pocketrotor_expert import SelectedExpert, execute_selected


class StreamedExpertTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "packed.safetensors"
        self.gate = torch.arange(1, 25, dtype=torch.float32).view(3,4,2) / 10
        self.down = torch.arange(1, 13, dtype=torch.float32).view(3,2,2) / 10
        g = [struct.pack("<8f", *m.flatten().tolist()) for m in self.gate]
        d = [struct.pack("<4f", *m.flatten().tolist()) for m in self.down]
        header = json.dumps({"gate_up": {"dtype":"F32","shape":[3,4,2],
                                        "data_offsets":[0,96]},
                             "down": {"dtype":"F32","shape":[3,2,2],
                                      "data_offsets":[96,144]}}).encode()
        self.path.write_bytes(struct.pack("<Q",len(header))+header+b"".join(g+d))
        self.payload_start = 8+len(header)
        self.source = FilePocketSource(self.path, max_matrix_bytes=32)
        self.experts = [
            SelectedExpert(i, MatrixPocket("gate_up",(4,2),"F32",sha256(g[i]).hexdigest(),i),
                           MatrixPocket("down",(2,2),"F32",sha256(d[i]).hexdigest(),i))
            for i in range(3)]
        self.x = torch.tensor([.5,-.25])
        self.coeff = torch.tensor([.3,.6])
        self.selected = [self.experts[2], self.experts[0]]

    def dense(self, selected, coeff):
        # Reference uses separately held source matrices, not the file reader.
        result = torch.zeros(2)
        for item, weight in zip(selected, coeff):
            gate, up = (self.gate[item.expert_id] @ self.x).chunk(2)
            result = result + (self.down[item.expert_id] @ (F.silu(gate)*up))*weight
        return result

    def run_block(self, **kwargs):
        params = dict(host_budget=64, device_budget=64,
                      approve_local_execution=True)
        params.update(kwargs)
        return execute_selected(self.source, self.selected, self.x, self.coeff,
                                self.dense(self.selected,self.coeff), **params)

    def test_actual_parity_only_selected_reads_and_order(self):
        before = self.path.read_bytes()
        with patch.object(self.source,"read_matrix",wraps=self.source.read_matrix) as read:
            result, report = self.run_block()
        torch.testing.assert_close(result,self.dense(self.selected,self.coeff))
        self.assertEqual([(c.args[0].tensor,c.args[0].expert) for c in read.call_args_list],
                         [("gate_up",2),("down",2),("gate_up",0),("down",0)])
        self.assertEqual(report["selected_expert_ids"], [2,0])
        self.assertEqual(report["logical_source_payload_bytes"], 96)
        self.assertEqual(report["submitted_logical_copy_bytes"], 96)
        self.assertEqual(report["preallocated_host_bytes"], 64)
        self.assertEqual(report["preallocated_execution_bytes"], 64)
        self.assertEqual(report["consumed"], 4)
        self.assertEqual(report["occupied_slots"], 0)
        self.assertFalse(report["routing_modified"])
        self.assertFalse(report["full_model_execution"])
        self.assertEqual(self.path.read_bytes(),before)
        self.assertEqual(self.x.tolist(),[.5,-.25])
        json.dumps(report,allow_nan=False)

    def test_non_normalized_and_zero_coefficients_preserved(self):
        self.coeff = torch.tensor([0.,2.])
        with patch.object(self.source,"read_matrix",wraps=self.source.read_matrix) as read:
            result, report = self.run_block()
        torch.testing.assert_close(result,self.dense(self.selected,self.coeff))
        self.assertEqual(read.call_count,4)
        self.assertEqual(report["selected_experts"],2)

    def test_approval_budget_duplicate_and_bad_coefficient_before_read(self):
        with patch.object(self.source,"read_matrix",side_effect=AssertionError("must not read")):
            with self.assertRaises(PermissionError):
                self.run_block(approve_local_execution=False)
            with self.assertRaises(MemoryError):
                self.run_block(host_budget=63)
            self.selected = [self.experts[0],self.experts[0]]
            with self.assertRaises(ValueError):
                self.run_block()
            self.selected = [self.experts[2],self.experts[0]]
            self.coeff = torch.tensor([float("nan"),.5])
            with self.assertRaises(ValueError):
                self.run_block()

    def test_mismatched_expert_descriptor(self):
        self.selected = [SelectedExpert(0,self.experts[0].gate_up,self.experts[1].down)]
        self.coeff = torch.tensor([1.])
        with patch.object(self.source,"read_matrix",side_effect=AssertionError("must not read")):
            with self.assertRaises(ValueError):
                self.run_block()

    def test_unselected_corruption_not_loaded_selected_corruption_refused(self):
        with self.path.open("r+b") as stream:
            stream.seek(self.payload_start+32)
            stream.write(bytes([255]))
        self.run_block()
        with self.path.open("r+b") as stream:
            stream.seek(self.payload_start+64)
            stream.write(bytes([255]))
        with self.assertRaisesRegex(ValueError,"SHA256 mismatch"):
            self.run_block()

    def test_reference_mismatch_fails(self):
        with self.assertRaises(AssertionError):
            execute_selected(self.source,self.selected,self.x,self.coeff,torch.ones(2)*99,
                             host_budget=64,device_budget=64,approve_local_execution=True)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA operator test")
    def test_cuda_parity(self):
        result, report = self.run_block(device="cuda")
        torch.testing.assert_close(result,self.dense(self.selected,self.coeff))
        self.assertTrue(report["cuda_async_copy_requested"])


if __name__ == "__main__":
    unittest.main()
