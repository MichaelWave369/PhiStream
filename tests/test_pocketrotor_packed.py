import unittest
import torch
from torch import nn

from phistream.pocketrotor_packed import PackedSelectionObserver, analyze
from phistream.pocketrotor_dispatch import compile_capture


class Packed(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = 3
        self.gate_up_proj = nn.Parameter(torch.ones(3, 4, 2))
        self.down_proj = nn.Parameter(torch.ones(3, 2, 2))
        self.eval()

    def forward(self, hidden_states, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden_states)
        for i, expert in enumerate(top_k_index[0]):
            gate, up = (hidden_states @ self.gate_up_proj[expert].T).chunk(2, -1)
            out += ((gate * up) @ self.down_proj[expert].T) * top_k_weights[0, i]
        return out


def manifest():
    return dict(checkpoint_sha256="a"*64, backend="packed-fixture", layers=[
        dict(id=0, top_k=2, expert_bytes=[48, 48, 48])])


class PackedTests(unittest.TestCase):
    def setUp(self):
        self.model = Packed()
        self.x = torch.tensor([[1., 2.]])
        self.w = torch.tensor([[.25, .75]])

    def observer(self):
        return PackedSelectionObserver(manifest(), "test", {0: self.model})

    def test_parity_and_canonical_set(self):
        idx = torch.tensor([[2, 0]])
        with torch.no_grad():
            expected = self.model(self.x, idx, self.w)
        observer = self.observer()
        output = observer.step(lambda: self.model(self.x, top_k_index=idx,
                                                  top_k_weights=self.w))
        self.assertTrue(torch.equal(output, expected))
        self.assertEqual(idx.tolist(), [[2, 0]])
        self.assertEqual(observer.snapshot()["events"][0]["experts"], [0, 2])
        self.assertFalse(self.model._forward_pre_hooks)
        with self.assertRaises(ValueError):
            compile_capture(observer.snapshot())

    def test_reuse_and_logical_bytes(self):
        observer = self.observer()
        for ids in ([2, 0], [1, 2], [2, 1]):
            observer.step(lambda: self.model(self.x, torch.tensor([ids]), self.w))
        result = analyze(observer.snapshot())
        self.assertEqual(result["selected_expert_requests"], 6)
        self.assertEqual(result["logical_selected_bytes"], 288)
        self.assertEqual(result["same_layer_previous_token_eligible"], 4)
        self.assertEqual(result["same_layer_previous_token_repeats"], 3)
        self.assertEqual(result["same_layer_previous_token_repeated_bytes"], 144)
        self.assertFalse(result["dispatch_order_observed"])

    def test_invalid_selection_invalidates_and_cleans_up(self):
        for ids in ([0, 0], [0, 3]):
            observer = self.observer()
            with self.assertRaises(ValueError):
                observer.step(lambda: self.model(self.x, torch.tensor([ids]), self.w))
            with self.assertRaises(RuntimeError):
                observer.snapshot()
            self.assertFalse(self.model._forward_pre_hooks)

    def test_missing_and_failed_forward(self):
        observer = self.observer()
        with self.assertRaises(ValueError):
            observer.step(lambda: self.x)
        with self.assertRaises(RuntimeError):
            observer.snapshot()
        observer = self.observer()
        def broken():
            self.model(self.x, torch.tensor([[1, 2]]), self.w)
            raise RuntimeError("failed forward")
        with self.assertRaisesRegex(RuntimeError, "failed forward"):
            observer.step(broken)
        self.assertFalse(self.model._forward_pre_hooks)
        with self.assertRaises(RuntimeError):
            observer.snapshot()

    def test_bytes_and_training_rejected(self):
        m = manifest()
        m["layers"][0]["expert_bytes"][0] = 47
        with self.assertRaises(ValueError):
            PackedSelectionObserver(m, "bad", {0: self.model})
        self.model.train()
        with self.assertRaises(ValueError):
            self.observer()

    def test_batch_and_noncanonical_capture_rejected(self):
        observer = self.observer()
        with self.assertRaises(ValueError):
            observer.step(lambda: self.model(self.x.repeat(2, 1),
                                             torch.tensor([[0, 1]]), self.w))
        observer = self.observer()
        observer.step(lambda: self.model(self.x, torch.tensor([[0, 2]]), self.w))
        capture = observer.snapshot()
        capture["events"][0]["experts"].reverse()
        with self.assertRaises(ValueError):
            analyze(capture)


if __name__ == "__main__":
    unittest.main()
