import unittest
import torch
from torch import nn

from phistream.pocketrotor_module_observer import ExpertModuleObserver
from phistream.pocketrotor_dispatch import compile_capture, compare


class ToyMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(3)])
        self.b = nn.ModuleList([nn.Linear(2, 2, bias=False) for _ in range(2)])
        with torch.no_grad():
            for i, module in enumerate([*self.a, *self.b]):
                module.weight.copy_(torch.eye(2) * (i + 1))
        self.eval()

    def forward(self, x, route):
        return self.b[1](self.a[route[0]](x) + self.a[route[1]](x))


def manifest():
    return dict(checkpoint_sha256="a"*64, backend="toy-eager-fp32", layers=[
        dict(id=2, top_k=2, expert_bytes=[16, 16, 16]),
        dict(id=5, top_k=1, expert_bytes=[16, 16]),
    ])


class ModuleObserverTests(unittest.TestCase):
    def setUp(self):
        self.model = ToyMoE()
        self.x = torch.tensor([[1., 2.]])

    def observer(self, name="fixture"):
        return ExpertModuleObserver(manifest(), name,
                                    {2: list(self.model.a), 5: list(self.model.b)})

    def test_native_invocation_order_and_bit_exact_output(self):
        observer = self.observer()
        for route in ([2, 0], [1, 2]):
            with torch.no_grad():
                baseline = self.model(self.x, route)
            actual = observer.step(lambda: self.model(self.x, route))
            self.assertTrue(torch.equal(actual, baseline))
        _, seq = compile_capture(observer.snapshot())
        self.assertEqual(seq, ["L2/E2", "L2/E0", "L5/E1",
                               "L2/E1", "L2/E2", "L5/E1"])

    def test_hooks_removed_and_forward_once(self):
        observer = self.observer()
        calls = []
        def forward():
            calls.append(1)
            return self.model(self.x, [0, 1])
        observer.step(forward)
        self.assertEqual(calls, [1])
        self.model(self.x, [2, 1])
        self.assertEqual(len(observer.snapshot()["events"]), 2)
        for module in [*self.model.a, *self.model.b]:
            self.assertFalse(module._forward_pre_hooks)

    def test_invalid_dispatch_poison_and_cleanup(self):
        observer = self.observer()
        with self.assertRaises(ValueError):
            observer.step(lambda: self.model(self.x, [0, 0]))
        with self.assertRaises(RuntimeError):
            observer.snapshot()
        with self.assertRaises(RuntimeError):
            observer.step(lambda: None)
        for module in [*self.model.a, *self.model.b]:
            self.assertFalse(module._forward_pre_hooks)

    def test_partial_failure_does_not_export(self):
        observer = self.observer()
        def broken():
            self.model.a[0](self.x)
            raise RuntimeError("forward failed")
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            observer.step(broken)
        with self.assertRaises(RuntimeError):
            observer.snapshot()
        self.assertFalse(self.model.a[0]._forward_pre_hooks)

    def test_batched_inputs_rejected(self):
        observer = self.observer()
        with self.assertRaises(ValueError):
            observer.step(lambda: self.model(self.x.repeat(2, 1), [0, 1]))

    def test_aliased_modules_and_training_rejected(self):
        with self.assertRaises(ValueError):
            ExpertModuleObserver(manifest(), "alias",
                                 {2: [self.model.a[0]]*3, 5: list(self.model.b)})
        self.model.train()
        with self.assertRaises(ValueError):
            self.observer()

    def test_live_fixture_capture_replays(self):
        train, evaluate = self.observer("train"), self.observer("eval")
        for _ in range(3):
            train.step(lambda: self.model(self.x, [0, 1]))
        for _ in range(2):
            evaluate.step(lambda: self.model(self.x, [2, 1]))
        report = compare(train.snapshot(), evaluate.snapshot(), 32)
        self.assertEqual(report["replay"]["evaluation_requests"], 6)
        self.assertEqual(report["capture_provenance"], "caller-declared-unverified")


if __name__ == "__main__":
    unittest.main()
