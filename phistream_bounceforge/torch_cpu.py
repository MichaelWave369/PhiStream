"""Public CPU FP64 BounceForge backend and private device-specific fixture.

Imported only by an explicitly selected Torch lane. No CUDA probe in this module,
download, model deserialization, device fallback, or runtime scheduling.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from .data import FEATURES, arrays, dataset, features
from .model import Adam, Model


class _TorchFixtureModel:
    def __init__(self, seed=369, hidden=48, embedding=16, depth=2, anc=False, *, device):
        self.hidden, self.embedding, self.depth, self.anc = hidden, embedding, depth, anc
        self.device = torch.device(device)
        # Same initial arrays as R001, never pre-trained weights.
        initial = Model(seed, hidden, embedding, depth, anc=anc).p
        self.p = {k: torch.nn.Parameter(torch.tensor(v, dtype=torch.float64, device=self.device))
                  for k, v in initial.items()}

    @property
    def parameters(self):
        return sum(v.numel() for v in self.p.values())

    def export_weights(self):
        # Portable, non-pickle checkpoint representation; copies own arrays.
        return {k: v.detach().cpu().numpy().copy() for k, v in self.p.items()}

    def forward(self, x):
        p = self.p
        ids = torch.as_tensor(x, dtype=torch.long, device=self.device)
        f = (torch.as_tensor(features(x), dtype=torch.float64, device=self.device) if self.anc
             else torch.zeros((*ids.shape, len(FEATURES)), dtype=torch.float64, device=self.device))
        h = torch.zeros((len(ids), self.hidden), dtype=torch.float64, device=self.device)
        for t in range(ids.shape[1]):
            z = torch.cat((p["E"][ids[:, t]], f[:, t]), dim=-1)
            for _ in range(self.depth):
                h = torch.tanh(z @ p["W"] + h @ p["U"] + p["b"])
        return h @ p["V"] + p["c"]

    def loss(self, x, y, grad=False):
        target = torch.as_tensor(y, dtype=torch.long, device=self.device)
        with torch.set_grad_enabled(grad):
            logits = self.forward(x)
            loss = F.cross_entropy(logits, target, reduction="mean")
            acc = (logits.argmax(dim=1) == target).double().mean().item()
            value = loss.item()
            if not np.isfinite(value):
                raise FloatingPointError("non-finite torch loss")
            if not grad:
                return value, acc
            grads = torch.autograd.grad(loss, tuple(self.p.values()))
            return value, acc, dict(zip(self.p, (g.detach() for g in grads)))


class TorchModel(_TorchFixtureModel):
    """R004 public backend remains CPU-only."""
    def __init__(self, seed=369, hidden=48, embedding=16, depth=2, anc=False):
        super().__init__(seed, hidden, embedding, depth, anc, device="cpu")


class TorchAdam:
    def __init__(self, p, lr):
        self.p = p
        self.optimizer = torch.optim.Adam(list(p.values()), lr=lr, betas=(.9, .999),
                                          eps=1e-8, foreach=False)

    def step(self, p, g):
        if p is not self.p or set(g) != set(p):
            raise ValueError("gradient/optimizer parameter mismatch")
        if any(g[k].shape != v.shape or g[k].dtype != v.dtype or g[k].device != v.device
               for k, v in p.items()):
            raise ValueError("invalid gradient shape, dtype or device")
        norm = torch.sqrt(sum((v * v).sum() for v in g.values())).item()
        if not np.isfinite(norm):
            raise FloatingPointError("non-finite torch gradient")
        scale = min(1, 1 / max(norm, 1e-12))
        self.optimizer.zero_grad(set_to_none=True)
        for k, v in p.items():
            v.grad = g[k].detach() * scale
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        if not all(torch.isfinite(v).all().item() for v in p.values()):
            raise FloatingPointError("non-finite torch weights")
        return norm


RTOL = 1e-9
ATOL = 1e-11


def _compare_fixture(model_factory, rtol, atol):
    """Bounded common fixture; compare native operations to CPU NumPy.

    Own independent NumPy analytical reference and PyTorch autograd; same
    declared architecture/initialization/batch inputs. No quality claim.
    Raise on any mismatch before the caller creates a training directory.
    """
    x, y = arrays(dataset(369)["train"])
    rng = np.random.default_rng(370)
    batches = rng.integers(0, len(x), size=(4, 16))
    maxima = {k: 0.0 for k in ("logits", "loss", "gradient", "gradient_norm", "weights")}
    clipped_stress = {}

    def compare(label, expected, actual):
        a, b = np.asarray(expected), np.asarray(actual)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ArithmeticError("torch parity shape/finite failure: " + label)
        maxima[label] = max(maxima[label], float(np.max(np.abs(a-b))))
        if not np.allclose(a, b, rtol=rtol, atol=atol):
            raise ArithmeticError("torch parity numerical failure: " + label)

    for anc in (False, True):
        ref = Model(369, 12, 16, 2, anc=anc)
        native = model_factory(369, 12, 16, 2, anc=anc)
        a, b = Adam(ref.p, .003), TorchAdam(native.p, .003)
        for k, v in native.export_weights().items():
            if not np.array_equal(v, ref.p[k]):
                raise ArithmeticError("torch parity initialization mismatch")
        for i, idx in enumerate(batches):
            bx, by = x[idx], y[idx]
            compare("logits", ref.forward(bx)[0], native.forward(bx).detach().cpu().numpy())
            rl, ra, rg = ref.loss(bx, by, grad=True)
            tl, ta, tg = native.loss(bx, by, grad=True)
            compare("loss", rl, tl)
            if ra != ta:
                raise ArithmeticError("torch parity accuracy mismatch")
            for k in rg:
                compare("gradient", rg[k], tg[k].cpu().numpy())
            # Deliberately amplify the first gradients solely in the parity
            # fixture to exercise clipping, not in the actual training run.
            if i == 0:
                rg = {k: v*100 for k, v in rg.items()}
                tg = {k: v*100 for k, v in tg.items()}
            rn, tn = a.step(ref.p, rg), b.step(native.p, tg)
            if i == 0:
                if rn <= 1 or tn <= 1:
                    raise ArithmeticError("torch parity clipping stress not exercised")
                clipped_stress["anc" if anc else "baseline"] = True
            compare("gradient_norm", rn, tn)
            for k, v in native.export_weights().items():
                compare("weights", ref.p[k], v)
        rl, ra = ref.loss(x, y)
        tl, ta = native.loss(x, y)
        compare("loss", rl, tl)
        if ra != ta:
            raise ArithmeticError("torch parity final accuracy mismatch")
    return maxima, clipped_stress


def parity_gate():
    """R004 CPU-only fixture; no explicit CUDA queries."""
    maxima, clipped_stress = _compare_fixture(TorchModel, RTOL, ATOL)
    return {"schema": "bounceforge.torch.cpu.parity.v1", "status": "PASS_SYNTHETIC_CPU_PARITY",
            "backend": "torch-cpu", "torch_version": str(torch.__version__),
            "device": "CPU", "dtype": "float64", "arms": 2, "updates_per_arm": 4,
            "rtol": RTOL, "atol": ATOL, "max_abs_differences": maxima,
            "clipping_stress_exercised": clipped_stress,
            "cuda_probed": False, "authority": "RESEARCH_ONLY_NOT_A_RELEASE"}
