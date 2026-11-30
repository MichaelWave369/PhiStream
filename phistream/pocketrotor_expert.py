"""Opt-in single-token packed SwiGLU expert streaming, not a model router."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .pocketrotor_file_source import FilePocketSource, MatrixPocket
from .pocketrotor_staging import MatrixStagingPool

SCHEMA = "PHISTREAM_STREAMED_SWIGLU_V1"
MAX_SELECTED = 32
MAX_LOGICAL_ACTIVATION_BYTES = 16 * 1024**2


@dataclass(frozen=True)
class SelectedExpert:
    expert_id: int
    gate_up: MatrixPocket
    down: MatrixPocket


def _vector(value, width):
    if (type(value) is not torch.Tensor or value.device.type != "cpu"
            or value.dtype != torch.float32 or value.layout != torch.strided
            or tuple(value.shape) != (width,) or not value.is_contiguous()):
        raise ValueError("expected contiguous CPU FP32 vector of declared width")
    if not torch.isfinite(value).all().item():
        raise ValueError("nonfinite input or reference")


def _preflight(source, selected, hidden, coefficients, expected):
    if not isinstance(source, FilePocketSource):
        raise TypeError("expected FilePocketSource")
    if not isinstance(selected, (tuple, list)) or not 1 <= len(selected) <= MAX_SELECTED:
        raise ValueError("expected 1..32 selected experts")
    ids = set()
    layout = None
    source_bytes = execution_bytes = elements = 0
    for item in selected:
        if (not isinstance(item, SelectedExpert) or type(item.expert_id) is not int
                or item.expert_id < 0 or item.expert_id in ids
                or not isinstance(item.gate_up, MatrixPocket)
                or not isinstance(item.down, MatrixPocket)
                or item.gate_up.expert != item.expert_id
                or item.down.expert != item.expert_id
                or item.gate_up.tensor == item.down.tensor):
            raise ValueError("invalid, duplicate or mismatched selected expert")
        ids.add(item.expert_id)
        for pocket in (item.gate_up, item.down):
            _, length = source._range(pocket)
            count = pocket.shape[0] * pocket.shape[1]
            source_bytes += length
            execution_bytes += count * 4
            elements = max(elements, count)
        h, f = item.down.shape
        if item.gate_up.shape != (2 * f, h):
            raise ValueError("incompatible packed SwiGLU projection shapes")
        current = (item.gate_up.tensor, item.down.tensor, h, f,
                   item.gate_up.dtype, item.down.dtype)
        if layout is not None and layout != current:
            raise ValueError("selected experts must share one packed layer layout")
        layout = current
    _, _, h, f, _, _ = layout
    # Conservative logical vector estimate, not an allocator/process cap.
    activation_bytes = (8 * h + 8 * f + 4 * len(selected)) * 4
    if activation_bytes > MAX_LOGICAL_ACTIVATION_BYTES:
        raise MemoryError("logical activation budget exceeded")
    _vector(hidden, h)
    _vector(coefficients, len(selected))
    _vector(expected, h)
    if (coefficients < 0).any().item():
        raise ValueError("expected nonnegative native routing coefficients")
    return h, f, elements, source_bytes, execution_bytes, activation_bytes


@torch.no_grad()
def execute_selected(source, selected, hidden, coefficients, expected, *,
                     host_budget, device_budget, device="cpu",
                     approve_local_execution=False):
    """Execute only caller-selected experts, in supplied accumulation order.

    No selection, normalization, sorting or routing modification. Expected is
    a caller-supplied reference for the same FP32 routed-only block.
    """
    if approve_local_execution is not True:
        raise PermissionError("explicit local execution approval required")
    h, f, elements, source_bytes, execution_bytes, activation_bytes = _preflight(
        source, selected, hidden, coefficients, expected)
    selected = tuple(selected)
    with MatrixStagingPool(slots=2, elements=elements, host_budget=host_budget,
                           device_budget=device_budget, device=device) as pool:
        x = hidden.to(pool.device)
        weights = coefficients.to(pool.device)
        output = torch.zeros(h, dtype=torch.float32, device=pool.device)
        for index, item in enumerate(selected):
            # Both matrices are already selected; no speculative routing.
            source.stage(pool, 0, item.gate_up)
            source.stage(pool, 1, item.down)
            merged = pool.matvec(0, x)
            gate, up = merged.split(f)
            activation = F.silu(gate) * up
            value = pool.matvec(1, activation)
            output = output + value * weights[index]
            del merged, gate, up, activation, value
        result = output.cpu()
        if not torch.isfinite(result).all().item():
            raise ValueError("nonfinite streamed output")
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-6)
        stats = pool.stats()
        if (stats["submitted_copies"] != 2 * len(selected)
                or stats["submitted_logical_copy_bytes"] != execution_bytes
                or stats["consumed"] != 2 * len(selected)
                or stats["occupied_slots"] or stats["discarded"]):
            raise RuntimeError("streamed expert staging accounting mismatch")
    return result, dict(schema=SCHEMA, status="LOCAL_ROUTED_BLOCK_PARITY_PASSED",
                        selected_expert_ids=[item.expert_id for item in selected],
                        selected_experts=len(selected), logical_source_payload_bytes=source_bytes,
                        logical_activation_estimate_bytes=activation_bytes,
                        reference_provenance="caller-declared-unverified",
                        routing_modified=False, shared_expert_executed=False,
                        physical_io_measured=False, overlap_verified=False,
                        full_model_execution=False, production_promoted=False,
                        **stats)
