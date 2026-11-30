"""Paired file-to-matvec schedules using identical two-slot staging pools."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import torch

from .pocketrotor_file_source import FilePocketSource, MatrixPocket
from .pocketrotor_staging import MatrixStagingPool

SCHEMA = "PHISTREAM_POCKETROTOR_ROTATING_V1"
MAX_JOBS = 256
MAX_VECTOR_BYTES = 16 * 1024**2


@dataclass(frozen=True)
class MatrixJob:
    pocket: MatrixPocket
    vector: torch.Tensor
    expected: torch.Tensor


def _validate(source, jobs):
    if not isinstance(source, FilePocketSource):
        raise TypeError("expected FilePocketSource")
    if not isinstance(jobs, (tuple, list)) or not 1 <= len(jobs) <= MAX_JOBS:
        raise ValueError("expected 1..256 matrix jobs")
    elements = source_bytes = execution_bytes = vector_bytes = 0
    for job in jobs:
        if not isinstance(job, MatrixJob):
            raise ValueError("expected MatrixJob")
        _, length = source._range(job.pocket)
        rows, cols = job.pocket.shape
        for tensor, width in ((job.vector, cols), (job.expected, rows)):
            if (type(tensor) is not torch.Tensor or tensor.device.type != "cpu"
                    or tensor.dtype != torch.float32 or tensor.layout != torch.strided
                    or tuple(tensor.shape) != (width,) or not tensor.is_contiguous()):
                raise ValueError("expected contiguous CPU FP32 vector/reference")
        elements = max(elements, rows * cols)
        source_bytes += length
        execution_bytes += rows * cols * 4
        # Includes caller vectors/references and one retained result per schedule.
        vector_bytes += (cols + 3 * rows) * 4
        if vector_bytes > MAX_VECTOR_BYTES:
            raise MemoryError("vector and comparison result budget exceeded")
    for job in jobs:
        if not torch.isfinite(job.vector).all().item() or not torch.isfinite(job.expected).all().item():
            raise ValueError("nonfinite vector or reference")
    return elements, source_bytes, execution_bytes


@torch.no_grad()
def compare_schedules(source, jobs, *, host_budget, device_budget,
                      device="cpu", approve_local_execution=False):
    """AB/BA paired comparison, fresh equal-sized pools, no speculative routing.

    Explicit authorization required before any weight reads or allocation.
    Caller supplies independently computed expected outputs, a trusted source,
    immutable jobs and exclusive serial access. No training or full inference.
    """
    if approve_local_execution is not True:
        raise PermissionError("explicit local execution approval required")
    elements, source_bytes, execution_bytes = _validate(source, jobs)
    jobs = tuple(jobs)

    def run(method):
        outputs = []
        with MatrixStagingPool(slots=2, elements=elements, host_budget=host_budget,
                               device_budget=device_budget, device=device) as pool:
            if pool.device.type == "cuda":
                torch.cuda.synchronize(pool.device)
            started = perf_counter()

            def consume(i, slot):
                job = jobs[i]
                result = pool.matvec(slot, job.vector.to(pool.device)).cpu()
                torch.testing.assert_close(result, job.expected, rtol=1e-5, atol=1e-6)
                outputs.append(result)

            if method == "sequential":
                for i, job in enumerate(jobs):
                    slot = i % 2
                    source.stage(pool, slot, job.pocket)
                    consume(i, slot)
            elif method == "rotating":
                source.stage(pool, 0, jobs[0].pocket)
                for i in range(len(jobs)):
                    if i + 1 < len(jobs):
                        source.stage(pool, (i+1) % 2, jobs[i+1].pocket)
                    consume(i, i % 2)
            else:
                raise ValueError("unknown schedule")
            elapsed = perf_counter() - started
            stats = pool.stats()
            if (stats["submitted_copies"] != len(jobs)
                    or stats["submitted_logical_copy_bytes"] != execution_bytes
                    or stats["consumed"] != len(jobs)
                    or stats["occupied_slots"] != 0 or stats["discarded"] != 0):
                raise RuntimeError("staging accounting mismatch")
        return dict(method=method, elapsed_seconds=elapsed,
                    logical_source_payload_bytes=source_bytes,
                    reference_outputs_matched=len(jobs), **stats), outputs

    rounds = []
    for order in (("sequential", "rotating"), ("rotating", "sequential")):
        first, first_outputs = run(order[0])
        second, second_outputs = run(order[1])
        for a, b in zip(first_outputs, second_outputs):
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)
        rounds.append(dict(order=list(order), trials=[first, second],
                           cross_schedule_parity=True))
        del first_outputs, second_outputs
    return dict(schema=SCHEMA, status="LOCAL_MATRIX_SCHEDULE_PARITY_PASSED",
                jobs=len(jobs), slots=2, host_budget=host_budget,
                device_budget=device_budget, rounds=rounds,
                reference_provenance="caller-declared-unverified",
                physical_io_measured=False, overlap_verified=False,
                speedup_certified=False, model_execution=False,
                production_promoted=False)
