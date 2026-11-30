"""Bounded reusable FP32 matrix staging with explicit slot ownership.

CPU reference and opt-in CUDA pinned-host asynchronous H2D copies.
Not a model adapter, cache policy, or physical bandwidth benchmark.
"""
from __future__ import annotations

import torch

MAX_POOL_BYTES = 1024**3


class MatrixStagingPool:
    """Single-owner serial API. Only matvec results escape the pool.

    Every slot has independent host and execution buffers. CUDA copies use
    a dedicated stream; the host buffer stays owned until completion.
    """

    def __init__(self, *, slots=2, elements, host_budget, device_budget,
                 device="cpu"):
        for value in (slots, elements, host_budget, device_budget):
            if type(value) is not int or value < 1:
                raise ValueError("positive integer pool parameters required")
        if slots > 8 or max(host_budget, device_budget) > MAX_POOL_BYTES:
            raise ValueError("pool limits exceeded")
        required = slots * elements * 4
        if required > min(host_budget, device_budget):
            raise MemoryError("preallocated pool exceeds declared budget")
        target = torch.device(device)
        if target.type not in ("cpu", "cuda"):
            raise ValueError("only CPU and CUDA supported")
        if target.type == "cpu":
            if target.index is not None:
                raise ValueError("use unindexed cpu")
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable; no implicit CPU fallback")
            if target.index is None:
                target = torch.device("cuda", torch.cuda.current_device())
            if not 0 <= target.index < torch.cuda.device_count():
                raise ValueError("invalid CUDA index")
        self.device = target
        self.elements = elements
        self.pool_bytes_per_tier = required
        self._cuda = target.type == "cuda"
        self._stream = torch.cuda.Stream(device=target) if self._cuda else None
        self._slots = [
            dict(host=torch.empty(elements, dtype=torch.float32, device="cpu",
                                  pin_memory=self._cuda),
                 execution=torch.empty(elements, dtype=torch.float32, device=target),
                 event=None, shape=None)
            for _ in range(slots)
        ]
        self._closed = self._failed = False
        self._copies = self._bytes = self._consumed = self._discarded = 0

    def _slot(self, index):
        if self._closed or self._failed:
            raise RuntimeError("pool closed or invalidated")
        if type(index) is not int or not 0 <= index < len(self._slots):
            raise ValueError("invalid slot")
        return self._slots[index]

    @torch.no_grad()
    def stage(self, index, matrix):
        slot = self._slot(index)
        if slot["shape"] is not None:
            raise RuntimeError("slot still owns a staged matrix")
        if (not isinstance(matrix, torch.Tensor) or matrix.device.type != "cpu"
                or matrix.dtype != torch.float32 or matrix.layout != torch.strided
                or not matrix.is_contiguous() or matrix.ndim != 2
                or not 1 <= matrix.numel() <= self.elements):
            raise ValueError("expected bounded contiguous CPU FP32 matrix")
        n = matrix.numel()
        try:
            slot["host"][:n].copy_(matrix.view(-1))
            if self._cuda:
                with torch.cuda.stream(self._stream):
                    slot["execution"][:n].copy_(slot["host"][:n], non_blocking=True)
                    event = torch.cuda.Event()
                    event.record(self._stream)
                slot["event"] = event
            else:
                slot["execution"][:n].copy_(slot["host"][:n])
            slot["shape"] = tuple(matrix.shape)
            self._copies += 1
            self._bytes += n * 4
        except BaseException:
            self._failed = True
            raise

    def _ready(self, slot):
        if slot["shape"] is None:
            raise RuntimeError("slot is empty")
        if slot["event"] is not None:
            slot["event"].synchronize()

    @torch.no_grad()
    def matvec(self, index, vector):
        slot = self._slot(index)
        shape = slot["shape"]
        if shape is None:
            raise RuntimeError("slot is empty")
        rows, cols = shape
        if (not isinstance(vector, torch.Tensor) or vector.device != self.device
                or vector.dtype != torch.float32 or vector.layout != torch.strided
                or tuple(vector.shape) != (cols,)):
            raise ValueError("vector must match staged columns, dtype and device")
        try:
            self._ready(slot)
            result = torch.mv(slot["execution"][:rows*cols].view(rows, cols), vector)
            # Only release after the consumer has finished using the buffer.
            if self._cuda:
                torch.cuda.current_stream(self.device).synchronize()
            slot["shape"] = slot["event"] = None
            self._consumed += 1
            return result
        except BaseException:
            self._failed = True
            raise

    def discard(self, index):
        slot = self._slot(index)
        if slot["shape"] is None:
            raise RuntimeError("slot is empty")
        try:
            self._ready(slot)
            slot["shape"] = slot["event"] = None
            self._discarded += 1
        except BaseException:
            self._failed = True
            raise

    def stats(self):
        return dict(device=str(self.device),
                    preallocated_host_bytes=self.pool_bytes_per_tier,
                    preallocated_execution_bytes=self.pool_bytes_per_tier,
                    submitted_copies=self._copies,
                    submitted_logical_copy_bytes=self._bytes,
                    consumed=self._consumed, discarded=self._discarded,
                    occupied_slots=sum(s["shape"] is not None for s in self._slots),
                    invalidated=self._failed, closed=self._closed,
                    cuda_async_copy_requested=self._cuda,
                    physical_bandwidth_measured=False)

    def close(self):
        if self._closed:
            return
        # Even a failed submission may have enqueued work before raising.
        # Do not release buffers if synchronization fails.
        if self._cuda:
            try:
                torch.cuda.synchronize(self.device)
            except BaseException:
                self._failed = True
                raise
        self._slots.clear()
        self._closed = True

    def __enter__(self):
        if self._closed or self._failed:
            raise RuntimeError("pool closed or invalidated")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
