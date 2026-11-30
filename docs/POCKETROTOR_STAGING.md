# PocketRotor Phase 06A — bounded physical matrix staging

Separate experimental component, no existing inference or residency policy
changes. This pool moves actual FP32 matrix bytes into reusable execution
buffers, then performs a real matrix-vector product. CPU uses separate
host and execution tensors. CUDA explicitly uses pinned host memory, a
dedicated copy stream and a completion event per submitted copy.

~~~python
import torch
from phistream.pocketrotor_staging import MatrixStagingPool

with MatrixStagingPool(slots=2, elements=12, host_budget=96,
                       device_budget=96, device="cpu") as pool:
    pool.stage(0, torch.ones(2, 3))
    pool.stage(1, torch.ones(3, 4))
    a = pool.matvec(0, torch.ones(3))
    b = pool.matvec(1, torch.ones(4))
    print(pool.stats())
~~~

A slot cannot be overwritten until consumed or explicitly discarded.
CPU input is copied before stage returns; CUDA uses the pool-owned pinned
copy for DMA. The consumer waits for copy completion and synchronizes its
current CUDA stream before releasing the slot. No buffer views escape the
API. Caller must use a single owning thread, ordinary eager tensors and
correctly synchronized inputs; no concurrent calls, CUDA graphs or custom
tensor subclasses are supported. Failure invalidates the pool. Close waits
for outstanding CUDA work before freeing buffers; if synchronization fails,
do not reuse the pool. No implicit CPU fallback.

The independent host and execution buffer budgets are checked before
allocation; each tier charges slots * elements * 4 bytes. CPU mode has two
separate allocations in host RAM. Budgets exclude inputs, outputs, framework
overhead, CUDA context and temporary compute allocations. This is not a
process-wide memory cap. Counters describe submitted logical copies,
not physical traffic or successful transfer bandwidth.

Two slots allow submitting another matrix before consuming the first;
actual overlap, speed and hardware memory use are unmeasured. Only plain
contiguous CPU FP32 matrices are accepted. No disk reader, quantized weights,
MoE adapter, predictive prefetch or full inference in this patch.

Run CPU tests using python -m unittest discover -s tests -p test_pocketrotor_staging.py -v.
The CUDA parity test runs only if CUDA is available; a CPU skip is not a
GPU pass. Next gate: a SHA-bound local file-backed matrix source, then
measured transfer/compute scheduling under explicit operator approval.

Ledger Above Ego.
