# PocketRotor Phase 06C — rotating file-to-compute pipeline

An opt-in paired experiment using the existing verified file source and staging
pool. No production decoder changes, no model downloads or full inference.

~~~python
from phistream.pocketrotor_pipeline import MatrixJob, compare_schedules

# Caller owns trusted source, pocket descriptors, FP32 CPU input vectors,
# and independently generated expected FP32 CPU outputs.
jobs = [MatrixJob(pocket, vector, expected)]
report = compare_schedules(source, jobs, host_budget=8*1024**2,
                           device_budget=8*1024**2, device="cpu",
                           approve_local_execution=True)
~~~

Both arms allocate the same two slots sized to the largest job. Sequential
alternates slots but stages each pocket immediately before consuming it.
Rotating submits the next known job into the other slot before consuming
the current one. No expert routing predictions or speculative loads.
AB/BA order uses a fresh pool for each arm and validates each output against
the caller's expected vector and the paired arm (rtol 1e-5, atol 1e-6).
Reference provenance remains caller-declared. A mismatch or file corruption
raises rather than returning a successful receipt. Every source slice is
verified on each read; no full packed tensor is materialized.

The 256-job cap and 16 MiB logical input/reference/result limit complement
the existing per-matrix read budget and separate staging pool budgets.
Caller must supply stable local files and ordinary immutable eager tensors,
with exclusive serial execution. Budgets do not cover framework allocator
overhead, transient conversion, temporary compute, CUDA context or OS cache.

Elapsed wall time includes file reads, hash verification, staging, vector
movement, computation, CPU result copies and reference checks. Pool allocation,
initial device synchronization, closure and paired output checks are excluded.
There are no warmups, OS cache controls or physical link measurements.
The next file read remains synchronous; only CUDA copy submission can
potentially overlap with current compute. AB/BA reduces order imbalance but
does not establish actual overlap or speedup. CPU tests and optional CUDA
fixture tests are not pretrained model or hardware performance evidence.

Run python -m unittest discover -s tests -p test_pocketrotor_pipeline.py -v.
Next: an actual streamed SwiGLU expert block with caller-supplied native
selection, independent dense reference parity, and bounded working state.

Ledger Above Ego.
