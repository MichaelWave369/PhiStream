# PocketRotor Phase 07A — streamed routed SwiGLU block

This opt-in experimental executor performs a real single-token, routed-only
SwiGLU computation using selected slices of packed safetensors matrices.
It reuses the verified file source and two-slot staging pool. No changes
to existing decoders, native routing, observations or residency policies.

~~~python
from phistream.pocketrotor_expert import SelectedExpert, execute_selected

# Explicit trusted source and independently obtained pocket descriptors.
# gate_up has shape (2*intermediate, hidden); down has (hidden, intermediate).
# Both descriptors refer to the same selected axis-zero expert index.
selected = [SelectedExpert(expert_id, gate_up, down)]
result, receipt = execute_selected(
    source, selected, hidden, coefficients, expected,
    host_budget=64*1024**2, device_budget=64*1024**2,
    device="cpu", approve_local_execution=True)
~~~

The caller supplies native selected expert IDs in the desired accumulation
order, FP32 CPU hidden vector and routing coefficients, and an independently
computed FP32 routed-only reference vector. No normalization, sorting,
selection or zero-weight skipping occurs. Nonnegative finite coefficients
are required; their sum is not constrained. For each expert the executor reads
only its two packed slices, verifies the bytes, stages both matrices, computes
down(SiLU(gate(x))*up(x)), weights that output and accumulates it in the
given order. Reference parity uses rtol 1e-5, atol 1e-6. A mismatch,
nonfinite output or corrupt selected payload raises; no success receipt.
A corrupt unselected payload is not detected because it is not read.

Both matrices must come from the same explicitly selected local shard;
all selected experts must share the same projection names, shapes and
source dtypes. Caller establishes expected digests, gate/up layout, actual
model provenance and routing semantics. F32, F16 and BF16 source slices
convert to FP32. No quantized/GGUF weights, shared experts, attention,
normalization, residual paths, batching, full decoder, or automatic
Qwen compatibility. This is a mathematical component, not a chat runtime.
Selected-expert cap is 32. The two pool slots are sized to the largest
projection; budgets cover retained buffers only. A separate conservative
logical vector estimate is capped at 16 MiB; it is not a real allocation cap.
Transient reads, conversion, allocator overhead and GPU context are excluded.

Synthetic CPU fixtures test actual independent dense-reference parity,
selected-only read order, unnormalized coefficients, invalid inputs,
corruption and budget enforcement. Optional CUDA fixture parity is not
an RTX 5070 benchmark. No measured overlap, throughput or speedup claim.
Next: independent local packed checkpoint layout/digest manifest and a
version-pinned routed-only block parity pilot; then shared-expert and
full-layer integration.

Ledger Above Ego.
