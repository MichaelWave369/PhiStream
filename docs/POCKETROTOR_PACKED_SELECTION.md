# PocketRotor Phase 04B.2 — packed expert selection

Separate from the eager expert invocation observer. This adapter observes
selected expert IDs at the packed module boundary, not kernel dispatch,
actual weight loads, router rank, or physical transfer order. Capture schema
PHISTREAM_PACKED_SELECTION_V1 is intentionally rejected by native dispatch
replay. It is never silently converted into an ordered trace.

The current upstream Qwen3.5 MoE Transformers expert implementation accepts
hidden_states, top_k_index and top_k_weights, with packed gate/up and down
projection tensors:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
The adapter targets this shape contract, not a verified release or checkpoint.
No Transformers dependency or automatic loading is introduced.

Caller supplies an already loaded trusted eager eval model, explicit selected
layer-to-packed-module mapping, and manifest (checkpoint SHA256, backend
identity, per-layer top_k and per-expert logical bytes). The observer validates
the packed floating-point projection shapes and per-expert logical byte
counts, but not checkpoint identity or actual backend provenance. No GGUF,
quantized, compiled, batched, interleaved, or shared-expert support. Select a
bounded subset of layers under the existing 4096-pocket cap; results describe
only those layers. Caller ensures exclusive serial use, correct mapping, and
one token per synchronous forward. Hook captures only indices, not hidden
states or weights; reading indices may synchronize a GPU. Do not benchmark
inference speed with these hooks.

~~~python
from phistream.pocketrotor_packed import PackedSelectionObserver, analyze

# Caller already owns model, manifest, selected_modules, and single-token inputs.
observer = PackedSelectionObserver(manifest, "local-001", selected_modules)
output = observer.step(lambda: model(**single_token_inputs))
# Repeat with caller-managed KV state.
snapshot = observer.snapshot()
report = analyze(snapshot)
~~~

Analysis reports logical selected bytes, distinct selected expert pockets,
and same-layer consecutive-token overlap, without assuming an execution
order. These are opportunities for reuse, not saved bytes or a cache hit
measurement. It excludes shared experts, attention, embeddings, KV,
activations and allocator overhead. It does not execute the model.

Each observer step calls forward exactly once under no_grad, returns the
original output, removes its own hooks, and invalidates on forward or
capture failure. Tests exercise a synthetic packed PyTorch module. No actual
Qwen or RTX validation is claimed. Next gate: a version-pinned, operator-led
local capture pilot and order-independent cache-policy evaluation.

Ledger Above Ego.
