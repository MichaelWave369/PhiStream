# PocketRotor Phase 04B.1 — eager expert invocation observer

This opt-in PyTorch observer attaches temporary forward-pre-hooks to explicit,
caller-owned individual expert modules. It records actual module invocation
order, not router logits, and returns the forward result unchanged. The existing
dispatch and trace-replay engines remain unchanged. There is no auto-discovery,
checkpoint loading, model download, training, routing override or GPU streaming.

The narrow contract requires eager, evaluation-mode, separate expert modules,
one sequence and one token per synchronous forward, one rank-2 positional
tensor with a single row per expert call, and an exclusive model instance.
No compiled, fused, packed, batched, interleaved or shared expert support.
The caller must provide the correct model fingerprint, expert byte sizes,
module mapping and backend identity; these are not independently verified.
Hook order is Python module entry order, not a measurement of device kernel
order, physical weight reads or PCIe traffic.

~~~python
from phistream.pocketrotor_module_observer import ExpertModuleObserver

# Caller already owns the trusted eager model and validated manifest.
# This is an API sketch, not a ready-to-run Qwen integration.
observer = ExpertModuleObserver(manifest, "local-train-001", expert_modules)
result = observer.step(lambda: model(**single_token_inputs))
# Repeat for complete single-token forward calls with caller-managed KV state.
capture = observer.snapshot()
~~~

The supplied callable executes exactly once under no_grad. Existing hooks are
not replaced; the observer removes its own hooks in finally. Unexpected
invocations or exceptions invalidate the entire observer; restart a new
capture instead of exporting partial evidence. Hooks may affect timing and
are not a performance instrumentation method. No concurrency is supported.

Tests use actual tiny PyTorch expert modules and compare complete output
tensors with and without observation, alongside failure and cleanup checks.
This fixture is not a pretrained MoE backend result.

Current packed expert implementations (including Qwen3.5 MoE in Transformers)
need an explicit dispatch-boundary adapter instead of individual-module hooks:
https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py
Native llama.cpp/GGUF capture likewise remains a separate gate. Do not treat
router top-k order as actual execution or weight-load order. Do not claim
real model parity or performance until controlled local evidence exists.

Ledger Above Ego.
