# PocketRotor Phase 09A / convergence R05

Offline-only segmented canonical Llama fixture, **HELD_FIELD**. Original
SINGLE and 2..24 BATCHED default paths remain untouched. No downloads,
production integration, GPU or actual pretrained execution.

scripts.pocketrotor_chunked_prefill.field_plan freezes checkpoint,
runtime-source and full-reference-trace SHA declarations plus shape,
context and workspace policy. It outputs protocol-only cases for 128,
512, 2048 prompt tokens **plus 31 continuation tokens** (159, 543, 2079),
and identifies context or estimated workspace limits. Every row is held,
even if arithmetic fits. Full reference trace and a fresh metadata plus
actual memory preflight and separately approved field runner required.
No field runner exists here.

workspace_estimate bounds score shape at heads x min(chunk,prompt) x
prefix (chunk cap 24); per-layer prefix KV stack and GQA expansion,
chunk activations, full-prompt hidden and logits, and resident FP32 KV
including continuation are explicit. This is conservative logical
accounting, not allocator overhead, process peak or physical fit proof.
The CPU fixture also applies existing memory_preflight to full context
and checks the supplemental estimate before creating an engine.
It may double-count overlapping estimates conservatively.

approved_chunked_fixture requires explicit ordinary synthetic fixture
authority and CPU device, tiny source geometry/bytes, at most 64 fixture
prompt tokens and bounded chunk size. It reuses StreamingLlama and
existing split-half RoPE and RMS, processing each layer in chunks with
absolute token positions. For each segment it appends K/V as per-position
owned tensors, attends only to past including causal segment mask, and
keeps a rectangular score tensor. Returned original StreamingLlama has
unchanged step() for continuation. The fixture returns every prompt logit
row for independent test comparison. No implicit fallback. No claim that
an arbitrary tiny file's provenance is authenticated; it is the caller's
declared fixture, with field execution excluded.

Tests exercise chunk 1 and N, non-divisible chunks and 30-token fixture
above previous batched cap (no cap change). Compare every prompt logit,
greedy ID, KV position and continuation to SINGLE and separately held
complete synthetic dense reference, fixed 1e-5 atol and rtol; verify
causal prefix invariance, tied/BF16, source file untouched and rejection
before engine creation. CPU fixture evidence only; no measured timing,
long-context field claim, or decoder promotion.
