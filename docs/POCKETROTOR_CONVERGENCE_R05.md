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
keeps a rectangular score tensor. The original StreamingLlama stays
private behind a candidate-local facade that checks the exact approved
suffix count BEFORE dispatching unchanged step(). Zero/exhausted suffix
refuses before weight or KV changes; failed continuation invalidates.
No raw engine, reset or generate method returned. Read-only position and
explicitly separately budgeted KV snapshot copies are available for
fixture inspection (not a Python security sandbox). The fixture returns every prompt logit
row for independent test comparison. No implicit fallback. No claim that
an arbitrary tiny file's provenance is authenticated; it is the caller's
declared fixture, with field execution excluded.

Tests exercise chunk 1 and N, non-divisible chunks and 30-token fixture
above previous batched cap (no cap change). Compare every prompt logit,
greedy ID, KV position and every suffix logit/greedy/KV to SINGLE and separately held
complete synthetic dense reference, fixed 1e-5 atol and rtol; verify
causal prefix invariance, tied/BF16, source file untouched and rejection
before engine creation. CPU fixture evidence only; no measured timing,
long-context field claim, or decoder promotion.

## Independent review repair 1

Initial candidate ce0901ec63a847afdd82ef096588f2a91582d390 had green
hosted CI 53234006401 but independent review held it: returning an
unrestricted StreamingLlama allowed suffix growth past the approved
continuation/context estimate. Repair introduces the bounded facade,
refusal before reads/state changes at zero/exact approved suffix,
separately budgeted non-aliasing KV inspections, and exact greedy plus
KV/logit parity throughout the suffix. Original failure remains part of
the review record; new exact-head independent review and CI required.

## Independent review repair 2

Repair 1 at 3c6c930264a7b0a2da056d0eed46721633d1d923 was held by
independent review: simultaneous ordinary step calls could both pass a
one-token cap before increment; a deterministic Barrier(2) fake engine
observed two dispatches and negative remaining budget. Repair 2 adds one
nonblocking per-instance lock acquired BEFORE state/cap checks and kept
across original step and commit. Snapshot and position/remaining reads
use the same guard; concurrent API calls refuse BUSY without consuming
or invalidating the lease. All guards release in finally; failed dispatched
step remains invalidated. Event-synchronized thread regression tests
cover step+step and snapshot+step without physical model/GPU execution.
Fresh exact-head review and hosted CI required. Neither previous green CI
nor previous fixture results override the recorded HOLD.
