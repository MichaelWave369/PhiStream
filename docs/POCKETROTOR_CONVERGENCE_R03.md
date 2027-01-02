# PocketRotor Phase 08A / convergence R03

Offline candidate: recency-only actual independently allocated CPU
FP32 tensor copies. Field result: HELD_FIELD. No GPU placement, benchmark
or native model qualification. No change to any default engine.

Freeze a complete original synthetic catalog using
scripts.pocketrotor_resident_cache.freeze_cache_contract, with exact
Phase 07B checkpoint/shard/oracle declarations, selected layout, and
independent hot, warm, scratch, host staging and execution staging
budgets. Constructor and each event require explicit fixture approval,
exact contract/plan digests, CPU device and tiny original synthetic scope.
No automatic alternative. Cold is the existing FilePocketSource verified
selected slices; warm and hot are separate immutable-by-ownership CPU copies.
Catalog and stats are fresh data, no retained tensor references returned.

At each event, hit classification uses the pre-event state. Reuse the
Phase 05A _retain function and recency ordering (L0/E names). Only cold
misses become eligible for warm admission, and hot or warm hits are not
misclassified. Compute group order remains caller-provided, not sorted.
Oversize experts bypass retention, but never staging/workspace caps.
A bounded transaction scratch contains selected pairs only. Scratch cap
covers all selected FP32 bytes plus a conservative largest raw matrix
and two largest execution matrices of conversion/clone allowance.
This is a logical matrix-workspace estimate, not a hard process limit.
The existing Phase 07A executor has its own retained staging pools and
logical activation estimate, independent from both cache tiers and scratch.
Allocator overhead, PyTorch internals and process peaks remain unqualified.

Actual selected cold payload reads, scratch/adapter/retention clone
bytes, stage copy counters and modeled FP32 tier links are separate.
Even a hot hit is copied into the ordinary CPU staging pool. No measured
physical transfer reduction, compute overlap, speedup, or GPU fit claim.
Logical output parity uses the original executor's fixed tolerance
against separately supplied fixture reference; no shared expert/full
layer/full model execution.

The source stat identity is sampled before/after event and commit,
and exact selected cold slice digests are verified. Full shard SHA
is caller-declared; no continuous writer exclusion or actual checkpoint
authentication. Exclusive serial fixture custody is required. Failure
invalidates the cache, drops logical retained ownership and refuses reuse;
does not promise process/allocator reclamation or traceback lifetime.
Read, copy, parity and stale identity failures never emit success receipts.
An operator must establish a new instance and authorization before retry.

Tests compare actual CPU fixture output with independent Python dense
math and actual cache retention/hits with existing logical Phase 05A
recency replay, including tiny/zero budgets, selected corruption,
stale metadata, scratch guard and failure invalidation.
