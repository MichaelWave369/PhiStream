# PocketRotor Phase 05A — adaptive tier residency replay

Offline, metadata-only simulation of hot (device), warm (host), and cold
(immutable backing) weight residency. Accepts the distinct packed-selection
schema from merged #78; does not convert selected sets to ordered dispatch.

~~~powershell
py -m phistream.pocketrotor_tiers --capture local.json --hot-bytes 536870912 --warm-bytes 1073741824 --window 32
~~~

Both policies start empty and see exactly the same selected layer events.
Every event is a simultaneous unordered set: determine hits against the
pre-event state before any admission or eviction. Recency ranks by latest
observed event; rolling-frequency ranks by the count of observed requests
in the latest N layer events, then recency. Stable pocket IDs break ties
without pretending to know physical execution order. Both policies use only
past and current events. No lookahead or prefetch.

Cold misses are charged once on each link (backing to host, host to device).
Warm hits are charged on the host-to-device link only. Hot hits cost neither.
Retain complete pockets within independent hot and warm budgets, with
duplicate copies charged to both. Warm candidates consist only of existing
warm copies and current cold reads. Hot candidates consist only of existing
hot copies and current demand. Eviction drops immutable copies without
writeback. A pocket larger than a tier bypasses that tier's retention.
Transient staging and working-set memory are excluded: the budget applies
only to retained copies at event boundaries, not total or peak real VRAM/RAM.

The model is an idealized two-link accounting scenario, not an actual
hardware simulator. Cold backing is assumed always available. No disk cache,
DMA, transfer latency, concurrency, routing changes, actual device allocations,
quantization, shared experts, attention or KV memory is modeled. Input
provenance is caller-declared. Selected-layer captures represent only those
layers. Frequency can perform worse after workload shifts; a positive
synthetic example is not evidence of improvement on Qwen.

Tests cover positive and negative cases, exact byte accounting, same-event
sets, independent copies, zero and oversized budgets, reproducibility and
input validation. Before tuning or promoting any policy, freeze parameters
on a separate capture and evaluate on distinct held-out workloads; no
performance claim is implied by this replay. Next gate: held-out budget
sweep and then an explicit bounded transfer adapter with numerical parity.

Ledger Above Ego.
