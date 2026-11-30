# PocketRotor native dispatch evidence (Phase 04A)

An explicit, backend-neutral recorder and offline comparison bridge. No runtime
instrumentation is installed. No existing decoder or native routing is changed.
No real expert capture is claimed yet.

## Recorder contract

Use a trusted local adapter at the point where the backend supplies its ordered
expert execution requests. Call `DispatchCapture.observe(token, layer, experts)`
after native selection, without changing the selection. The recorder accepts one
sequence, zero-based token ordinals, strictly increasing selected layer IDs per
token, and unique expert IDs in supplied order. Every selected layer must be
observed for every token; snapshots reject partial token groups. This does not
support batched/interleaved execution or shared experts yet. Do not substitute
router score order for dispatch order.

Manifest example (sizes are synthetic, not model measurements):

~~~python
from phistream.pocketrotor_dispatch import DispatchCapture
m = dict(checkpoint_sha256="a"*64, backend="fixture-v1", layers=[
    dict(id=2, top_k=2, expert_bytes=[4, 8, 12]),
    dict(id=5, top_k=1, expert_bytes=[4, 4]),
])
rec = DispatchCapture(m, "training-fixture")
rec.observe(0, 2, [1, 0])
rec.observe(0, 5, [1])
capture = rec.snapshot()
~~~

In a real capture, use a fingerprint of the actual checkpoint, identify the
backend/version/precision, and supply the logical execution bytes for each
expert, including all expert tensors. Capture separate training and evaluation
sequences. Save snapshots locally as JSON; they contain routing metadata only,
but may still expose workload patterns. Do not publish them by default.
The 4096-pocket and 100000-request limits match the current replay engine.
For larger MoE models, declare an identical selected layer subset in both
captures. Subset results exclude other layers and do not represent whole-model
traffic.

~~~powershell
py -m phistream.pocketrotor_dispatch --train train.json --evaluate eval.json --budget-bytes 268435456
~~~

Comparison rejects mismatched manifests, reused IDs, identical event streams,
unknown experts, and missing or reordered token/layer events. It preserves
request order and binds both captures and the manifest to canonical SHA256
digests. Distinct IDs and hashes do not prove independent workloads or genuine
runtime provenance. All provenance is caller-declared.

The replay measures logical expert residency requests, not actual tensor reads,
PCIe movement, runtime overlap, token throughput or physical memory. Expert
groups are flattened in declared dispatch order; no inference occurs. Excludes
attention, embeddings, shared experts, KV cache and activations. Native backend
instrumentation, actual Qwen/GGUF trace collection and independent output parity
are Phase 04B and later gates, not features of this patch.

Ledger Above Ego.
