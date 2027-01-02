# PocketRotor convergence R08 - whole-model architecture gate

Status: **HELD_DEPENDENCY**. Documentary protocol only. This rung does not
implement or qualify a decoder, execute a model, dispatch a workflow,
download weights, activate production, or grant native/field authority.
The existing engines and default selection remain unchanged. A merged
document and ordinary CPU CI do not resolve the dependency hold.

## Exact prerequisites and evidence boundaries

Document basis: PhiStream main
`4637b8cdaaf91c89453182c7a507a0f726c351d9`.

| Gate | Exact merged source | Available evidence | Missing field prerequisite |
| --- | --- | --- | --- |
| R01 / E5-A | `a09995def77a30b08764737c38ec55d7e2ef39a1` | Offline receipt consistency, synthetic native class smoke, CPU CI 53231133757 | Owner-approved, independently attributable actual pinned pretrained run/capture with verified checkpoint, runtime and original E5 event/train/holdout correspondence. Intake found zero manual E5 workflow runs. Caller-declared report identity is not provenance. |
| R02 / 07B | `984a15d1a554a5136f297cbbcb81c00c4816f263` | Tiny original routed-only packed CPU fixture and dense oracle, CPU CI 53231883660 | Actual native selected ID/weight order, source layout and selected-byte digest correspondence, fixed native parity on the approved local checkpoint; shared expert and entire-layer effects not covered. |
| R03 / 08A | `459cf2be38288b62a24f23b9be1e3a992f37aacf` | Original CPU-tensor tier fixtures and logical recency comparisons, CPU CI 53232646010 | Physical placement and resource/transfer witnesses for the approved device, native model output parity and bounded scratch/staging/cache lifecycle. Logical copy counts or CPU proof do not qualify GPU. |

All three prerequisite rows are HELD_FIELD. All three must be satisfied
for the intended whole-model experiment on the same checkpoint/runtime/
device scope. A change of scope requires renewed review, not a carryover.
R04's policy arithmetic and negative nested-versus-LRU results remain
logical evidence; neither R04 nor other later offline rungs fills the
missing physical qualifications.

## Candidate identity and frozen topology

The first proposed field target remains the original E5 pinned
`ibm-granite/granite-3.0-1b-a400m-instruct`,
revision `23d6629dbac8c0a0652f28991f62bb75157c02e3`,
published safetensors SHA-256
`f7ae1cee56a9ea6c5360437b1c0407f8d84816b2cc75470f4e7e5236fa2a07dc`.
The historical E5 runner pins transformers 5.21.0. Its documented
24 routed layers, 32 experts/layer and top-8 selection are not a
complete whole-model implementation specification. No assertion here
about shared expert presence, packed orientation or actual runtime class
topology beyond the E5 declarations is independently qualified.

A separate owner-approved field packet must freeze actual local
checkpoint/config/tokenizer/template hashes, library/runtime versions
and code identities, native oracle identity, architecture fields and
dtype/layout, position/cache semantics, complete layer/component order
and tensor shapes, workload and token IDs. Before execution, independently
review actual native source and supported topology; missing/ambiguous
components, shapes, identities, or unsupported layout are HOLD, not a
guess or fallback. Use the original pinned local model only, never a
substitute fetched automatically. Respect the upstream model license.

## Proposed future test ladder (not executed)

1. Establish the native reference only, with exact preprocessing and
   deterministic settings; freeze input tokens, teacher-forced sequence,
   reset boundaries, expected component outputs and comparison policy
   *before* evaluating a candidate. Reconcile R01 native observations
   including 24 x (32 train + 16 + 16 holdout), chronological ordered
   top-8 selected IDs and independently retained report/capture identity.
   Equal traces alone neither prove provenance nor prove input reuse.
2. Verify the actual local source and selected shard slices in separately
   accounted phases. Freeze ordered native expert IDs and corresponding
   coefficients bit-exactly, with no rerouting, sorting, normalization,
   replacement or zero-weight skipping. Compare the selected routed
   component with the independent native execution reference, including
   exact slice orientation and digests, selected-only accounting and
   the pre-existing R02 1e-5 rtol / 1e-6 atol FP32 fixture tolerance.
   Native dtype and component-specific tolerances need predeclared,
   reviewed numerical budgets; do not quietly widen them to pass.
3. Qualify the actual cache/staging path independently on the proposed
   device and checkpoint: identity and selected bytes, cold/warm/hot
   residency witnesses, physical placement, bounded scratch and retained
   tiers, measured copies/transfer accounting, high-water resource
   observations against declared floors, cancellation/error cleanup.
   No placement claim from configuration or an absent telemetry signal.
   Preserve failures and never import a different device's result.
4. Test each supported native component separately against the frozen
   reference: embedding; native pre/post normalization and epsilon;
   attention, causal mask, exact absolute positions, native RoPE and KV
   semantics; residual order; router and routed experts; any shared
   expert only if actual source confirms it and its contribution/order
   is independently tested; native output/final norm and LM head.
   Unsupported topology refuses before operation. Verify every layer's
   intermediate values, dimensions, finite values and token ordering.
5. Compare complete supported layers, then one whole-model forward with
   teacher-forced tokens and logits, and only then a bounded continuation.
   Require exact greedy token identity at every compared step (not
   merely close logits), tolerance-close component/logit values under
   the frozen rule, exact KV length and absolute positions, per-layer
   KV parity under the declared precision policy, no hidden fallback or
   stale state reuse. Include reset/replay, repeatability and error/
   timeout/oversize/malformed identity refusal. Record discrepancy,
   unsupported, missing or failed comparisons; do not suppress them.
6. A separate independent review must match the exact candidate code
   and frozen reference plan, all receipts, component and whole-model
   parity, resource measurements and observed cleanup. A passing
   bounded experiment would qualify only that exact test scope, not
   general quality, speedup, other models/devices or production admission.

No step was executed by R08. Existing R05 chunked dense Llama examples
are not proof of native Granite chunked semantics. R06's Q8S32 fixture
storage is not a native/GGUF loader or a quality guarantee. R07 immutable
KV precision work is not a native KV integration; Q4 quality HOLDs
at 0.49000000953674316 (>0.2 limit) and 0.04899999871850014
(greedy token changed despite tolerance) remain negative evidence.
Any optional quantized or segmented path must be separately qualified
against the original unmodified reference before it becomes eligible;
no automatic substitution or fallback is allowed.

## Authorization and receipts

No executable field plan is authorized by this document. Seek separate
explicit owner approval of the exact local source location and immutable
checkpoint hash, execution/runtime candidate and native oracle hashes,
one specific machine/device, bounded public/approved workload, capacity/
reserve RAM and disk and where relevant VRAM/thermal limits, deadlines
and continuation/response limits, expected local state effects, logs and
cleanup/reconciliation procedure. Establish independent observation and
fail-closed resource admission before any actual workload. No installation,
download, remote code, service start, GPU/physical execution, or production
wiring inherits this document's approval. On timeout, refusal, resource
breach or ambiguous cleanup, stop; preserve the result, report UNKNOWN
where measurement is absent and require a separately authorized successor
attempt. No automatic continuation or retry.

Proposed receipts must bind exact code/reference/checkpoint/input and
scope hashes; version, hardware and placement witness; test identifiers,
bounded metrics, complete outcomes and negative evidence (including
unsupported/canceled); owner decision scope, observed cleanup and
independent reviewer exact-head disposition. Hashes show correspondence
to retained bytes, not independent provenance or owner consent. Missing
evidence remains a hold. Do not publish private model bytes, token streams,
credentials or private prompts. Any actual results must be retained and
reviewed before a claim is promoted.

## Documentary disposition

R08 is HELD_DEPENDENCY, not a passed full-model phase. Offline review may
accept the accuracy and boundary of this documentary protocol only.
R09 comparator fixtures and R10 admission mock can be independently
eligible without claiming that R08's field prerequisites have passed.
No code, configuration, weights, licenses, existing receipts, inference
backend, defaults, or other repository changes are part of R08.