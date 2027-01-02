# PocketRotor Phase 09C / convergence R07

Offline immutable synthetic KV precision fixture. Actual pretrained
quality, long-context validation, device placement, runtime and production
all **HELD_FIELD**. No changes to SINGLE FP32 KV or any existing decoder.

scripts.pocketrotor_kv_precision.freeze_contract binds caller-declared
synthetic checkpoint SHA, canonical post-RoPE key/value semantics, exact
layer/head/dimension shape, context/position, precision and recent policy.
At most 4 layers, 4 heads, even dimension 2..64, context 64. FP32 is exact
reference; FP16 is homogeneous binary16 baseline; Q8 and Q4 are older-token
candidates with explicit recent FP16 window 0..16. No silent fallback.
For a positive recent window aging older tokens are quantized from the
already retained FP16 representation, not a hidden original FP32 copy.
This may compound error. For a zero window quantization is directly from
supplied original FP32.

Q8 signed symmetric per-head FP32 scale and int8 [-127,127] (not arbitrary
GGUF). Q4 per-head FP32 scale and two signed+7 codes per byte, low nibble
first, code 15 reserved. Canonical zero and saturated nonzero codes,
finite representable values only; ties-to-even. FP16 overflow or
unrepresentable quantized scale refuses. Every record binds original FP32,
actual encoding-input, immutable payload and decoded FP32 digests, exact
layer/position/role/head shape/model semantics and precision.

begin/append produce immutable state versions and exact state digest;
append verifies complete contiguous layers/position, no mutable aliases,
and does not mutate the original state on success or refusal. Old states
explicitly remain caller-owned; the cap applies to each returned state,
not aggregate old snapshots or process allocator. Before new record or
demotion encoding, compute exact retained payload + canonical serialized
metadata/contract bytes and conservative separate append/demotion
logical byte workspace, including canonical metadata validation size plus
one-record serial codec budget. State digest streams fixed record hashes,
not a context-sized temporary digest list.
Selected read requires separate decoded FP32 output cap, validates
metadata and digests, and returns immutable bytes. No whole model source
authentication or peak process-memory guarantee.

review_record_source checks exact separately supplied original digest
and deterministic input/encoding chain, including FP16 demotion, and
reports realized original element error (no inferred quality). A forged
mutually consistent state is not independent checkpoint proof.
review_fixture_logits compares tiny caller-declared exact FP32 logit
buffers under fixed absolute tolerances FP32 0, FP16 .003, Q8 .025, Q4 .2
and required first-argmax equality. An error or changed greedy ID is
QUALITY_REGRESSION_HELD, never silently normalized or discarded. These
thresholds are research fixture gates, not evidence of model quality.

Tests use independent Python dot-product/softmax attention and fixed
fixture projection across FP32/FP16/Q8/Q4, known exact nibble/signed/zero
vectors, recent/older context growth, chunk grouping, source/demotion
chain and immutable states, serial/transient/retained/selected-output
caps, malformed layer/position/metadata/bytes and unsupported precision.
Actual one-token Q4 fixture logit error and in-tolerance greedy change
both remain held, in addition to explicit review negative controls.
Any real field comparison needs the same checkpoint, reference and
held-out long-context workload with separate explicit owner approval.

## Observed original fixture negatives (local Python 3.14)

The actual one-token Q4 attention projection with synthetic source
[.49,7,.51,0,0,7,0,0] retained 48 payload bytes and 3475 canonical
metadata bytes. Max absolute logit error 0.49000000953674316 breached
0.2; greedy 1->1, QUALITY_REGRESSION_HELD. State SHA
b9c60fe1abf02c344c64769d657b130b7968ef1532f1e0e72c73c89a386f30db.

Source [.041,.7,.049,0,0,.7,0,0] retained the same payload/metadata
sizes; max absolute logit error 0.04899999871850014 was within 0.2 but
greedy changed 1->0, QUALITY_REGRESSION_HELD. State SHA
df2b4921499594d599c6fcd82a7aa6b7807968748818ec992cbce5dcb3edadea.
Neither candidate qualifies as model-quality evidence or field admission.

## Independent review repair 1

Initial head 93f1383fd079c54df3debcc8982ea26701f096c9 passed hosted
CI 53236407438, but independent review correctly held malformed begin
input: a 5,000-character unknown key was serialized to 5,555 bytes
before rejection, exceeding the 4,096 metadata bound. Repair validates
exact plain dict type and 18 fields before copying, bounded known keys,
strict fixed derived schema/types, and all dynamic scalar ranges via
canonical freeze before serialization and digest. The caller declaration
is never serialized; only the rebuilt canonical object is. Regression
traps serializer invocation for enormous keys, oversized integers,
wrong fixed scalar types, excessive profile/digest and oversized dict.
Previously accepted numerical cases and Q4 negative metrics unchanged.
Fresh exact-head review and hosted CI required.
