# PocketRotor convergence R09 - WaveLab mock comparator

**SYNTHETIC_MOCK_ONLY / HELD_FIELD / authority NONE.** No benchmark was
run. The standalone standard-library module scripts.pocketrotor_comparator
defines a pre-registered, bounded comparison and mock receipt adapter.
It imports no engine, does not execute an adapter command, access files,
query hardware, use the network, or install anything. It does not affect
any current runtime, production path, or default engine.

The contract allows PhiStream, Ollama, llama.cpp, and optional SpareCore
v0.1.28. SpareCore is an external benchmark candidate, not code to copy;
RTX 5070 compatibility is unverified. Its GTX 1650 numbers are not
WaveLab evidence. All values in the tests are original fictional values
and hashes. Exact artifact/revision fields are declarations, not
authenticity or independent evidence.

## Pre-registration and comparable trials

Freeze a fresh externally supplied experiment nonce digest, exact engine
revision and executable/artifact SHA-256 per arm, model family and
checkpoint revision, weight SHA-256 or null (UNKNOWN), explicit versioned weight format and
quantization scheme, cache-preparation recipe SHA-256 or null,
tokenizer/template/prompt/reference digests, digest of common semantic
settings, hardware identity digest, context/input/output token bounds,
thinking mode and device. The common semantic settings digest should
include the sampler, seed, threading, offload and other controls; each
future backend's independent implementation settings and mappings require
review. No private data is required for the mock. The contract does not
establish byte equivalence merely from identical model names or quality.
Non-equivalent byte hashes, unknown weights, different/unknown formats,
different/unknown quantization or cache-preparation identities, or any
other mismatching common configuration bar paired score. Configuration
differences are retained even when receipts also fail. Same reported file
hash does not establish actual use or authenticity.

Use the same methodology as prior paired A/B in
[PAIRED_REAL_PREFILL_AB](PAIRED_REAL_PREFILL_AB.md) and
[POCKETROTOR_E1](POCKETROTOR_E1.md), not their execution paths. For each
external comparator independently, compare PhiStream (A) with that
candidate (B). Exactly 4-20 even pairs, equal AB/BA order, deterministic
seeded shuffle, 0-2 unscored warmups for each arm before its trials, fresh
engine per slot, exact planned order and slot identity. Logical cold
and warm are separately frozen plans (not physical OS/NVMe cache claims);
a warm plan's per-slot fresh engine has a same specified unscored cache
preparation procedure before its request. A physical cache state is not
inferred. UNKNOWN cache state forbids paired score. Each arm freezes its
cache-preparation recipe SHA-256; warm_logical refuses missing recipes.
For cold_logical a null recipe remains UNKNOWN and prevents scoring,
not an assertion of physical cold state. Both arms must declare the
same recipe digest. The receipt explicitly binds its recipe and format
as well as the full engine and plan hashes. The v2 schema rejects v1
receipts. Weight formats are bounded (safetensors, gguf,
pytorch-state-dict, mock-format, UNKNOWN); quantization schemes are a
bounded explicit enum (fp32, fp16, bf16, int8, int4, q8_0, q4_0, q4_k_m,
mock-fp16, mock-q4, UNKNOWN or null). Unrecognized strings refuse;
UNKNOWN or null never qualify, even if both arms match. This is metadata
only, not a format loader or a proof of actual preparation.

Timing scope is fixed: preparation/setup is separate, request dispatch
to final response is wall time; TTFT includes request overhead and
prefill; decode is the interval for generated tokens after the first.
Setup duration is optional/UNKNOWN if absent and explicitly excluded
from the request-only wall score. Keep setup duration, prefill, TTFT,
post-first decode duration and token
count separately recorded as integer nanoseconds/counts. A future
adapter must establish consistent synchronization, timestamp definitions,
actual token and response boundaries and equivalence across engines;
unsupported scopes cannot be treated as the same experiment. There is
no real timer in this module. Never add TTFT to prefill or conflate
generation-only and setup-inclusive wall time.

The schema uses exact plan/engine hashes and slots; duplicates, stale
plan nonce/hash, engine drift, forged classification/authority and
timing/count contradictions refuse. Mock receipt status is OK, FAILED,
UNAVAILABLE, CANCELLED or UNKNOWN. Every slot appears in the report even
if absent, with explicit received flag. No auto retry. Fixture adapter
packages supplied values only. A missing value is null/UNKNOWN, not zero.
Peak RAM/VRAM, physical read/write bytes and energy microjoules are
optional; zero is a declared actual numeric sample, not an absence.
Greedy match count and task correctness must cover every declared output
token in every trial and all warmups for paired score. The mock quality
values are caller-declared and cannot qualify real inference.

Compute nearest-rank p50/p95 on complete successful trial groups only
(ceil(n*p/100)); incomplete/failed metrics retain per-slot values but
group summaries stay UNKNOWN with known/expected counts. Decode rate
counts tokens after first divided by decode duration (nanoseconds),
reported as exact rational tokens/s; zero continuation or unknown timing
yields UNKNOWN. No imputation. Complete core timing is required for
paired scoring, even if optional telemetry is UNKNOWN.

The plan freezes thresholds in basis points before evaluating results
(e.g. 500 median relative wall gain and 7500 faster-pair fraction).
Gain = (external wall - PhiStream wall) / external wall, even-pair median
and strict faster fraction, exact rational arithmetic. Include every
pair; no selection of winners. Unavailable or any unsuccessful warmup
or measured receipt, quality hold, timing unknown, unequal configuration,
weight uncertainty or unknown cache status prevents a score. Negative
mock scores are retained; thresholds are descriptive, not statistical
significance or physical evidence. The fixture uses PhiStream wall 100,
Ollama 125, llama.cpp 100, SpareCore 80 (fictional nanoseconds),
yielding mock +1/5, 0 and -1/4. These are arithmetic test cases, never
speed claims.

## Future field protocol - separately authorized, not executed

Select an exact, supported WaveLab configuration and compatible local
model before field activity. Independently review each pinned third-party
release artifact, runtime source/identity, model and license, adapter
limitations and actual weights. No external install, server, automatic
download, remote pipe-to-shell, SpareCore agent harness or automatic
execution here. Do not expose private prompts, paths, keys or weights.
If formats/quantization cannot produce byte-identical weights, report
the difference prominently and do not present an apples-to-apples win.
Reconcile existing model parity and all held R08 prerequisites as
applicable to the selected engine.

Separate owner approval must name exact revisions, local artifact/model
and workload digests, backend and device, resource floors/limits,
bounded execution/deadline/cleanup and expected side effects. Freeze
the prompt and tokenization/template, context, thinking and generation
settings before doing any real run. Require independent correctness
reference, observable placement, calibrated comparable timing boundaries,
fresh-engine warm/cold logical state, all trial order, full peak RAM and
VRAM source/timestamps and units, observed physical I/O and energy only
where meaningful. If measurements disagree (as previous WSL2 experiments
did), retain both source observations, do not fabricate free headroom.
See [SECOND_MACHINE_REPLICATION](SECOND_MACHINE_REPLICATION.md).
Record failed/unavailable/cancelled cases and cleanup, preserve original
logs/receipts, require exact-head independent review of results. No
performance conclusion without reliable measured, comparable evidence.
This rung does not admit R08 whole-model or live R10 integration.

## Offline fixture tests

    python -m unittest discover -s tests -p test_pocketrotor_comparator.py -v

Tests exercise balanced schedules, warmups, ordering, exact plan/engine
bindings, comparable positive/tie/negative arithmetic, nearest-rank
percentiles, post-first decode math, failed/unavailable/cancelled/missing
slots, unknown metrics, unequal weights/config, stale/altered/malformed
receipts and bounded metadata. The initial independent review held v1 due
to absent explicit format and warm-preparation identity; v2 adds both,
refuses unknown quantization even when both labels are equal, and tests
stale/mismatched recipes. The original head and review remain on the PR.
No real runtime or physical acceptance.