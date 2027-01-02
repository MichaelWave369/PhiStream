# PocketRotor convergence R10 - PhiElastic / Infinite Home mock bridge

**SYNTHETIC_FIXTURE / authority NONE / production HELD /
default disconnected.** This is the final offline rung, not activation.
The pure script scripts.pocketrotor_elastic_bridge implements a versioned
mock capability/admission decision. It has no runtime import or dispatch,
network, filesystem access, device query, clock, trust enrollment,
lease/reservation, model load, provider, service or production path. It
does not replace any engine, modify any default, select a fallback, or
change another repository. No attached model, UI, actual Home or
PhiElastic runtime adapter is wired.

## Read-only source crosswalk (not an integration)

PhiStream base: 95690bfb2e4a1bb040a3b60540733092ce058e5f.
- phistream/memory.py blob a39a8a12fe16fe6262360a643d945e2908030437:
  PHISTREAM_MEMORY_PREFLIGHT_V1 estimates checkpoint/model working set,
  retained KV and active workspace against policy (optionally capped
  by observed free bytes), REVIEW_REQUIRED or BLOCKED_BY_POLICY.
  It is not actual peak measurement, a fit guarantee or consent.
- phistream/hardware.py blob 6eb58a592465cb050fbe5b98a710f0c8fd340cc0:
  PHISTREAM_HARDWARE_SNAPSHOT_V1 includes ephemeral OS/CUDA/disk
  observation, not allocation/lease, inference, disk throughput or
  a benchmark. Do not expose raw local paths.
- R09 mock comparator scripts/pocketrotor_comparator.py blob
  6656b53f0cc15673780ec990bc29bd64d1250a20: synthetic declarations only,
  no field acceptance. R08 remains HELD_DEPENDENCY.

Read-only PhiElastic369 public pin
c819ffc546e3207c60ded1832fe067627a33bf97:
- [contracts.py](https://github.com/MichaelWave369/PhiElastic369/blob/c819ffc546e3207c60ded1832fe067627a33bf97/phielastic/contracts.py)
  blob 80caeb5dc6ff255fcaa185e914806bfad3882161: synthetic Request,
  Snapshot, ConsentFixture and Profile; lab, risk, task, hashes,
  token/deadline bounds, age, resource reserve.
- [policy.py](https://github.com/MichaelWave369/PhiElastic369/blob/c819ffc546e3207c60ded1832fe067627a33bf97/phielastic/policy.py)
  blob 0c43d507a46e438220761e8a498bfb2e0945ad52: pure shadow recommendation
  for qualified synthetic profiles; SHADOW_ONLY and no execution or
  production authority. Its minimum GPU/RAM reserves and task limits inform
  this new independent fixture. No source copied, dependency added,
  external package imported or profile selection integrated.

## Contract responsibilities and fixture scope

Every envelope carries schema phistream.elastic-bridge.mock.v1,
classification SYNTHETIC_FIXTURE, authority NONE, and an exact kind.
Unknown version, field, malformed type, oversize scalar or resource
list fails closed before unbounded serialization. Bounded container
snapshots capture at most schema-count-plus-one dict items or seven raw
resource entries; only fixed-size verified canonical copies are used.
Observed structural/reference drift refuses before hashing. This is not
continuous writer exclusion or a concurrent admission/reservation service;
a transient unobserved ABA mutation cannot be detected by a pure
snapshot. External immutable custody remains a separate requirement. Integral bytes only
(no float, bool or implicit MiB rounding); content hashes bind canonical
bounded declarations, not authenticity, actual placement or approval.

- PhiStream owns the capability declaration: exact model/backend,
  node/epoch and device identity; context/output limits, one exact
  per-resource identity and conservative declared estimated demand in
  bytes for the whole frozen maximum scope. CPU requires RAM and disk;
  CUDA additionally requires VRAM. Accelerator/distributed may be
  represented as unsupported, not auto-selected. Unsupported is not
  a fallback. No resource estimate is derived from a caller's claim
  of actual fit; this fixture tests arithmetic on the declared demand.
- PhiElastic owns advisory policy: one declared matching device, policy
  version elastic-shadow-v1, configured reserve per resource, bounded
  maximum sample age. The existing synthetic upstream reserve floors
  are RAM 4096 MiB and VRAM 2048 MiB. This independent fixture adds a
  conservative illustrative disk floor 1024 MiB, not a change to upstream
  policy. Effective reserve = max(configured reserve, fixture floor).
- A request is restricted to the mock lab, exact capability/policy hashes,
  node/epoch/device/model/backend/input digests, request/consent references,
  explicit task/risk, token bounds and mock timestamp/deadline. The task
  limits remain reflex 2000, routine 8000, analysis 30000, deep 120000 ms.
  Feasibility never means a live profile or lease. Risk other than low
  requires human review; no runtime delegation.
- A synthetic consent envelope binds exact request digest (including
  capability/policy, input, time, scope and references), mock lab subject,
  matching reference, explicit fixture_allow/fixture_deny and bounded
  issue/expiry interval. It is not a signature, grant, real permission
  or substitute for external PhiTrust/owner review. No automatic retry,
  replay prevention or durable reservation service is implied; repeated
  pure function input merely reproduces a non-authoritative evaluation.
- A synthetic snapshot identifies its caller-declared sample ID,
  node/epoch/device, observed time and bounded resource rows with
  exact resource identity, total/free bytes or explicit null; contention
  is explicit. Per-resource identities must match capability scope;
  duplicate/aliased/unexpected rows fail closed, not silently discard.
  Freshness is relative to injected mock monotonic time within the
  request interval (up to 300 seconds, policy may be stricter); no
  actual wall-clock or hardware observation. Unknown counters remain
  unknown. Contradictory free > total or total = 0 dominates arithmetic,
  retaining bounded counter rows; never invent a conservative fused
  measurement from inconsistent samples.

## Admission arithmetic and dispositions

Need = estimated demand + effective reserve, independently for every
required resource. Equal total/free to need is arithmetically feasible.
No combined cross-device pool or free sum. If total < need, REFUSED;
if total >= need but free < need, DEFERRED. Contention also defers.
Inconsistent resource identity/counters, invalid/stale source, scope,
consent, authorization-shaped class or future time HELD. Missing
snapshot/counter UNKNOWN. If different resource rows are missing and
insufficient, the aggregate is UNKNOWN and the individual refusal
remains visible; any contradiction is held first. Explicit
cancellation or expired deadline refuses. Unsupported capability/device
gets UNSUPPORTED, not another backend. No resource/quality claim follows
from synthetic arithmetic. Decision status SHADOW_ONLY on completely
feasible fixture is not production READY. Every result independently
has execution_allowed=false, production_authorized=false,
production_status=HELD, lease_granted=false, fallback_allowed=false,
default_disconnected=true, authority NONE.

An evaluated resource result carries SHA-256 of canonical capability,
policy, request, snapshot, consent, injected time and cancel state.
Malformed or early-refused inputs need not be hashed; such results
have null evidence_sha256 and reason, not fabricated receipt. Valid
counter rows and failed/unknown conditions stay in output where
evaluated, no mutation of caller inputs. An external owner-controlled
audit ledger must preserve independently attributable inputs/results;
this pure function has no durable custody, reservation, trust or
concurrent-resource coordination.

## Separate future live qualification (not authorized here)

Real integration requires R01-R03 native physical acceptance and
R08 supported whole-model parity, R09 comparable independent measured
benchmark and device-specific resource evidence for the intended route.
A native PhiStream execution capability must be verified for exact
checkpoint/backend/device; PhiElastic policy/admission and external
PhiTrust authority must be independently qualified; Infinite Home must
consume actual versioned contracts only after explicit separate owner
authorization for each affected repository. Real demand, physical
measurement identities/times and contradictory sources require review;
bounded concurrency, exclusive/retained reservations, cancellation,
cleanup and no implicit fallback all require independent field gates.
No automatic dispatch, trust promotion, cross-repo changes or deployment.
Existing Ollama and other integrations remain untouched.

## Offline tests

    python -m unittest discover -s tests -p test_pocketrotor_elastic_bridge.py -v

Original synthetic arithmetic compares actual fixture decisions against
independent total/free/reserve boundary rules over CPU and CUDA-declared
mock rows; no physical CUDA invocation. Cases include equal boundaries,
contradiction dominance, missing counters, duplicate/alias identity,
staleness/future/time scope, exact consent bindings and denial,
timeout/cancellation, invalid types/versions and bounded hashing.
Every decision asserted disconnected, non-authoritative and without
production, execution, lease or fallback permission. The first independent
review found that appending 1000 entries after the original list length
check resulted in HELD but hashed/emitted 1002 rows. Repair1 preserves
that negative in the PR history, snapshots the list within a fixed cap,
rejects observed growth and same-length reference replacement, and bounds
dictionary snapshots/rechecks. Deterministic mutation injections exercise
those refusals; no actual concurrent admission or resource work.