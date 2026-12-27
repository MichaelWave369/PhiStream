# ΦBounceForge369 R002 — read-only training construct adapter

R001 is merged and has a passing CI run. R002 is a separately reviewable
adapter from **recorded** training events to a narrow render snapshot. No
existing training, inference, model registry, ANC authority, or Vessie
installation changes. No live scheduling or CUDA.

## Operator usage

From a PhiStream checkout, with a previously generated **quiescent**
R001 run directory explicitly selected:

```powershell
python -m phistream_bounceforge.event_bridge artifacts/bounceforge/run-REPLACE_WITH_PRINTED_ID
```

The installed alias is `phi-bounce-events`. This consumer uses only the
Python standard library. It does not need Torch, NumPy or checkpoint files
and does not start training, make requests, write files, or probe hardware.
The CLI emits a single allowlisted JSON snapshot on success; rejection
returns exit code 2 and no JSON on stdout. Use a local copy, not a directory
being actively written. No polling, filesystem watcher, or server is included.

## Renderer contract

Schema: `bounceforge.construct.snapshot.v1`.

- `status`: `RECORDED_COMPLETE_HASH_BOUND` if a completed R001 receipt
  binds the entire ordered event stream and config/dataset hashes and
  matches measured initial/final events. Otherwise a valid incomplete
  prefix is labeled `RECORDED_INCOMPLETE`. A malformed stream is rejected.
- `live_state`: always `UNKNOWN` (not running, idle, stale or crashed).
  The bridge cannot determine process liveness or freshness.
- `planned_steps_per_arm`, `event_count`, `expected_event_count`,
  `uncommitted_fragment`, `last_elapsed_s`: recording properties. An
  uncommitted final fragment is ignored only for an incomplete receipt.
- `arms.baseline` and `arms.anc`: last observed stage/step, first and most
  recent verified-event metrics, observed initial/final checkpoint digests.
  Missing evidence remains null / NOT_OBSERVED. A step reported after
  adaptation may be ahead of the last measured verification step.
- `authority`: always RESEARCH_ONLY_NOT_A_RELEASE. No executable content
  or general receipt fields passed through. No authorization or activation.
- `checkpoint_contents_verified`, `hardware_attested`,
  `training_started_by_bridge`: always false.

The state machine accepts precisely the R001 ordering, both arms, the
configured reporting cadence, bounded UTF-8 JSON and finite numbers.
Checks include duplicate keys, unknown fields, incorrect run ID, invalid
stages or step sequence, inconsistent genesis/ingestion, receipt
mismatch, and intact recorded hashes. It does not recompute loss, inspect
weights, validate full training config or prove provenance. For weight and
holdout replay use the R001 verifier separately. Hashes are consistency
checks on trusted operator-local artifacts, not signed attestations.
The snapshot's projected data is still untrusted display data. Use only
quiescent local recordings; not an adversarial concurrent-writer sandbox.

## Construct mapping

| Recorded stage | Display meaning |
|---|---|
| NOT_OBSERVED | No event for this arm |
| genesis | Random initialization event |
| ingestion | Synthetic input/data event |
| adaptation | Optimizer update reported |
| verification | Actual observed train/holdout metrics |
| crystallization | Checkpoint digest recorded, not independently verified |
| emergence | Research candidate event only |

Formation, reflection and coherence are not separately instrumented by
R001; keep unavailable, never synthesize their telemetry. All percentages
must be labeled recorded progress; no GPU values or live process indicators.
Relay should explicitly choose a run directory, invoke the read-only
adapter through an existing authorized command boundary, consume stdout
only on successful exit, validate schema and display metadata. Never
execute any field or infer permission. On rejection retain no success
state, and on incomplete recording indicate incomplete/unknown. No Vessie
code has been changed. Exact desktop integration remains a separate
physical acceptance step; the existing loading construct must be inspected
before changing it.

## Evidence and next gates

Local tests generate actual short CPU training runs and check complete
and incomplete snapshots, the bridge with removed weight files, no
writes, strict event transitions, duplicate/nonfinite input, and
tamper/mismatch rejection. The three existing R001 recorded runs were
also consumed without model loading. This is candidate integration
evidence, not independent verification, release authorization or CUDA
qualification. Existing PhiStream full CI must pass before merge.

Next: Relay reviews the real loading construct, wires this read-only
snapshot into a **separate** training mode, and demonstrates replay on
WaveLab with no live actions. Only afterward consider a supervised live
worker with explicit training approval, GPU contention controls, and
independently evaluated PyTorch/CUDA reference parity. No active
production model promotion.
