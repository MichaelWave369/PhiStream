# ΦBounceForge369 R006 — supervised CPU rehearsal / GPU blocked

R005 merged and its GitHub CI run 52049128961 passed. No physical RTX
5070 receipt has been supplied or independently reviewed. The R006
candidate deliberately contains **no GPU training launch path**.
It rehearses the supervisory contract on the proven NumPy CPU lane.
Existing training, Vessie/Infinite Home, authorization, providers and
R001–R005 schemas are not changed.

## Offline plan (no Torch/NumPy import or hardware query)

```powershell
python -S -m phistream_bounceforge.supervisor plan
```

Installed alias is `phi-bounce-supervisor`. The plan always labels GPU
blocked, no training authorization. There is no live service, agent
dispatch, external process control, resource broker or automatic start.

## Explicit CPU rehearsal

Use an existing, trusted, operator-selected local workspace (prefer D:
on WaveLab); keep output in a gitignored artifacts directory or outside
the repository. Only run with separate human approval:

```powershell
python -m phistream_bounceforge.supervisor rehearse --workspace "D:\PhiStream\Experiments" --approve-rehearsal
```

The path is an example, not automatically created. A fresh supervisor ID
directory contains stdout.log, stderr.log, supervisor.json and worker/
with exactly one original run directory. It starts a fixed Python module
command, no shell, no receipt-controlled command, no arbitrary params:
12 optimizer updates per arm, hidden 12, depth 2, batch 16, seed/split
369, LR .003, report every 5 and final; CPU NumPy, child-only single-thread
environment hints and CUDA visibility hidden. No parent environment changes.

The direct child has a 60-second subprocess timeout; the fixed trainer
does not spawn descendants. No job-object or process-tree containment,
no hard parent-side wall-time bound, no other-process termination.
An interrupted/time-out/failed child never earns a success receipt.
A sudden parent/system crash may leave a STARTED or incomplete receipt;
never infer a success or live status from its presence. Preserve artifacts
for inspection. Each attempt uses a new directory, no resume or overwrite.
The local trusted directory/checkout boundary is not adversarial concurrent
filesystem containment.

Success additionally requires exactly one expected child directory,
the frozen config and backend, R002 event/receipt binding, and independent
NumPy load/hash/holdout replay of both checkpoints. The supervisor receipt
binds the reviewed child receipt digest and event count. No model
registration, active weights, upload, or promotion. The supervisor itself
does not alter the training files. Renderer: use R002 snapshot CLI on
the child run and R003 offline panel separately.

## Structural R005 receipt review

After **separate** WaveLab R005 approval and actual diagnostic, retain
the local JSON receipt; it is not a permit. For a trusted local file:

```powershell
python -S -m phistream_bounceforge.supervisor review "D:\PhiStream\Experiments\r005-receipt.json"
```

Read-only bounded duplicate-rejecting JSON (256 KiB), current raw source
digest match, exact R005 policy fields and declared successful state,
observations/selected device consistency, fresh pre-fixture thresholds,
post-reserve/peak checks, expected CPU/GPU parity record and finite
nonnegative recorded maxima. Same source bytes are required (including
line endings); mismatched versions must be reviewed, not bypassed.
This does NOT replay the numerical calculation, establish freshness,
authenticate machine or receipt, certify exclusivity, or prove the
reported maxima satisfy per-element tolerances. A sufficiently forged
consistent receipt is indistinguishable from genuine evidence here.

A structurally consistent receipt returns
R005_RECORD_CONSISTENT_REVIEW_REQUIRED, always with gpu_launch_enabled,
gpu_authorized, hardware_attested, numerical_parity_replayed and
receipt_authenticity_verified false. Malformed, mismatched, or blocked
receipt exits 2. No input can enable GPU launch. A separate physical
review and a future explicitly approved resource/worker design are
required before adding any GPU training path.

## Local evidence / known limits

One real supervisor CPU rehearsal completed with two fresh final
checkpoint arrays and 22 recorded events, both verified. Targeted suite:
30 passed, 3 native Torch skipped locally (Torch unavailable).
New tests cover real CPU subprocess/replay and tampered weights,
mocked timeout/interruption/child/output failures, missing approval,
synthetic consistent/malformed qualification receipts and the
always-blocked GPU path. Mocked failures are not actual timeout or
physical hardware evidence. CI runs existing CPU Torch gate and all tests.
Actual Windows WaveLab supervisor execution has not been checked here.
No GPU launched; no full production model or authority claim.

Next: owner approves a quiescent physical R005 probe; separately
approves tiny qualification fixture; review genuine receipts and
independently verify selected GPU. Only then propose a separately
approved GPU worker milestone. Preserve the ongoing Home recovery and
provider authorization boundaries. Ledger Above Ego.
