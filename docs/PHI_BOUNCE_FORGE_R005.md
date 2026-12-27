# ΦBounceForge369 R005 — WaveLab-only bounded CUDA qualification

R004 merged; GitHub Actions run 52037593920, job 160898576124, mandatory
native CPU parity step passed. R005 builds a candidate diagnostic,
not a report of real RTX 5070 execution. No changes to Infinite Home,
Vessie, existing authorization, provider processes, or R001 run schema.

## Offline first (no hardware access)

```powershell
python -S -m phistream_bounceforge.cuda_qualify plan
```

Installed alias: `phi-bounce-cuda`. Plan uses only Python standard
library. It declares policy constants, not observed hardware.

## Separate human-approved WaveLab steps

Do not run concurrently with existing Vessie/provider workloads.
Use the existing operator-owned checkout/environment on D: if desired.
Do not install drivers or dependencies automatically, stop active
processes, change provider authorization or clear memory of other jobs.
The following are examples, **not automatic authorization**; select
the actual CUDA-visible device index, not assumed physical numbering.
Confirm a genuinely quiescent GPU window before **both** steps.

1. Operator-reviewed, approved probe (may create a CUDA context;
   does not create model tensors or run the fixture).

```powershell
python -m phistream_bounceforge.cuda_qualify probe --device-index 0 --confirm-wavelab --confirm-quiescent --approve-probe
```

2. Only after reviewing the probe and obtaining separate approval,
   in a fresh CLI process, one bounded fixture:

```powershell
python -m phistream_bounceforge.cuda_qualify qualify --device-index 0 --confirm-wavelab --confirm-quiescent --approve-diagnostic
```

Operator declarations are not authentication of machine identity or
an exclusive GPU reservation. CLI validates flags before importing
Torch. No CUDA call is made by `plan`. A probe samples selected CUDA
device name/capability, free/total memory and process allocation counters.
The exact desktop name NVIDIA GeForce RTX 5070 and a 11–13 GiB reported
total window are required; virtual device mappings can affect
observations, and genuine cards with different reported names may
be conservatively rejected. Capabilities are observed, not assumed.
No fallback to CPU after a blocked CUDA operation.

## Resource policy

- Require 3 GiB free at initial and immediately pre-fixture observations,
  zero allocations/reservations in the dedicated Torch process.
- Re-run the R004 CPU gate between observations. If device observations
  change or free memory falls below the gate, stop without launching CUDA
  fixture tensors.
- Apply a 256 MiB per-process PyTorch caching allocator limit, record
  actual peak allocated/reserved bytes and reject peaks outside policy.
  Require at least 2 GiB free after the fixture.
- This is **not a hard total VRAM or wall-time bound**. CUDA context,
  library allocations, other applications and workload races are outside
  the allocator cap; the cap may not be supported by a given allocator/
  environment and failure rejects the diagnostic. No external workload
  detection, broker/lease, reservation or process termination. Use
  a fresh CLI process, never embed in the long-lived Home.
- No speed claim: fixture wall time is recorded for diagnosis only.

## Numerical diagnostic

Same original hidden-12, depth-2, seed-369 FP64 arithmetic fixture
as R004; four mini-batches of 16 per arm. Perform eight tiny CUDA
optimizer updates (four baseline, four ANC). Both CPU Torch and CUDA
Torch separately compare against the same independently differentiated
CPU NumPy reference, not directly against one another; GPU tolerances
rtol 1e-8 and atol 1e-10, exact classification accuracy. The first
gradient is amplified only for a clipping stress test. Check weight
device/index and dtype, initialization, logits, loss, gradients, norm,
updated weights, final loss/accuracy, finite values and positive GPU
allocator evidence. No full training, persistent weight artifact,
activation, model registration, mixed-precision or production readiness.

Receipt is printed as JSON to stdout only. Save locally if separately
requested; never auto-upload. Review status, observations, version,
source hashes, parity maxima and memory peaks. A blocked policy exits
2 with a blocked receipt; runtime/import/parity errors exit 2 with
a typed rejection on stderr, and no success receipt. If the driver
or process stalls, operator retains control. Do not interpret silence
or process failure as success. No fabricated telemetry.

## Evidence and acceptance gates

Local checks: 25 targeted tests passed (eight newly mocked policy tests,
17 existing non-Torch tests); three native Torch tests skipped locally
because Torch is not installed. Tests simulate observations, policy,
approval refusal, memory drift, allocator/reserve rejection and fixture
failure; fake data are not CUDA proof. Existing CI installs CPU Torch
and exercises R004 regression parity; R005 CI runs only offline plan
and mocked gates. Actual GPU path, context cost and physical CUDA parity
unverified pending separately approved WaveLab diagnostic.

Next R006: review genuine R005 receipt and independently verify
physical device and parity; only then consider a bounded training worker
with explicit execution permit, resource arbitration and separate
replay/verification contract. No automatic activation or release.
