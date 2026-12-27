# ΦBounceForge369 R003 — portable training construct panel

R001 and R002 are merged with passing CI. R003 is a renderer candidate for
Relay, separate from the existing Vessie/Infinite Home desktop and installer.
The repository search did not locate the exact physical loading construct;
no desktop code was guessed or changed.

## Preview and verification

From the PhiStream checkout, open
[construct.html](bounceforge/construct.html) in a local browser (keep
construct.js and construct-ui.js beside it). Select
[sample_snapshot.json](bounceforge/sample_snapshot.json) from the same folder.
The sample is the actual R002 snapshot of the R001 seed-369 CPU experiment,
50 recorded events; no weights or user content. No auto-loading of sample,
network, live status, training controls or model execution.

Generate a snapshot from your own quiescent R001 recording with the R002
module:

```powershell
python -m phistream_bounceforge.event_bridge artifacts/bounceforge/run-REPLACE_WITH_PRINTED_ID
```

Save the successful stdout as UTF-8 JSON, select it in the panel. If
the command fails, do not import its error output. On Windows PowerShell 5
do not use default UTF-16 redirection; use an explicit UTF-8 writer without
a BOM (or PowerShell 7 UTF-8 redirection).

The renderer uses only local JS and CSS. The pure projection validates
schema, exact keys, authority claims, metric ranges, stage/step consistency,
counts against plausible R001 reporting cadence and arm ordering.
It accepts incomplete snapshots, displaying no unobserved metrics and
distinguishing recorded progress from current process state. File reads
are bounded to 256 KiB. Invalid import clears previous results; an older
asynchronous import cannot overwrite a newer selection or reset.
JSON.parse cannot authenticate or detect duplicate input keys; R002 checks
underlying JSONL duplicate keys, receipts and hashes. The renderer's labels
are explicitly **submitted** recording metadata; no claim of verifying
the recording or weights is inferred by rendering.

## Relay handoff

1. Wait for CI and human merge. Do not interrupt the installation/desktop
   milestone or change the canonical loading construct.
2. On WaveLab, inspect exact source and layout of the loading construct.
   Keep the existing load/inference modes untouched. In a separately
   approved candidate, add a training **recorded replay** mode only.
3. Use the pure BounceConstruct.project(snapshot) adapter or its verified
   equivalent; a host must enforce the read-only R002 CLI invocation
   boundary, the expected exit code, UTF-8 stdout size, and an operator
   selected run directory. No auto discovery, command from JSON, or
   arbitrary path execution. No process liveness assumptions.
4. Map displayed values to existing widgets; preserve baseline and ANC
   arms, measured step, explicit unknown live state, and incomplete/missing
   evidence indicators. Stage labels indicate observed events; adaptation
   and verification interleave. No fake formation/reflection/coherence/GPU
   metrics. No active model promotion.
5. Physically test the bundled recording, a clean new R001 recording,
   rejection, cancellation, and existing home/load mode regression. Record
   results separately. Actual desktop or browser rendering has not been
   verified here (local Chromium executable unavailable).
6. No service, background worker, dependency install, GPU allocation or
   production change before a separately reviewed next milestone.

## Local checks

`node docs/bounceforge/test_construct.cjs` uses the genuine sample plus
derived malformed/incomplete fixtures, mocked DOM, navigation/reset and
stale asynchronous file import handling. It does not render a real browser.
CI runs this JS contract in addition to the existing Python suite.
Source is original; existing Python trainer and bridge are untouched.
No claim of production release or independent acceptance.

Next separate research gate: independent CPU/PyTorch parity followed by an
explicit, bounded WaveLab CUDA qualification and archive receipt. No
automatic training or simultaneous GPU use assumed.
