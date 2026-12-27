# Relay / Wayne handoff — ΦBounceForge369 R001

## Extract and inspect
Suggested WaveLab location: D:\PHI369\PhiBounceForge369\R001 (operator chooses final path).
Do not touch the existing Vessie installation, sealed release, canonical loading construct or ANC repository. From a PhiStream checkout use python -m phistream_bounceforge preflight, then the explicitly approved train command in the guide; keep the generated runs out of Git.
Inspect the PhiStream BounceForge guide and pinned commit; verify newly generated local source and evidence hashes. Historical checkpoint binaries are not distributed. No automatic downloads.
Use the already installed Python/NumPy environment where available, otherwise ask before installing.
Run independent unit checks, generate fresh approved receipts and replay them; the historical summary alone is not a verifiable checkpoint. Report any mismatch; no promotion.

## Bridge shape (proposed, not connected)
A training worker emits one UTF-8 JSON object per line, flushed on each event:
- schema = bounceforge.event.v1
- run_id and arm = baseline or anc
- stage = genesis, ingestion, adaptation, verification, crystallization, emergence
- elapsed_s = monotonically increasing elapsed seconds per run (local process clock)
- step = optimizer updates where present
- verification = full training and held-out loss/accuracy, optional gradient_norm
- genesis/crystallization = SHA-256 of corresponding checkpoint (not trust/permission)
- ingestion = sample counts, dataset hash
- emergence = RESEARCH_CANDIDATE, never active or approved

Consume only an operator-selected, bounded local output directory or selected replay file.
Validate schema, size, numeric ranges, run ID, arm, increasing order and stage. Unknown states stay unknown. No commands or executable fields from events. Treat gaps, stale telemetry, process crash and incomplete receipts explicitly. Read-only render first. Keep worker ownership, process limits, opt-in GPU booking, training authorization and artifact publication outside the renderer. No auto install, no background task, no model load, no public listeners, no network. Never use a chart or ANC receipt to infer authority.

Mapping to existing loading construct (future):
- Genesis: initialize weights.
- Ingestion: dataset materialization.
- Formation/reflection: future measured forward and loss events; R001 does not emit separately.
- Adaptation: actual update event.
- Coherence: future separately defined measurable objective; R001 does not claim it.
- Verification: actual measured heldout and train metrics.
- Crystallization: checkpoint hash.
- Emergence: candidate registered only after separately approved verification (R001 emits candidate status, not approval).

## R002 candidate replay adapter (no desktop integration)
See [R002 guide](../PHI_BOUNCE_FORGE_R002.md). Its read-only snapshot adapter accepts only recorded runs, and always leaves live status unknown.

## Next integration gates (approval needed before integration)
1. Read-only inspect Relay's exact current loading construct; identify event consumer and host ownership.
2. Implement read-only replay import adapter with strict schema and no unrelated changes. Use sample JSONL and negative fixtures.
3. Integrate actual live tail with process-supervised bounded worker only after review.
4. Plan a native PyTorch/CUDA implementation, baseline transformer and independent data splits. Compare against NumPy reference; make RTX 5070 selection explicit. Measure VRAM and runtime. Don't launch competing GPU jobs while Monday is serving existing workloads.
5. Repeat on distinct data splits and preregister metrics before tuning; separate fresh test set.
6. Future original audio lane must use separately lawful, provenance-reviewed material; no ACE/Suno model weights or output datasets used in R001.

Wayne Rider proving-ground request: bounded independent local verification; recompute source hashes, gradient check, dataset separation, matched arms, checkpoint tamper rejection, receipt replay, and visual file import. Then report failures and local readiness. Michael retains release authority. No production or scientific validation claimed.

R003 adds the portable snapshot panel and explicit integration/physical acceptance gates: see [R003 guide](../PHI_BOUNCE_FORGE_R003.md). This is not a live Vessie connection.

R004 provides an explicitly approved PyTorch CPU training lane and mandatory bounded NumPy parity gate: see [R004 guide](../PHI_BOUNCE_FORGE_R004.md). No GPU launch or changes to the installed Infinite Home.

R005 adds a separate WaveLab-only CUDA qualification CLI. Read [R005 gate and limitations](../PHI_BOUNCE_FORGE_R005.md). Do not execute probe/fixture until the human explicitly approves a quiescent GPU window; do not integrate with the active Home runtime or alter its authorization.

R006 rehearses the isolated supervisor lifecycle on CPU only and structurally reviews an R005 receipt. GPU launch stays blocked even after structural review. See [R006 guide](../PHI_BOUNCE_FORGE_R006.md). Do not interrupt Relay or modify installed Home/provider authorization.
