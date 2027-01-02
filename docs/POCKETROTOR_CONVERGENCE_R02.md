# PocketRotor Phase 07B / convergence R02

Offline acceptance: original tiny packed SwiGLU fixture on CPU, with
independent dense math in tests. Field result: **HELD_FIELD**. No default
decoder or Phase 07A executor change, model load/download or GPU proof.

The standalone scripts.pocketrotor_routed_parity.freeze_plan accepts
metadata only (no I/O or torch import). It freezes model family, checkpoint
and declared shard/oracle identities, exact packed axis-zero slices,
gate-first/up-second orientation, row-major down projection, ordered
native IDs, FP32 vector hashes and 1e-5 rtol / 1e-6 atol (unchanged 07A).
Input is one finite contiguous FP32 vector after conversion, and exact
ordered nonnegative routing coefficients with no normalization or zero
skipping. Retained staging pools are separately budgeted; source and
FP32 execution bytes are distinct; estimated activation isn't a hard cap.

The pinned Granite plan is declaration-only, 24-layer/32-expert/top-8
bounded topology, same checkpoint revision and SHA as E5-A; declared layout
must be independently validated against a future owner-approved runtime.
It cannot call the fixture executor even if approval is passed.

qualify_fixture is CPU-only, explicitly approved, bound to the expected
plan digest and tiny original synthetic shape/file caps. It reuses
FilePocketSource and its selected slice SHA verification, MatrixPocket,
SelectedExpert and execute_selected (two-slot MatrixStagingPool and
existing fixed tolerance). It requires exact ordered selected-only
payload reads; header metadata is read during source creation. Full
checkpoint/shard digest and oracle source remain caller-declared;
the selected path deliberately does not hash the entire shard. Such full
reads would invalidate selected-only accounting; do separately before an
approved field experiment. The historical source is untouched. No assertion
about unselected payload integrity, physical I/O, shared experts, attention,
normalization, residuals, full layer, full model, throughput or production.

Tests:

    python -m unittest discover -s tests -p test_pocketrotor_routed_plan.py -v
    python -m unittest discover -s tests -p test_pocketrotor_routed_parity.py -v

The latter uses original tiny packed bytes and an independent Python dense
math reference; varied ordered selections with zero/unnormalized weights,
wrong reference, selected/unselected corruption and truncation.
Actual Granite reference requires separately reviewed and explicitly
approved local checkpoint, native runtime source, per-slice digests and
native oracle; no execution path exists in this rung. The existing
Phase 07A CUDA gate remains unchanged and is not a WaveLab benchmark.
