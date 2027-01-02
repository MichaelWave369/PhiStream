"""PocketRotor Phase 07B: SHA-bound routed-only plan and tiny CPU fixture gate."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import re
import stat
import struct

from scripts.pocketrotor_e5_pilot import MODEL_ID, MODEL_REVISION, EXPECTED_CHECKPOINT_SHA256

SCHEMA = "PHISTREAM_ROUTED_ONLY_PARITY_PLAN_V1"
RECEIPT = "PHISTREAM_ROUTED_ONLY_PARITY_FIXTURE_V1"
FIXTURE = "original-synthetic-packed-swiglu-v1"
NATIVE = "pinned-granite-declared-field-plan"
RTOL, ATOL = 1e-5, 1e-6
MAX_FIXTURE_FILE = 1024**2
MAX_POOL = 1024**3
DTYPE_BYTES = {"F32": 4, "F16": 2, "BF16": 2}
HEX = re.compile(r"[0-9a-f]{64}")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                            allow_nan=False).encode()).hexdigest()


def _sha(value):
    _require(isinstance(value, str) and HEX.fullmatch(value) is not None and value != "0"*64,
             "Expected lowercase SHA256")
    return value


def _integer(value, maximum, label, minimum=1):
    _require(type(value) is int and minimum <= value <= maximum, label)
    return value


def _vector_bytes(values, width, *, nonnegative=False):
    _require(type(values) is list and len(values) == width, "Vector width mismatch")
    for value in values:
        _require(type(value) in (int, float), "Vector must contain real numbers")
        try:
            valid = math.isfinite(value) and (not nonnegative or value >= 0)
        except OverflowError:
            valid = False
        _require(valid, "Nonfinite or negative routing value")
    try:
        return struct.pack(f"<{width}f", *values)
    except (OverflowError, struct.error) as exc:
        raise ValueError("FP32 vector range exceeded") from exc


def _vector_sha(values, width, *, nonnegative=False):
    return sha256(_vector_bytes(values, width, nonnegative=nonnegative)).hexdigest()


def _layout(selection, hidden, intermediate, count, *, native_layer=None):
    _require(type(selection) is list and 1 <= len(selection) <= min(count, 32),
             "Selected expert list bound")
    seen = set()
    dtypes = None
    normalized = []
    source_bytes = fp32_bytes = largest = 0
    prefix = "" if native_layer is None else f"model.layers.{native_layer}.block_sparse_moe.experts."
    for item in selection:
        _require(type(item) is dict and set(item) == {"expert_id", "gate_up", "down"},
                 "Selected expert descriptor fields")
        expert = _integer(item["expert_id"], count-1, "Expert ID", minimum=0)
        _require(expert not in seen, "Duplicate selected ID")
        seen.add(expert)
        rec = {"expert_id": expert}
        for name, shape in (("gate_up", [2*intermediate, hidden]), ("down", [hidden, intermediate])):
            entry = item[name]
            _require(type(entry) is dict and set(entry) == {"tensor", "shape", "dtype", "sha256", "expert"},
                     "Packed slice descriptor fields")
            tensor_name = prefix + (name if native_layer is None else name + "_proj")
            _require(entry["tensor"] == tensor_name and type(entry["shape"]) is list
                     and all(type(x) is int for x in entry["shape"]) and entry["shape"] == shape
                     and type(entry["expert"]) is int and entry["expert"] == expert
                     and isinstance(entry["dtype"], str) and entry["dtype"] in DTYPE_BYTES,
                     "Packed axis-zero shape, dtype or identity mismatch")
            digest = _sha(entry["sha256"])
            elements = math.prod(shape)
            fp = elements*4
            source_bytes += elements*DTYPE_BYTES[entry["dtype"]]
            fp32_bytes += fp
            largest = max(largest, fp)
            rec[name] = {"tensor": tensor_name, "shape": shape, "expert": expert,
                         "dtype": entry["dtype"], "sha256": digest}
        current = (rec["gate_up"]["dtype"], rec["down"]["dtype"])
        _require(dtypes is None or dtypes == current, "Inconsistent packed source dtypes")
        dtypes = current
        normalized.append(rec)
    return normalized, source_bytes, fp32_bytes, largest


def freeze_plan(*, kind, checkpoint_sha256, shard_sha256, oracle_sha256,
                hidden_width, intermediate_width, expert_count, selection,
                hidden, coefficients, reference, host_budget, device_budget,
                max_matrix_bytes, layer=0, native_runtime_source_sha256=None,
                checkpoint_revision=None):
    """Freeze declarations and inputs, not a field run. No I/O or torch import."""
    _require(kind in (FIXTURE, NATIVE), "Unknown model family/evidence class")
    native = kind == NATIVE
    h = _integer(hidden_width, 16384 if native else 64, "Hidden width")
    f = _integer(intermediate_width, 16384 if native else 64, "Intermediate width")
    count = _integer(expert_count, 32, "Expert count")
    layer = _integer(layer, 23 if native else 0, "Layer", minimum=0)
    checkpoint_hash = _sha(checkpoint_sha256)
    shard_hash, oracle_hash = _sha(shard_sha256), _sha(oracle_sha256)
    if native:
        _require(count == 32 and checkpoint_revision == MODEL_REVISION
                 and checkpoint_hash == EXPECTED_CHECKPOINT_SHA256
                 and shard_hash == EXPECTED_CHECKPOINT_SHA256,
                 "Unpinned Granite checkpoint or topology")
        _sha(native_runtime_source_sha256)
    else:
        _require(checkpoint_hash == shard_hash and native_runtime_source_sha256 is None
                 and checkpoint_revision is None and checkpoint_hash != EXPECTED_CHECKPOINT_SHA256,
                 "Synthetic fixture identity must be distinct from native checkpoint")
    selected, raw, fp32, largest = _layout(
        selection, h, f, count, native_layer=layer if native else None)
    _require(not native or len(selected) == 8, "Granite top-8 required")
    host = _integer(host_budget, MAX_POOL, "Host budget")
    device = _integer(device_budget, MAX_POOL, "Execution budget")
    cap = _integer(max_matrix_bytes, MAX_POOL, "Matrix budget", minimum=4)
    if largest > cap or largest*2 > min(host, device):
        raise MemoryError("Insufficient retained staging budget")
    activation = (8*h + 8*f + 4*len(selected))*4
    if activation > 16*1024**2:
        raise MemoryError("Logical activation estimate exceeds cap")
    return {
        "schema": SCHEMA, "kind": kind,
        "model_id": MODEL_ID if native else FIXTURE,
        "checkpoint_revision": checkpoint_revision,
        "checkpoint_sha256_declared": checkpoint_hash,
        "shard_sha256_declared": shard_hash,
        "native_runtime_source_sha256_declared": native_runtime_source_sha256,
        "oracle_source_sha256_declared": oracle_hash,
        "hidden_width": h, "intermediate_width": f, "expert_count": count,
        "layer": layer, "selection": selected,
        "hidden_fp32_sha256": _vector_sha(hidden, h),
        "coefficient_fp32_sha256": _vector_sha(coefficients, len(selected), nonnegative=True),
        "reference_fp32_sha256": _vector_sha(reference, h),
        "layout": "packed-axis0-gate-first-up-second/down-row-major",
        "execution_math": "fp32-ordered-routed-swiglu",
        "rtol": RTOL, "atol": ATOL,
        "host_budget": host, "device_budget": device, "max_matrix_bytes": cap,
        "selected_source_bytes": raw, "selected_execution_bytes": fp32,
        "retained_pool_bytes_per_tier": 2*largest,
        "logical_activation_estimate_bytes": activation,
        "status": "HELD_FIELD" if native else "SYNTHETIC_FIXTURE_PLAN_ONLY",
        "source_authentication_verified": False, "field_acceptance": "HELD_FIELD",
        "shared_expert_included": False, "full_layer_included": False,
        "full_model_execution": False, "production_promoted": False,
        "authority": "NONE",
    }


def plan_sha256(plan):
    return _digest(plan)


def qualify_fixture(path, plan, expected_plan_sha256, *, hidden, coefficients,
                    reference, device="cpu", approve_fixture=False):
    """Execute only a tiny declared synthetic CPU fixture; no field entry point."""
    if approve_fixture is not True:
        raise PermissionError("Explicit synthetic fixture approval required")
    _require(device == "cpu", "Only CPU fixture qualified; no device fallback")
    _require(type(plan) is dict and plan.get("kind") == FIXTURE and
             _sha(expected_plan_sha256) == _digest(plan), "Frozen synthetic plan drift")
    _require(type(hidden) is list and type(coefficients) is list and type(reference) is list,
             "Require explicit vector lists")
    hidden, coefficients, reference = list(hidden), list(coefficients), list(reference)
    rebuilt = freeze_plan(
        kind=FIXTURE, checkpoint_sha256=plan["checkpoint_sha256_declared"],
        shard_sha256=plan["shard_sha256_declared"], oracle_sha256=plan["oracle_source_sha256_declared"],
        hidden_width=plan["hidden_width"], intermediate_width=plan["intermediate_width"],
        expert_count=plan["expert_count"], selection=plan["selection"], layer=plan["layer"],
        hidden=hidden, coefficients=coefficients, reference=reference,
        host_budget=plan["host_budget"], device_budget=plan["device_budget"],
        max_matrix_bytes=plan["max_matrix_bytes"])
    _require(_digest(rebuilt) == expected_plan_sha256, "Plan or supplied vectors changed")
    plan = rebuilt
    p = Path(path)
    _require(p.is_file() and not p.is_symlink(), "Expected ordinary synthetic shard")
    before = p.stat()
    _require(stat.S_ISREG(before.st_mode) and 0 < before.st_size <= MAX_FIXTURE_FILE,
             "Synthetic shard size bound")

    import torch
    from phistream.pocketrotor_expert import SelectedExpert, execute_selected
    from phistream.pocketrotor_file_source import FilePocketSource, MatrixPocket

    reads = []
    class ObservedSource(FilePocketSource):
        def read_matrix(self, pocket):
            matrix = super().read_matrix(pocket)
            reads.append({"tensor": pocket.tensor, "expert": pocket.expert,
                          "sha256": pocket.sha256_hex})
            return matrix

    source = ObservedSource(p, max_matrix_bytes=plan["max_matrix_bytes"])
    entries = source._file.entries
    _require(set(entries) == {"gate_up", "down"}, "Synthetic shard must contain two projections")
    for name in ("gate_up", "down"):
        first = plan["selection"][0][name]
        entry = entries[name]
        _require(entry.shape == (plan["expert_count"], *first["shape"])
                 and entry.dtype == first["dtype"], "Packed shard layout drift")
    def pocket(entry):
        return MatrixPocket(entry["tensor"], tuple(entry["shape"]), entry["dtype"],
                            entry["sha256"], entry["expert"])
    selected = [SelectedExpert(rec["expert_id"], pocket(rec["gate_up"]), pocket(rec["down"]))
                for rec in plan["selection"]]
    # Convert exactly the same FP32 representation that was hashed.
    def vector(values, width):
        return torch.tensor(struct.unpack(f"<{width}f", _vector_bytes(values, width)),
                            dtype=torch.float32, device="cpu")
    result, receipt = execute_selected(
        source, selected, vector(hidden, plan["hidden_width"]),
        vector(coefficients, len(selected)), vector(reference, plan["hidden_width"]),
        host_budget=plan["host_budget"], device_budget=plan["device_budget"],
        device="cpu", approve_local_execution=True)
    expected_reads = [{"tensor": rec[name]["tensor"], "expert": rec["expert_id"],
                       "sha256": rec[name]["sha256"]}
                      for rec in plan["selection"] for name in ("gate_up","down")]
    _require(reads == expected_reads and
             receipt["logical_source_payload_bytes"] == plan["selected_source_bytes"] and
             receipt["submitted_logical_copy_bytes"] == plan["selected_execution_bytes"] and
             receipt["selected_expert_ids"] == [rec["expert_id"] for rec in plan["selection"]],
             "Selected-only read/route accounting mismatch")
    after = p.stat()
    _require(not p.is_symlink() and (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
             == (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
             "Synthetic shard identity or metadata changed")
    return result, {
        "schema": RECEIPT, "status": "SYNTHETIC_CPU_ROUTED_ONLY_PARITY",
        "plan_sha256": expected_plan_sha256,
        "output_fp32_sha256": _vector_sha(result.tolist(), plan["hidden_width"]),
        "selected_slice_reads": reads, "source_shard_sha256_declared": plan["shard_sha256_declared"],
        "full_shard_hash_verified_during_selected_io": False,
        "reference_provenance": "caller-declared-unverified",
        "native_checkpoint_executed": False, "shared_expert_executed": False,
        "full_layer_executed": False, "field_acceptance": "HELD_FIELD",
        "authority": "NONE", "production_promoted": False,
        "phase07a_receipt": receipt,
    }
